"""Train and evaluate the next-day forecaster.

    python -m dt_energy.train --data data/data_clean.xlsx
    python -m dt_energy.train --demo          # synthetic data, no download needed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import STEPS_PER_DAY
from .data import COVARIATES, build_frame, scale_frame
from .metrics import baseline_daily_profile, baseline_yesterday, evaluate
from .windows import STEP, make_windows, split_windows


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", help="Path to a .xlsx/.csv file with raw readings")
    src.add_argument("--demo", action="store_true", help="Use synthetic data")
    p.add_argument("--time-col", default="Time")
    p.add_argument("--power-col", default="Appliance1")
    p.add_argument("--temp-col", default="Temp")
    p.add_argument("--agg", choices=["max", "mean"], default="max", help="15-min aggregation of power")
    p.add_argument("--on-threshold", type=float, default=0.0, help="Power above this (raw unit) counts as ON")
    p.add_argument("--past", type=int, default=STEPS_PER_DAY, help="History length in 15-min steps")
    p.add_argument("--horizon", type=int, default=STEPS_PER_DAY, help="Forecast length in 15-min steps")
    p.add_argument("--stride", type=int, default=4, help="Step between training windows (1 = every 15 min)")
    p.add_argument("--val-days", type=int, default=30)
    p.add_argument("--test-days", type=int, default=30)
    p.add_argument("--units", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--results", default="results")
    return p.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tensorflow as tf
    from sklearn.metrics import ConfusionMatrixDisplay
    from tensorflow.keras.callbacks import EarlyStopping

    from .model import build_model

    tf.keras.utils.set_random_seed(args.seed)

    df = build_frame(None if args.demo else args.data, args.time_col, args.power_col, args.temp_col, args.agg)

    # Chronological split: test = last N days, validation = the N days before.
    test_start = df.index[-1].normalize() - pd.Timedelta(days=args.test_days - 1)
    val_start = test_start - pd.Timedelta(days=args.val_days)
    if val_start <= df.index[0] + pd.Timedelta(days=10):
        raise SystemExit("Not enough data: reduce --val-days/--test-days.")

    scaled, scalers = scale_frame(df, fit_until=val_start)
    p_sc = scalers["power"]
    inv = lambda a: p_sc.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)
    thr_scaled = float(p_sc.transform(pd.DataFrame({"power": [args.on_threshold]}))[0, 0])

    windows = make_windows(scaled, COVARIATES, args.past, args.horizon, args.stride)
    train, val, test = split_windows(windows, val_start, test_start, args.horizon)
    # Test on roughly non-overlapping days so every day counts once.
    test = test.select(np.arange(len(test))[:: max(1, args.horizon // args.stride)])
    if min(len(train), len(val), len(test)) == 0:
        raise SystemExit(f"Empty split (train={len(train)}, val={len(val)}, test={len(test)}); check data/gaps.")
    print(f"windows  train={len(train)}  val={len(val)}  test={len(test)}")

    def targets(w):
        return {"on_off": (w.y > thr_scaled)[..., None].astype("float32"), "consumption": w.y[..., None]}

    model = build_model(args.past, train.x_past.shape[2], args.horizon, train.x_future.shape[2], args.units, args.dropout)
    model.fit(
        [train.x_past, train.x_future],
        targets(train),
        validation_data=([val.x_past, val.x_future], targets(val)),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
        verbose=2,
    )

    # ---- evaluation on the held-out last days (never used for training or early stopping)
    p_on, p_reg = model.predict([test.x_past, test.x_future], verbose=0)
    on_pred = p_on[..., 0] > 0.5
    pred_w = inv(p_reg[..., 0] * on_pred)  # consumption is zeroed where the model says OFF
    y_w = inv(test.y)
    on_true = y_w > args.on_threshold

    yesterday_w = inv(baseline_yesterday(test.x_past, args.horizon))
    profile_w = inv(
        baseline_daily_profile(scaled.loc[scaled.index < val_start, "power"], test.target_start, args.horizon)
    )
    results = {
        "lstm": evaluate(y_w, pred_w, on_true, on_pred),
        "baseline_same_time_yesterday": evaluate(y_w, yesterday_w, on_true, yesterday_w > args.on_threshold),
        "baseline_avg_daily_profile": evaluate(y_w, profile_w),
        "setup": {
            "n_train_windows": len(train), "n_val_windows": len(val), "n_test_days": len(test),
            "test_period_start": str(test_start.date()), "val_period_start": str(val_start.date()),
            "demo_data": bool(args.demo), **{k: v for k, v in vars(args).items() if k in
                                            ("past", "horizon", "stride", "agg", "units", "dropout", "on_threshold")},
        },
    }

    # ---- save everything
    art, res = Path(args.artifacts), Path(args.results)
    art.mkdir(exist_ok=True), res.mkdir(exist_ok=True)
    model.save(art / "model.keras")
    joblib.dump(scalers, art / "scalers.joblib")
    (art / "config.json").write_text(json.dumps(
        {"past": args.past, "horizon": args.horizon, "covariates": COVARIATES}, indent=2))
    (res / "metrics.json").write_text(json.dumps(results, indent=2))

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(
        np.array([[results["lstm"]["confusion_matrix"][k] for k in ("tn", "fp")],
                  [results["lstm"]["confusion_matrix"][k] for k in ("fn", "tp")]]),
        display_labels=["OFF", "ON"],
    ).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("ON/OFF, held-out test days")
    fig.tight_layout(), fig.savefig(res / "confusion_matrix.png", dpi=150), plt.close(fig)

    picks = sorted({0, len(test) // 2, len(test) - 1})
    fig, axes = plt.subplots(len(picks), 1, figsize=(10, 2.6 * len(picks)), sharey=True)
    for ax, i in zip(np.atleast_1d(axes), picks):
        t = pd.date_range(test.target_start[i], periods=args.horizon, freq="15min")
        ax.plot(t, y_w[i], label="Actual", lw=2)
        ax.plot(t, pred_w[i], "--", label="LSTM")
        ax.plot(t, yesterday_w[i], ":", label="Same time yesterday", alpha=0.8)
        ax.set_ylabel("Power (W)"), ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].legend(loc="upper left")
    np.atleast_1d(axes)[0].set_title("Next-day forecasts on held-out days")
    fig.tight_layout(), fig.savefig(res / "forecast_examples.png", dpi=150), plt.close(fig)

    print(f"\n{'model':<32}{'MAE (W)':>10}{'RMSE (W)':>10}{'R2':>8}{'F1':>8}")
    for name in ("lstm", "baseline_same_time_yesterday", "baseline_avg_daily_profile"):
        r = results[name]
        print(f"{name:<32}{r['mae']:>10.2f}{r['rmse']:>10.2f}{r['r2']:>8.3f}{r.get('f1', float('nan')):>8.3f}")
    return results


if __name__ == "__main__":
    main()
