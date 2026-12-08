"""Forecast one day with a trained model and save it as CSV.

    python -m dt_energy.forecast --data data/data_clean.xlsx --date 2014-12-23 --out predictions.csv

The history (the 24 h before --date) and the temperature of --date must be in the data.
For a genuinely future day, replace the temperature with a weather forecast.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .data import COVARIATES, build_frame
from .windows import build_inference_input


def main(argv=None) -> pd.DataFrame:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data")
    src.add_argument("--demo", action="store_true")
    p.add_argument("--date", required=True, help="Day to forecast, YYYY-MM-DD")
    p.add_argument("--out", default="predictions.csv")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--time-col", default="Time")
    p.add_argument("--power-col", default="Appliance1")
    p.add_argument("--temp-col", default="Temp")
    p.add_argument("--agg", choices=["max", "mean"], default="max")
    args = p.parse_args(argv)

    from tensorflow.keras.models import load_model

    art = Path(args.artifacts)
    cfg = json.loads((art / "config.json").read_text())
    scalers = joblib.load(art / "scalers.joblib")
    model = load_model(art / "model.keras")

    df = build_frame(None if args.demo else args.data, args.time_col, args.power_col, args.temp_col, args.agg)
    for col, sc in scalers.items():
        df[col] = sc.transform(df[[col]])[:, 0]

    target_start = pd.Timestamp(args.date)
    x_past, x_future = build_inference_input(df, cfg["covariates"], target_start, cfg["past"], cfg["horizon"])
    p_on, p_reg = model.predict([x_past, x_future], verbose=0)
    scaled = p_reg[0, :, 0] * (p_on[0, :, 0] > 0.5)
    watts = scalers["power"].inverse_transform(scaled.reshape(-1, 1))[:, 0]

    idx = pd.date_range(target_start, periods=cfg["horizon"], freq="15min")
    out = pd.DataFrame({"DateTime": idx.strftime("%d/%m/%Y %H:%M:%S"), "Predicted_W": watts})
    out.to_csv(args.out, index=False)
    print(f"Saved {len(out)} predictions for {args.date} to {args.out}")
    return out


if __name__ == "__main__":
    main()
