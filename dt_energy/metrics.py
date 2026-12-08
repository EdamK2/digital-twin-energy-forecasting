"""Evaluation metrics and simple baselines the LSTM has to beat."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, r2_score, recall_score

from . import FREQ, STEPS_PER_DAY


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    on_true: np.ndarray | None = None,
    on_pred: np.ndarray | None = None,
) -> dict:
    """Regression metrics (same unit as the data, usually Watts) and, if both
    ON/OFF arrays are given, classification metrics."""
    yt, yp = y_true.reshape(-1), y_pred.reshape(-1)
    out = {
        "mae": float(np.mean(np.abs(yt - yp))),
        "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
        "r2": float(r2_score(yt, yp)),
    }
    if on_true is not None and on_pred is not None:
        ot, op = on_true.reshape(-1).astype(int), on_pred.reshape(-1).astype(int)
        tn, fp, fn, tp = confusion_matrix(ot, op, labels=[0, 1]).ravel()
        out.update(
            precision=float(precision_score(ot, op, zero_division=0)),
            recall=float(recall_score(ot, op, zero_division=0)),
            f1=float(f1_score(ot, op, zero_division=0)),
            confusion_matrix={"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        )
    return out


def baseline_yesterday(x_past: np.ndarray, horizon: int = STEPS_PER_DAY) -> np.ndarray:
    """Forecast = the same time one day earlier (column 0 of x_past is power)."""
    return x_past[:, -horizon:, 0]


def baseline_daily_profile(
    train_power: pd.Series, target_start: pd.DatetimeIndex, horizon: int = STEPS_PER_DAY
) -> np.ndarray:
    """Forecast = average power at that time of day, computed on training data only."""
    slot = (train_power.index.hour * 60 + train_power.index.minute) // 15
    profile = train_power.groupby(np.asarray(slot)).mean().reindex(range(STEPS_PER_DAY)).ffill().to_numpy()
    first = (np.asarray(target_start.hour) * 60 + np.asarray(target_start.minute)) // 15
    return profile[(first[:, None] + np.arange(horizon)) % STEPS_PER_DAY].astype("float32")
