"""Loading, resampling and feature engineering."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import FREQ

# Features known in advance for any future day (calendar) plus temperature.
# In production, `temp` would come from a weather forecast; here the observed
# temperature of the target day is used as a stand-in.
COVARIATES = ["temp", "tod_sin", "tod_cos", "dow_sin", "dow_cos", "month_sin", "month_cos"]


def load_table(path: str | Path, time_col: str = "Time") -> pd.DataFrame:
    """Read a .xlsx or .csv file and index it by timestamp."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix} (use .xlsx or .csv)")
    df[time_col] = pd.to_datetime(df[time_col])
    return df.set_index(time_col).sort_index()


def resample_15min(
    df: pd.DataFrame, power_col: str, temp_col: str, agg: str = "max"
) -> pd.DataFrame:
    """Resample raw readings to 15-minute steps.

    Appliance power is aggregated with `agg` ("max" keeps short peaks, "mean"
    gives average power). Temperature is averaged and forward-filled.
    Rows without an appliance reading are dropped; the windowing code later
    makes sure no training window spans such a gap.
    """
    if agg not in {"max", "mean"}:
        raise ValueError("agg must be 'max' or 'mean'")
    power = df[power_col].resample(FREQ).agg(agg)
    temp = df[temp_col].resample(FREQ).mean().ffill()
    return pd.DataFrame({"power": power, "temp": temp}).dropna()


def build_frame(
    data: str | Path | None,
    time_col: str = "Time",
    power_col: str = "Appliance1",
    temp_col: str = "Temp",
    agg: str = "max",
) -> pd.DataFrame:
    """Raw file (or synthetic demo data when `data` is None) -> model-ready frame."""
    if data is None:
        from .synthetic import make_demo_dataset

        df = make_demo_dataset()
    else:
        df = resample_15min(load_table(data, time_col), power_col, temp_col, agg)
    return add_calendar_features(df)


def scale_frame(df: pd.DataFrame, fit_until: pd.Timestamp):
    """MinMax-scale power and temperature, fitting ONLY on rows before `fit_until`
    (the training period) so no information from validation/test leaks in."""
    from sklearn.preprocessing import MinMaxScaler

    train = df.loc[df.index < fit_until]
    scalers = {
        "power": MinMaxScaler().fit(train[["power"]]),
        "temp": MinMaxScaler().fit(train[["temp"]]),
    }
    out = df.copy()
    for col, sc in scalers.items():
        out[col] = sc.transform(out[[col]])[:, 0]
    return out, scalers


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add cyclical time features (so 23:45 is close to 00:00, December to January)."""
    out = df.copy()
    idx = out.index
    minute_of_day = np.asarray(idx.hour) * 60 + np.asarray(idx.minute)
    out["tod_sin"] = np.sin(2 * np.pi * minute_of_day / 1440)
    out["tod_cos"] = np.cos(2 * np.pi * minute_of_day / 1440)
    out["dow_sin"] = np.sin(2 * np.pi * np.asarray(idx.dayofweek) / 7)
    out["dow_cos"] = np.cos(2 * np.pi * np.asarray(idx.dayofweek) / 7)
    out["month_sin"] = np.sin(2 * np.pi * (np.asarray(idx.month) - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (np.asarray(idx.month) - 1) / 12)
    return out
