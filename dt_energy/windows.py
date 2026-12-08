"""Leak-free sliding windows for next-day forecasting.

Each sample uses the PAST `past` steps (appliance power + covariates) to predict
the FOLLOWING `horizon` steps of appliance power. Targets never overlap the
inputs. (The first prototype of this project used the same window as input and
target, which only measures reconstruction, not forecasting.)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import FREQ, STEPS_PER_DAY

STEP = pd.Timedelta(FREQ)


@dataclass
class Windows:
    x_past: np.ndarray  # (n, past, 1 + n_cov): power history + covariates
    x_future: np.ndarray  # (n, horizon, n_cov): covariates of the target period
    y: np.ndarray  # (n, horizon): target power
    target_start: pd.DatetimeIndex  # first timestamp of each target

    def __len__(self) -> int:
        return len(self.y)

    def select(self, mask_or_idx) -> "Windows":
        return Windows(
            self.x_past[mask_or_idx],
            self.x_future[mask_or_idx],
            self.y[mask_or_idx],
            self.target_start[mask_or_idx],
        )


def make_windows(
    df: pd.DataFrame,
    cov_cols: list[str],
    past: int = STEPS_PER_DAY,
    horizon: int = STEPS_PER_DAY,
    stride: int = 1,
) -> Windows:
    """Build windows from a frame with a `power` column and covariate columns.

    Only windows whose `past + horizon` timestamps are exactly 15 minutes apart
    are kept, so gaps in the data are never bridged.
    """
    total = past + horizon
    n = len(df)
    power = df["power"].to_numpy(dtype="float32")
    cov = df[cov_cols].to_numpy(dtype="float32")

    if n < total:
        return Windows(
            np.empty((0, past, 1 + len(cov_cols)), "float32"),
            np.empty((0, horizon, len(cov_cols)), "float32"),
            np.empty((0, horizon), "float32"),
            df.index[:0],
        )

    # breaks[k] = number of irregular steps among the first k index differences
    regular = np.asarray((df.index[1:] - df.index[:-1]) == STEP)
    breaks = np.concatenate([[0], np.cumsum(~regular)])

    starts = np.arange(0, n - total + 1, stride)
    starts = starts[breaks[starts + total - 1] - breaks[starts] == 0]

    past_idx = starts[:, None] + np.arange(past)
    fut_idx = starts[:, None] + past + np.arange(horizon)

    x_past = np.concatenate([power[past_idx][..., None], cov[past_idx]], axis=-1)
    return Windows(x_past, cov[fut_idx], power[fut_idx], df.index[starts + past])


def split_windows(
    w: Windows, val_start: pd.Timestamp, test_start: pd.Timestamp, horizon: int = STEPS_PER_DAY
) -> tuple[Windows, Windows, Windows]:
    """Chronological split on the TARGET period.

    train: target ends before `val_start`
    val:   target lies in [val_start, test_start)
    test:  target starts at or after `test_start`
    Past inputs of a later split may overlap earlier data; that is fine because
    in deployment the past is known. Targets never cross a boundary.
    """
    t0 = w.target_start
    t_end = t0 + (horizon - 1) * STEP
    train = np.asarray(t_end < val_start)
    val = np.asarray((t0 >= val_start) & (t_end < test_start))
    test = np.asarray(t0 >= test_start)
    return w.select(train), w.select(val), w.select(test)


def build_inference_input(
    df: pd.DataFrame,
    cov_cols: list[str],
    target_start: pd.Timestamp,
    past: int = STEPS_PER_DAY,
    horizon: int = STEPS_PER_DAY,
) -> tuple[np.ndarray, np.ndarray]:
    """Model inputs for forecasting the period starting at `target_start`.

    `df` must contain the power history and the covariates (including
    temperature) for the target period. Returns (x_past, x_future), batch of 1.
    """
    past_idx = pd.date_range(target_start - past * STEP, periods=past, freq=FREQ)
    fut_idx = pd.date_range(target_start, periods=horizon, freq=FREQ)
    missing_past = past_idx.difference(df.index)
    missing_fut = fut_idx.difference(df.index)
    if len(missing_past) or len(missing_fut):
        raise ValueError(
            f"Data has gaps: {len(missing_past)} missing steps in the past window, "
            f"{len(missing_fut)} missing covariate steps in the target period."
        )
    x_past = np.concatenate(
        [df.loc[past_idx, ["power"]].to_numpy(), df.loc[past_idx, cov_cols].to_numpy()], axis=1
    )[None].astype("float32")
    x_future = df.loc[fut_idx, cov_cols].to_numpy()[None].astype("float32")
    return x_past, x_future
