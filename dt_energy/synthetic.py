"""Synthetic appliance data so the pipeline can be run without the REFIT dataset.

The numbers produced on this data say nothing about real-world performance;
it only exists for the demo mode and the tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import FREQ


def make_demo_dataset(days: int = 150, seed: int = 0, start: str = "2014-01-01") -> pd.DataFrame:
    """Return a frame with `power` (W) and `temp` (°C) at 15-minute resolution.

    The appliance runs in two daily blocks (morning and evening), with a longer
    evening block on weekends, plus a two-day gap in the middle to exercise the
    gap handling.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 96, freq=FREQ)
    hour = np.asarray(idx.hour) + np.asarray(idx.minute) / 60
    weekend = np.asarray(idx.dayofweek) >= 5

    morning = (hour >= 6.5) & (hour < 8.5)
    evening = (hour >= 18) & (hour < np.where(weekend, 22.5, 21))
    on = morning | evening

    day_of_year = np.asarray(idx.dayofyear)
    temp = 10 + 8 * np.sin(2 * np.pi * (day_of_year - 110) / 365) + 3 * np.sin(2 * np.pi * (hour - 9) / 24)
    temp = temp + rng.normal(0, 0.5, len(idx))

    # Higher consumption when it is colder.
    level = 100 + 3 * np.clip(12 - temp, 0, None)
    power = on * (level + rng.normal(0, 6, len(idx)))
    power = np.clip(power, 0, None)

    df = pd.DataFrame({"power": power, "temp": temp}, index=idx)
    gap_start = days // 2 * 96
    return df.drop(df.index[gap_start : gap_start + 2 * 96])
