import numpy as np
import pandas as pd
import pytest

from dt_energy.data import COVARIATES, add_calendar_features
from dt_energy.windows import STEP, build_inference_input, make_windows, split_windows


@pytest.fixture
def ramp():
    """Power equals its row number, so any window's past/target can be told apart."""
    idx = pd.date_range("2014-01-01", periods=96 * 12, freq="15min")
    df = pd.DataFrame({"power": np.arange(len(idx), dtype="float32"), "temp": 0.0}, index=idx)
    return add_calendar_features(df)


def test_targets_never_overlap_inputs(ramp):
    w = make_windows(ramp, COVARIATES, past=96, horizon=96, stride=7)
    assert len(w) > 0
    past_power = w.x_past[:, :, 0]
    # every past value is strictly smaller than every target value
    assert (past_power.max(axis=1) < w.y.min(axis=1)).all()
    # and the target starts right after the last past step
    assert np.allclose(w.y[:, 0], past_power[:, -1] + 1)


def test_windows_do_not_bridge_gaps(ramp):
    gapped = ramp.drop(ramp.index[300:320])  # 20 missing steps
    w = make_windows(gapped, COVARIATES, past=96, horizon=96, stride=1)
    for i in range(len(w)):
        seq = np.concatenate([w.x_past[i, :, 0], w.y[i]])
        assert (np.diff(seq) == 1).all(), "a window contains a jump, so it spans the gap"


def test_split_targets_stay_inside_their_period(ramp):
    w = make_windows(ramp, COVARIATES, stride=4)
    val_start, test_start = ramp.index[0] + pd.Timedelta(days=6), ramp.index[0] + pd.Timedelta(days=9)
    train, val, test = split_windows(w, val_start, test_start)
    end = lambda s: s.target_start + 95 * STEP
    assert (end(train) < val_start).all()
    assert ((val.target_start >= val_start) & (end(val) < test_start)).all()
    assert (test.target_start >= test_start).all()
    assert min(len(train), len(val), len(test)) > 0


def test_inference_input_matches_training_window(ramp):
    w = make_windows(ramp, COVARIATES, stride=1)
    i = 200
    x_past, x_future = build_inference_input(ramp, COVARIATES, w.target_start[i])
    assert np.allclose(x_past[0], w.x_past[i]) and np.allclose(x_future[0], w.x_future[i])


def test_inference_input_rejects_missing_history(ramp):
    with pytest.raises(ValueError):
        build_inference_input(ramp.drop(ramp.index[250:260]), COVARIATES, ramp.index[96 * 3])
