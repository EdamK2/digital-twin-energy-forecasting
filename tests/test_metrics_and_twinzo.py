import numpy as np
import pandas as pd

from dt_energy.metrics import baseline_daily_profile, baseline_yesterday, evaluate
from dt_energy.twinzo_client import build_payload


def test_perfect_prediction_scores_perfectly():
    y = np.array([[0.0, 100.0, 120.0, 0.0]])
    r = evaluate(y, y, y > 0, y > 0)
    assert r["mae"] == 0 and r["r2"] == 1 and r["f1"] == 1


def test_evaluate_without_on_off_has_only_regression_metrics():
    r = evaluate(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 4.0]))
    assert set(r) == {"mae", "rmse", "r2"}


def test_yesterday_baseline_returns_last_day_of_history():
    x_past = np.arange(2 * 96 * 3, dtype="float32").reshape(2, 96, 3)
    assert np.array_equal(baseline_yesterday(x_past), x_past[:, :, 0])


def test_daily_profile_uses_time_of_day():
    idx = pd.date_range("2014-01-01", periods=96 * 4, freq="15min")
    power = pd.Series(np.tile(np.arange(96, dtype=float), 4), index=idx)  # slot k always has value k
    pred = baseline_daily_profile(power, pd.DatetimeIndex(["2014-02-01 06:00"]))
    assert pred[0, 0] == 24 and pred[0, 72] == 0  # 06:00 is slot 24; wraps after midnight


def test_twinzo_timestamp_is_unix_milliseconds():
    # 23/12/2014 00:00:00 UTC -> the first timestamp the original Twinzo upload used
    df = pd.DataFrame({"DateTime": ["23/12/2014 00:00:00", "23/12/2014 00:15:00"], "Predicted_W": [20.63, 0.0]})
    payload = build_payload(df)
    assert payload[0]["Timestamp"] == 1419292800000
    assert payload[1]["Timestamp"] == 1419293700000
    assert payload[0]["Unit"] == "Watt" and payload[0]["Quantity"] == "PredictedConsumption"
    assert float(payload[0]["Value"]) == 20.63  # no hidden x1000
