import pytest

pytest.importorskip("tensorflow")

from dt_energy.model import build_model  # noqa: E402


def test_model_outputs_one_value_per_future_step():
    model = build_model(past=96, n_past_features=8, horizon=96, n_future_features=7, units=8)
    assert [i.shape[1:] for i in model.inputs] == [(96, 8), (96, 7)]
    assert [o.shape[1:] for o in model.outputs] == [(96, 1), (96, 1)]
    assert model.output_names == ["on_off", "consumption"]
