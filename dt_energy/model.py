"""Encoder-decoder LSTM with two heads: ON/OFF state and consumption."""
from __future__ import annotations

from tensorflow.keras.layers import LSTM, Concatenate, Dense, Dropout, Input, RepeatVector, TimeDistributed
from tensorflow.keras.models import Model


def build_model(
    past: int, n_past_features: int, horizon: int, n_future_features: int, units: int = 64, dropout: float = 0.2
) -> Model:
    """Summarise the past day with an LSTM encoder, then decode the next day step by step.

    The decoder sees the encoder summary plus the covariates of each future step
    (time of day, weekday, month, temperature).
    """
    x_past = Input(shape=(past, n_past_features), name="past")
    x_future = Input(shape=(horizon, n_future_features), name="future_covariates")

    h = LSTM(units, return_sequences=True)(x_past)
    h = Dropout(dropout)(h)
    h = LSTM(units)(h)  # (batch, units): summary of the past window
    h = RepeatVector(horizon)(h)

    d = Concatenate()([h, x_future])
    d = LSTM(units, return_sequences=True)(d)
    d = Dropout(dropout)(d)

    on_off = TimeDistributed(Dense(1, activation="sigmoid"), name="on_off")(d)
    consumption = TimeDistributed(Dense(1, activation="linear"), name="consumption")(d)

    model = Model([x_past, x_future], [on_off, consumption])
    model.compile(
        optimizer="adam",
        loss={"on_off": "binary_crossentropy", "consumption": "mse"},
        loss_weights={"on_off": 1.0, "consumption": 1.0},
        metrics={"on_off": "accuracy"},
    )
    return model
