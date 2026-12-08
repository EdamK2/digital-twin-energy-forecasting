"""Next-day appliance energy forecasting with an LSTM, feeding a Twinzo digital twin."""

FREQ = "15min"
STEPS_PER_DAY = 96  # 24 h at 15-minute resolution
