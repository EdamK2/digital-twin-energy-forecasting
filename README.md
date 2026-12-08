# Digital Twin Energy Forecasting

Next-day forecasting of a household appliance's power consumption with an LSTM, pushed into a
[Twinzo](https://www.twinzo.com/) 3D digital twin of the home through its REST API.

Originally built as a university project (SUP'COM, University of Carthage, 2024-2025, with Karim Laamouri,
supervised by Ferdaous Chaabane) and rebuilt here as a clean, tested, reproducible pipeline.

```mermaid
flowchart LR
    A[REFIT readings<br/>20 s] --> B[Resample to 15 min<br/>+ Open-Meteo temperature]
    B --> C[Calendar features<br/>+ leak-free windows]
    C --> D[Encoder-decoder LSTM<br/>ON/OFF head + consumption head]
    D --> E[Next-day forecast<br/>96 x 15 min]
    E --> F[Twinzo API]
    F --> G[3D digital twin<br/>dashboard]
```

## What it does

- **Data:** appliance power from the [REFIT](https://pureportal.strath.ac.uk/en/datasets/refit-electrical-load-measurements-cleaned)
  dataset (UK households, 20 s sampling, millions of rows), resampled to 15-minute steps and joined with hourly
  temperature from [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api).
- **Model:** an LSTM encoder summarises the previous 24 h; an LSTM decoder produces the next 24 h (96 steps),
  using the known calendar features and temperature of the target day. Two heads: ON/OFF state (sigmoid) and
  power (linear). Predicted power is set to zero where the model predicts OFF.
- **Evaluation:** chronological split (the last 30 days are held out), scalers fitted on training data only,
  and every result is compared with two simple baselines: "same time yesterday" and "average daily profile".
- **Digital twin:** `twinzo_client.py` sends the forecast as a `PredictedConsumption` quantity to Twinzo, so
  predicted and measured power can be viewed side by side on the 3D model.

## Results

<!-- Fill in from results/metrics.json after running on the real data. -->
_Run `python -m dt_energy.train --data <file>` and paste the table it prints here._

| Model | MAE (W) | RMSE (W) | R² | ON/OFF F1 |
|---|---|---|---|---|
| LSTM | | | | |
| Same time yesterday | | | | |
| Average daily profile | | | | |

Figures are written to `results/` (`forecast_examples.png`, `confusion_matrix.png`).

## Quick start

```bash
pip install -r requirements.txt

# 1. Try it without any download (synthetic data: numbers are NOT meaningful)
python -m dt_energy.train --demo --epochs 10

# 2. Real data: a .xlsx/.csv with columns Time, Appliance1 (W) and Temp (°C)
python -m dt_energy.train --data data/data_clean.xlsx

# 3. Forecast one day with the trained model
python -m dt_energy.forecast --data data/data_clean.xlsx --date 2014-12-23 --out predictions.csv

# 4. Send it to Twinzo (dry run by default; --send calls the API)
cp .env.example .env   # fill in your credentials
python -m dt_energy.twinzo_client predictions.csv
python -m dt_energy.twinzo_client predictions.csv --send

# Tests
python -m pytest
```

Column names, the 15-minute aggregation (`--agg max|mean`), the ON threshold and the split lengths are
command-line options: see `python -m dt_energy.train --help`. The REFIT data is not included; download it
from the link above and keep it in `data/` (git-ignored).

## Project layout

```
dt_energy/
  data.py           load, resample to 15 min, calendar features, train-only scaling
  windows.py        leak-free sliding windows, gap handling, chronological split
  model.py          encoder-decoder LSTM with ON/OFF and consumption heads
  metrics.py        MAE / RMSE / R² / precision / recall / F1 and the two baselines
  train.py          train + evaluate + save plots and metrics
  forecast.py       forecast a single day from a trained model
  twinzo_client.py  push forecasts to Twinzo (credentials from environment only)
  synthetic.py      demo data for running without the dataset
tests/              windowing (no leakage, gaps, splits), metrics, Twinzo payload, model shapes
```

## Design decisions

- **No leakage.** Targets always lie strictly after the inputs, splits are chronological, and scalers see only
  training data. `tests/test_windows.py` checks this directly.
- **Gaps are respected.** Missing readings are never interpolated across; windows spanning a gap are dropped.
- **Cyclical time features** (sin/cos of time of day, weekday, month) instead of raw integers.
- **Baselines first.** A forecasting model is only interesting if it beats "same as yesterday".
- **MAPE is not reported:** it is undefined when the appliance is off (actual = 0).
- **Secrets stay out of the code.** Twinzo credentials come from environment variables or a git-ignored `.env`.

## What changed from the university prototype

The first version trained the network to reproduce its own input window (input and target were the same 96
steps), which scores very high but measures reconstruction rather than forecasting. This version predicts the
*following* day and reports honest hold-out metrics against baselines.

## Limitations and next steps

- One appliance at a time; extending to all appliances of the house is straightforward.
- The target day's temperature is the observed one. A real deployment would use a weather forecast.
- Planned extension: add photovoltaic production to the twin and compare it with forecast consumption to
  suggest the best times to run large appliances and a sensible panel/battery size.

## Data and references

- Murray, Stankovic & Stankovic (2017). *An electrical load measurements dataset of United Kingdom households
  from a two-year longitudinal study.* Scientific Data 4, 160122.
- Hochreiter & Schmidhuber (1997). *Long short-term memory.* Neural Computation 9(8).
- Open-Meteo historical weather API; Twinzo digital twin platform.
