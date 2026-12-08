"""Push forecasts to a Twinzo digital twin through its REST API.

Credentials are read from environment variables (or a local .env file that is
git-ignored); they are never hard-coded and never printed:

    TWINZO_CLIENT, TWINZO_BRANCH, TWINZO_API_KEY   (required)
    TWINZO_TOKEN                                   (optional)

Dry run by default:
    python -m dt_energy.twinzo_client predictions.csv
    python -m dt_energy.twinzo_client predictions.csv --send
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

API_URL = "https://api.platform.twinzo.com/v3/sensors/sensor-data"
_EPOCH = pd.Timestamp("1970-01-01")


def build_payload(
    df: pd.DataFrame,
    value_col: str = "Predicted_W",
    time_col: str = "DateTime",
    time_format: str = "%d/%m/%Y %H:%M:%S",
    quantity: str = "PredictedConsumption",
    unit: str = "Watt",
    scale: float = 1.0,
) -> list[dict]:
    """Convert a forecast table to Twinzo sensor-data records.

    Timestamps are interpreted as UTC and sent as Unix milliseconds. `scale`
    multiplies the values (use 1000 only if your column is in kW but the unit is Watt).
    """
    ts = pd.to_datetime(df[time_col], format=time_format)
    millis = ((ts - _EPOCH) // pd.Timedelta(milliseconds=1)).astype("int64")
    return [
        {
            "Timestamp": int(m),
            "Quantity": quantity,
            "Value": str(float(v) * scale),
            "Unit": unit,
            "DataType": "Double",
        }
        for m, v in zip(millis, df[value_col])
    ]


def headers_from_env() -> dict:
    try:  # optional convenience: load a local .env file
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    missing = [k for k in ("TWINZO_CLIENT", "TWINZO_BRANCH", "TWINZO_API_KEY") if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"Missing environment variables: {', '.join(missing)} (see .env.example)")
    headers = {
        "accept": "application/json",
        "Client": os.environ["TWINZO_CLIENT"],
        "Branch": os.environ["TWINZO_BRANCH"],
        "Api-Key": os.environ["TWINZO_API_KEY"],
    }
    if os.environ.get("TWINZO_TOKEN"):
        headers["Token"] = os.environ["TWINZO_TOKEN"]
    return headers


def send(payload: list[dict], headers: dict, url: str = API_URL, batch_size: int = 500) -> int:
    """POST the payload in batches; raises on HTTP errors. Returns records accepted."""
    import requests

    ok = 0
    for i in range(0, len(payload), batch_size):
        resp = requests.post(url, headers=headers, json=payload[i : i + batch_size], timeout=30)
        resp.raise_for_status()
        ok += sum(1 for r in resp.json() if r.get("Success"))
    return ok


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--send", action="store_true", help="Actually call the API (default: dry run)")
    p.add_argument("--scale", type=float, default=1.0)
    args = p.parse_args(argv)

    payload = build_payload(pd.read_csv(args.csv), scale=args.scale)
    if not args.send:
        print(f"Dry run: {len(payload)} records would be sent. First 3:")
        for rec in payload[:3]:
            print(rec)
        return
    ok = send(payload, headers_from_env())
    print(f"Twinzo accepted {ok}/{len(payload)} records")


if __name__ == "__main__":
    main()
