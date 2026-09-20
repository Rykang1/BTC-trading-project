import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
import os
from dotenv import load_dotenv

load_dotenv()  # reads .env from the current directory

# ── Config ────────────────────────────────────────────────────────────────────
TIINGO_TOKEN = os.environ["TIINGO_API_KEY"]
OUTPUT_DIR   = Path("data/raw")
TICKER       = "btcusd"
RESAMPLE     = "1min"
DAYS_BACK    = 360
CHUNK_DAYS   = 7


def fetch_chunk(start: datetime, end: datetime) -> pd.DataFrame:
    url = "https://api.tiingo.com/tiingo/crypto/prices"
    params = {
        "tickers":      TICKER,
        "startDate":    start.strftime("%Y-%m-%d"),
        "endDate":      end.strftime("%Y-%m-%d"),
        "resampleFreq": RESAMPLE,
        "token":        TIINGO_TOKEN,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()

    payload = resp.json()
    if not payload or not payload[0].get("priceData"):
        return pd.DataFrame()

    rows = payload[0]["priceData"]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.set_index("date").sort_index()

    df = df.rename(columns={
        "open":           "Open",
        "high":           "High",
        "low":            "Low",
        "close":          "Close",
        "volume":         "Volume",
        "volumeNotional": "VolumeNotional",
        "tradesDone":     "Trades",
    })

    df["Spread"] = df["High"] - df["Low"]
    return df


def download_btc_1m(days_back: int = DAYS_BACK) -> pd.DataFrame:
    end   = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=days_back)

    chunks = []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=CHUNK_DAYS), end)
        print(f"  Fetching {cursor.date()} → {chunk_end.date()} ...", end=" ", flush=True)

        chunk = fetch_chunk(cursor, chunk_end)
        if chunk.empty:
            print("no data")
        else:
            print(f"{len(chunk):,} rows")
            chunks.append(chunk)

        cursor = chunk_end
        time.sleep(0.5)

    if not chunks:
        raise RuntimeError("No data returned from Tiingo.")

    df = pd.concat(chunks)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / "btc_1m.parquet"

    if output_file.exists():
        print(f"{output_file} already exists. Delete it or use data_update.py to append.")
        return

    print(f"Downloading {DAYS_BACK} days of BTC/USD 1-min bars from Tiingo...")
    df = download_btc_1m(DAYS_BACK)

    df.to_parquet(output_file)
    print(
        f"\nSaved {len(df):,} rows to {output_file}\n"
        f"  From   : {df.index.min()}\n"
        f"  To     : {df.index.max()}\n"
        f"  Spread : min={df['Spread'].min():.2f}, "
        f"mean={df['Spread'].mean():.2f}, "
        f"max={df['Spread'].max():.2f}"
    )


if __name__ == "__main__":
    main()