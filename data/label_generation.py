from pathlib import Path

import numpy as np
import pandas as pd


RAW_DIR   = Path("data/raw")
LABEL_DIR = Path("data/labels")
LABEL_DIR.mkdir(parents=True, exist_ok=True)

FILES = ["1m"]

HORIZONS = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 60]  # minutes ahead


def generate_labels(df):
    labels = pd.DataFrame(index=df.index)

    for n in HORIZONS:
        tag = f"1h" if n == 60 else f"{n}m"

        # Log return — used to train NGBoost regressor
        labels[f"future_log_return_{tag}"] = np.log(
            df["Close"].shift(-n) / df["Close"]
        )

        # Binary direction — used as a sanity check / secondary signal
        labels[f"btc_up_{tag}"] = (
            df["Close"].shift(-n) > df["Close"]
        ).astype(int)

    return labels.dropna()


def main():
    for timeframe in FILES:
        infile = RAW_DIR / f"btc_{timeframe}.parquet"

        if not infile.exists():
            print(f"Missing {infile}, skipping.")
            continue

        print(f"Processing {timeframe}...")
        df = pd.read_parquet(infile)

        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True)
        df = df.sort_index()

        labels = generate_labels(df)

        outfile = LABEL_DIR / f"btc_{timeframe}_labels.parquet"
        labels.to_parquet(outfile)

        print(
            f"Saved {outfile} "
            f"({len(labels):,} rows, {len(labels.columns)} labels)"
        )
        print(f"  Regression targets : {[c for c in labels.columns if 'log_return' in c]}")
        print(f"  Sanity check binary: {[c for c in labels.columns if 'btc_up' in c]}")


if __name__ == "__main__":
    main()