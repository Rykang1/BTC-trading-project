from pathlib import Path

import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw")
LABEL_DIR = Path("data/labels")
LABEL_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "1m",
    "5m",
    "15m",
    "60m",
    "90m",
    "1d",
]


def clean_yfinance_columns(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df


def generate_labels(df):

    labels = pd.DataFrame(index=df.index)

    # Future price movement
    labels["future_return_15m"] = (
        np.log(
            df["Close"].shift(-15)
            /
            df["Close"]
        )
    )

    labels["future_return_1h"] = (
        np.log(
            df["Close"].shift(-60)
            /
            df["Close"]
        )
    )


    # Future realized volatility
    future_returns = np.log(
        df["Close"].shift(-1)
        /
        df["Close"]
    )

    labels["future_volatility_15m"] = (
        future_returns
        .rolling(15)
        .std()
        .shift(-15)
    )


    # Binary labels for Kalshi-style markets

    labels["btc_up_15m"] = (
        df["Close"].shift(-15)
        >
        df["Close"]
    ).astype(int)


    labels["btc_up_1h"] = (
        df["Close"].shift(-60)
        >
        df["Close"]
    ).astype(int)


    return labels.dropna()


def main():

    for timeframe in FILES:

        infile = RAW_DIR / f"btc_{timeframe}.parquet"

        if not infile.exists():
            print(f"Missing {infile}")
            continue


        print(f"Processing {timeframe}")

        df = pd.read_parquet(infile)

        df = clean_yfinance_columns(df)


        if not isinstance(df.index, pd.DatetimeIndex):

            if "Datetime" in df.columns:
                df["Datetime"] = pd.to_datetime(df["Datetime"])
                df = df.set_index("Datetime")

            elif "Date" in df.columns:
                df["Date"] = pd.to_datetime(df["Date"])
                df = df.set_index("Date")


        df = df.sort_index()


        labels = generate_labels(df)


        outfile = (
            LABEL_DIR /
            f"btc_{timeframe}_labels.parquet"
        )


        labels.to_parquet(outfile)


        print(
            f"Saved {outfile} "
            f"({len(labels):,} rows, "
            f"{len(labels.columns)} labels)"
        )


if __name__ == "__main__":
    main()