from pathlib import Path

import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw")
FEATURE_DIR = Path("data/features")
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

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


# -----------------------------
# Labels
# -----------------------------

def add_labels(df):
    """
    Create future prediction targets.
    Uses Close price because Kalshi settles on BTC price,
    not adjusted close.
    """

    # Future returns
    df["future_return_15m"] = (
        np.log(df["Close"].shift(-15) / df["Close"])
    )

    df["future_return_1h"] = (
        np.log(df["Close"].shift(-60) / df["Close"])
    )

    # Future realized volatility
    future_returns = np.log(
        df["Close"].shift(-1) /
        df["Close"]
    )

    df["future_volatility_15m"] = (
        future_returns
        .rolling(15)
        .std()
        .shift(-15)
    )

    return df


# -----------------------------
# Features
# -----------------------------

def add_returns(df):

    df["log_return"] = np.log(
        df["Close"] / df["Close"].shift(1)
    )

    for n in [5, 15, 60]:
        df[f"return_{n}"] = np.log(
            df["Close"] /
            df["Close"].shift(n)
        )

    return df


def add_volatility(df):

    for window in [10, 30, 60]:

        df[f"volatility_{window}"] = (
            df["log_return"]
            .rolling(window)
            .std()
        )

    # Parkinson volatility
    df["parkinson_volatility"] = np.sqrt(
        (
            np.log(df["High"] / df["Low"]) ** 2
        )
        /
        (4 * np.log(2))
    )

    return df


def add_trend(df):

    for window in [20, 50]:

        sma = (
            df["Close"]
            .rolling(window)
            .mean()
        )

        df[f"distance_from_sma_{window}"] = (
            df["Close"] / sma - 1
        )

    return df


def add_momentum(df):

    for window in [10, 20]:

        df[f"roc_{window}"] = (
            df["Close"] /
            df["Close"].shift(window)
            - 1
        )

    # RSI

    delta = df["Close"].diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss

    df["rsi"] = (
        100 -
        (100 / (1 + rs))
    )

    return df


def add_candle_features(df):

    df["body_size"] = (
        (df["Close"] - df["Open"])
        /
        df["Open"]
    )

    df["upper_wick"] = (
        df["High"]
        -
        df[["Open", "Close"]].max(axis=1)
    ) / df["Open"]

    df["lower_wick"] = (
        df[["Open", "Close"]].min(axis=1)
        -
        df["Low"]
    ) / df["Open"]

    df["range_percent"] = (
        (df["High"] - df["Low"])
        /
        df["Open"]
    )

    return df


def add_volume_features(df):

    volume_avg = (
        df["Volume"]
        .rolling(20)
        .mean()
    )

    df["relative_volume"] = (
        df["Volume"] /
        volume_avg
    )

    return df


def add_time_features(df):

    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["is_weekend"] = (
        df.index.dayofweek >= 5
    ).astype(int)

    return df


def generate_features(df):

    df = add_labels(df)

    df = add_returns(df)
    df = add_volatility(df)
    df = add_trend(df)
    df = add_momentum(df)
    df = add_candle_features(df)
    df = add_volume_features(df)
    df = add_time_features(df)


    # Only keep ML features + labels

    keep_columns = [

        # Features
        "log_return",
        "return_5",
        "return_15",
        "return_60",

        "volatility_10",
        "volatility_30",
        "volatility_60",
        "parkinson_volatility",

        "distance_from_sma_20",
        "distance_from_sma_50",

        "roc_10",
        "roc_20",
        "rsi",

        "body_size",
        "upper_wick",
        "lower_wick",
        "range_percent",

        "relative_volume",

        "hour",
        "day_of_week",
        "is_weekend",

        # Labels
        "future_return_15m",
        "future_return_1h",
        "future_volatility_15m",
    ]


    df = df[keep_columns]

    df = df.dropna()

    return df


# -----------------------------
# Main
# -----------------------------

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

                df["Datetime"] = pd.to_datetime(
                    df["Datetime"]
                )

                df = df.set_index("Datetime")


            elif "Date" in df.columns:

                df["Date"] = pd.to_datetime(
                    df["Date"]
                )

                df = df.set_index("Date")


        df = df.sort_index()


        features = generate_features(df)


        outfile = (
            FEATURE_DIR /
            f"btc_{timeframe}_features.parquet"
        )


        features.to_parquet(outfile)


        print(
            f"Saved {outfile} "
            f"({len(features):,} rows, "
            f"{len(features.columns)} columns)"
        )


if __name__ == "__main__":
    main()