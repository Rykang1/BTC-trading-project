import pandas as pd
import yfinance as yf
from pathlib import Path


def normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the index is always UTC-aware."""
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df


def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns from yfinance to simple names."""
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def update_data(interval: str, period: str, output_dir: Path):
    print(f"Updating {interval}...")
    output_file = output_dir / f"btc_{interval}.parquet"

    new_df = yf.download(
        "BTC-USD",
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    new_df = flatten_columns(new_df)          # ← flatten before anything else
    new_df = normalize_index(new_df.sort_index())

    if output_file.exists():
        old_df = flatten_columns(pd.read_parquet(output_file))
        old_df = normalize_index(old_df)

        df = pd.concat([old_df, new_df])
        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()
    else:
        df = new_df

    df.to_parquet(output_file)
    print(f"Saved {len(df):,} rows.")

def main():
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    downloads = {
        "1m": "7d",
        "5m": "60d",
        "15m": "60d",
        "60m": "730d",
        "90m": "60d",
    }

    for interval, period in downloads.items():
        update_data(interval, period, output_dir)

    print("Done!")


if __name__ == "__main__":
    main()