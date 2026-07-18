import pandas as pd
import yfinance as yf
from pathlib import Path


def update_data(interval: str, period: str, output_dir: Path):
    print(f"Updating {interval}...")

    output_file = output_dir / f"btc_{interval}.parquet"

    # Download latest data
    new_df = yf.download(
        "BTC-USD",
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    # Datetime is the index
    new_df = new_df.sort_index()

    # Load old data if it exists
    if output_file.exists():
        old_df = pd.read_parquet(output_file)

        # Combine
        df = pd.concat([old_df, new_df])

        # Remove duplicate timestamps
        df = df[~df.index.duplicated(keep="last")]

        # Sort chronologically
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
        "1d": "max",
    }

    for interval, period in downloads.items():
        update_data(interval, period, output_dir)

    print("Done!")


if __name__ == "__main__":
    main()