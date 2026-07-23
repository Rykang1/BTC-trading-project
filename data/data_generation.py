import yfinance as yf
from pathlib import Path
import os


def main():
    # Create output directory
    output_dir = Path("data/raw")
    output_dir.mkdir(parents=True, exist_ok=True)

    # interval -> maximum supported period
    downloads = {
        "1m": "7d",
        "5m": "60d",
        "15m": "60d",
        "60m": "730d",
        "90m": "60d",
        "1d": "max",
    }

    for interval, period in downloads.items():
        print(f"Downloading {interval} data ({period})...")

        btc = yf.download(
            "BTC-USD",
            period=period,
            interval=interval,
            auto_adjust=False,
            progress=False,
        )

        output_file = output_dir / f"btc_{interval}.parquet"
        if os.path.exists(output_file):
            print("File already exists; Use data_update.py")
            continue
        btc.to_parquet(output_file)

        print(f"  Saved {len(btc):,} rows to {output_file}")

    print("\nDone!")


if __name__ == "__main__":
    main()