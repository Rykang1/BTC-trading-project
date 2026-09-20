"""
features_v2.py

Improved feature generation for BTC 1-min NGBoost model.
Grounded in literature findings:
  - Short return lags dominate at short horizons
  - Bollinger bands, MACD, multi-scale volatility are top technical signals
  - Tiingo-specific: VolumeNotional and Trades add signal beyond raw volume
  - Time features need cyclical encoding at multiple periodicities
  - Microstructure features (bar efficiency, wick ratios) matter for
    short-horizon direction
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR     = Path("data/raw")
FEATURE_DIR = Path("data/features")
FEATURE_DIR.mkdir(parents=True, exist_ok=True)

FILES = ["1m"]


def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)

    close  = df["Close"].astype(float)
    open_  = df["Open"].astype(float)
    high   = df["High"].astype(float)
    low    = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    has_notional = "VolumeNotional" in df.columns
    has_trades   = "Trades" in df.columns

    if has_notional:
        notional = df["VolumeNotional"].astype(float)
    if has_trades:
        trades = df["Trades"].astype(float)

    # ── 1. Multi-lag returns (literature: dominant feature at short horizons) ──
    # Fine-grained lags capture autocorrelation and microstructure mean-reversion
    for n in [1, 2, 3, 4, 5, 10, 15, 20, 30, 60, 120, 240]:
        f[f"log_return_{n}m"] = np.log(close / close.shift(n))

    # ── 2. Bollinger bands (top SHAP feature per 2026 paper) ──────────────────
    for window in [10, 20, 50]:
        sma   = close.rolling(window).mean()
        std   = close.rolling(window).std()
        upper = sma + 2 * std
        lower = sma - 2 * std
        band_width = upper - lower

        # Position within band: -1 = at lower, 0 = at mid, +1 = at upper
        f[f"bb_position_{window}"]  = (close - sma) / (std + 1e-10)
        # Band width as fraction of price — captures volatility regime
        f[f"bb_width_{window}"]     = band_width / close
        # Distance from upper/lower as fraction of band width
        f[f"bb_pct_{window}"]       = (close - lower) / (band_width + 1e-10)

    # ── 3. MACD (confirmed top feature by SHAP) ───────────────────────────────
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd_line   = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    f["macd_line"]      = macd_line / close          # normalise by price
    f["macd_signal"]    = signal_line / close
    f["macd_histogram"] = (macd_line - signal_line) / close
    # MACD cross: positive = bullish cross, negative = bearish
    f["macd_cross"] = np.sign(macd_line - signal_line) - np.sign(
        (macd_line - signal_line).shift(1)
    )

    # ── 4. Multi-scale realized volatility ────────────────────────────────────
    log_ret_1m = f["log_return_1m"]
    for w in [5, 10, 15, 30, 60, 120, 240]:
        f[f"realized_vol_{w}m"] = log_ret_1m.rolling(w).std()

    # Volatility ratios — capture vol regime transitions
    f["vol_ratio_5_30"]   = f["realized_vol_5m"]   / (f["realized_vol_30m"]  + 1e-10)
    f["vol_ratio_5_60"]   = f["realized_vol_5m"]   / (f["realized_vol_60m"]  + 1e-10)
    f["vol_ratio_15_60"]  = f["realized_vol_15m"]  / (f["realized_vol_60m"]  + 1e-10)
    f["vol_ratio_30_120"] = f["realized_vol_30m"]  / (f["realized_vol_120m"] + 1e-10)

    # Vol z-score: how unusual is current volatility vs recent history?
    vol_mean = f["realized_vol_60m"].rolling(240).mean()
    vol_std  = f["realized_vol_60m"].rolling(240).std()
    f["vol_zscore"] = (f["realized_vol_60m"] - vol_mean) / (vol_std + 1e-10)

    # ── 5. Garman-Klass volatility (uses OHLC — more efficient than close-only) -
    f["gk_volatility"] = np.sqrt(
        0.5 * np.log(high / low) ** 2
        - (2 * np.log(2) - 1) * np.log(close / open_) ** 2
    )

    # Rolling GK volatility
    for w in [10, 30, 60]:
        f[f"gk_vol_{w}m"] = f["gk_volatility"].rolling(w).mean()

    # ── 6. RSI at multiple periods ────────────────────────────────────────────
    for period in [7, 14, 21]:
        delta    = close.diff()
        gain     = delta.clip(lower=0).rolling(period).mean()
        loss     = (-delta.clip(upper=0)).rolling(period).mean()
        f[f"rsi_{period}"] = 100 - 100 / (1 + gain / (loss + 1e-10))

    # RSI divergence between periods
    f["rsi_divergence_7_14"]  = f["rsi_7"]  - f["rsi_14"]
    f["rsi_divergence_14_21"] = f["rsi_14"] - f["rsi_21"]

    # ── 7. ATR at multiple scales ─────────────────────────────────────────────
    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    for period in [7, 14, 30]:
        f[f"atr_{period}"] = true_range.rolling(period).mean() / close

    # ── 8. Distance from moving averages ──────────────────────────────────────
    for w in [5, 10, 20, 50, 100, 200]:
        sma = close.rolling(w).mean()
        f[f"dist_sma_{w}"] = close / sma - 1

    # EMA distances
    for span in [9, 21, 55]:
        ema = close.ewm(span=span, adjust=False).mean()
        f[f"dist_ema_{span}"] = close / ema - 1

    # ── 9. Microstructure features ────────────────────────────────────────────
    bar_range = (high - low).replace(0, np.nan)

    # Close position within bar: 1 = closed at high, 0 = closed at low
    f["close_position"] = (close - low) / bar_range

    # Body vs range — how decisive was the bar?
    body = (close - open_).abs()
    f["body_to_range"]  = body / bar_range
    f["body_direction"] = np.sign(close - open_)

    # Wick ratios
    upper_wick = high - pd.concat([close, open_], axis=1).max(axis=1)
    lower_wick = pd.concat([close, open_], axis=1).min(axis=1) - low
    f["upper_wick_ratio"] = upper_wick / bar_range
    f["lower_wick_ratio"] = lower_wick / bar_range
    f["wick_imbalance"]   = (lower_wick - upper_wick) / bar_range  # positive = bullish

    # Price efficiency ratio: net move / total path — low = choppy, high = trending
    net_move    = (close - close.shift(10)).abs()
    total_path  = true_range.rolling(10).sum()
    f["efficiency_ratio_10"] = net_move / (total_path + 1e-10)

    net_move_30   = (close - close.shift(30)).abs()
    total_path_30 = true_range.rolling(30).sum()
    f["efficiency_ratio_30"] = net_move_30 / (total_path_30 + 1e-10)

    # ── 10. Volume features ───────────────────────────────────────────────────
    for w in [10, 30, 60, 120]:
        vol_mean = volume.rolling(w).mean()
        vol_std  = volume.rolling(w).std().replace(0, np.nan)
        f[f"volume_zscore_{w}m"] = (volume - vol_mean) / vol_std

    # Volume trend
    f["volume_ratio_5_60"]  = volume.rolling(5).mean()  / (volume.rolling(60).mean()  + 1e-10)
    f["volume_ratio_10_60"] = volume.rolling(10).mean() / (volume.rolling(60).mean()  + 1e-10)

    # On-balance volume (OBV) momentum
    direction = np.sign(close.diff())
    obv       = (volume * direction).cumsum()
    obv_sma   = obv.rolling(20).mean()
    f["obv_momentum"] = (obv - obv_sma) / (obv_sma.abs() + 1e-10)

    # Price × volume interaction (buying/selling pressure)
    f["buy_pressure"]  = f["log_return_1m"] * f["volume_zscore_60m"]
    f["close_position_x_volume"] = f["close_position"] * f["volume_zscore_30m"]

    # Tiingo-specific: notional and trade count
    if has_notional:
        for w in [10, 30, 60]:
            not_mean = notional.rolling(w).mean()
            not_std  = notional.rolling(w).std().replace(0, np.nan)
            f[f"notional_zscore_{w}m"] = (notional - not_mean) / not_std
        f["notional_ratio_10_60"] = (
            notional.rolling(10).mean() / (notional.rolling(60).mean() + 1e-10)
        )

    if has_trades:
        for w in [10, 30, 60]:
            tr_mean = trades.rolling(w).mean()
            tr_std  = trades.rolling(w).std().replace(0, np.nan)
            f[f"trades_zscore_{w}m"] = (trades - tr_mean) / tr_std
        # Trade size = notional / trade count — large trades = institutional
        if has_notional:
            avg_trade_size = notional / (trades + 1e-10)
            f["avg_trade_size_zscore"] = (
                (avg_trade_size - avg_trade_size.rolling(60).mean())
                / (avg_trade_size.rolling(60).std() + 1e-10)
            )

    # ── 11. Momentum / rate of change ────────────────────────────────────────
    for w in [5, 10, 20, 60]:
        f[f"roc_{w}"] = close / close.shift(w) - 1

    # Momentum acceleration: is momentum speeding up or slowing down?
    f["momentum_accel_5"]  = f["roc_5"]  - f["roc_5"].shift(5)
    f["momentum_accel_15"] = f["log_return_15m"] - f["log_return_15m"].shift(15)

    # ── 12. Mean reversion features ───────────────────────────────────────────
    # Deviation from VWAP proxy (SMA * volume weighted)
    typical_price = (high + low + close) / 3
    for w in [30, 60]:
        vwap_proxy = (typical_price * volume).rolling(w).sum() / (volume.rolling(w).sum() + 1e-10)
        f[f"dist_vwap_{w}"] = close / vwap_proxy - 1

    # Z-score of price relative to recent distribution
    for w in [30, 60, 120]:
        f[f"price_zscore_{w}"] = (
            (close - close.rolling(w).mean())
            / (close.rolling(w).std() + 1e-10)
        )

    # ── 13. Cyclical time features ────────────────────────────────────────────
    mins_since_midnight = df.index.hour * 60 + df.index.minute

    # Hour of day (24-hour cycle)
    f["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)

    # Minute of day (1440-minute cycle)
    f["minute_sin"] = np.sin(2 * np.pi * mins_since_midnight / 1440)
    f["minute_cos"] = np.cos(2 * np.pi * mins_since_midnight / 1440)

    # Day of week (7-day cycle) — crypto has weekend effects
    f["dow_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    f["dow_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)

    f["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    # Hour buckets that matter for BTC: Asia open, EU open, US open
    hour = df.index.hour
    f["is_asia_session"]    = ((hour >= 0)  & (hour < 8)).astype(int)
    f["is_eu_session"]      = ((hour >= 7)  & (hour < 16)).astype(int)
    f["is_us_session"]      = ((hour >= 13) & (hour < 22)).astype(int)
    f["is_session_overlap"] = (
        ((hour >= 7) & (hour < 9)) |    # Asia/EU overlap
        ((hour >= 13) & (hour < 16))    # EU/US overlap
    ).astype(int)

    # ── 14. Regime detection features ────────────────────────────────────────
    # Trending vs ranging: ADX proxy using directional movement
    high_diff = high.diff()
    low_diff  = -low.diff()
    plus_dm   = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0.0)
    minus_dm  = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0.0)

    for period in [14, 28]:
        atr_p     = true_range.rolling(period).mean()
        plus_di   = 100 * plus_dm.rolling(period).mean()  / (atr_p + 1e-10)
        minus_di  = 100 * minus_dm.rolling(period).mean() / (atr_p + 1e-10)
        dx        = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        f[f"adx_{period}"]       = dx.rolling(period).mean()
        f[f"di_differential_{period}"] = plus_di - minus_di   # positive = uptrend

    # ── Clean up ──────────────────────────────────────────────────────────────
    return f.replace([np.inf, -np.inf], np.nan)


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

        features = generate_features(df)

        # Report feature count and NaN situation before dropna
        total_cols  = len(features.columns)
        usable_rows = features.dropna().shape[0]
        print(f"  Generated {total_cols} features")
        print(f"  Usable rows after dropna: {usable_rows:,} / {len(features):,}")
        print(f"  Warmup cost: {len(features) - usable_rows:,} rows")

        outfile = FEATURE_DIR / f"btc_{timeframe}_features.parquet"
        features.to_parquet(outfile)
        print(f"  Saved → {outfile}")


if __name__ == "__main__":
    main()