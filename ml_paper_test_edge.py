"""
paper_test/paper_test_edge.py

Signal generator for the paper trading system (15-minute horizon only).
Imported by paper_trade.py — do not run directly.

Exposes:
    get_signal(portfolio_value, available_balance) -> dict
"""

from __future__ import annotations

import base64
import math
import os
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from dotenv import load_dotenv
from scipy.stats import norm, laplace

warnings.filterwarnings("ignore", category=DeprecationWarning)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# ── Credentials ───────────────────────────────────────────────────────────────

TIINGO_TOKEN    = os.environ["TIINGO_API_KEY"]
KALSHI_KEY_ID   = os.environ["KALSHI_API_KEY_ID"]
KALSHI_KEY_PATH = Path(os.environ["KALSHI_PRIVATE_KEY_PATH"])
KALSHI_BASE_URL = os.getenv(
    "KALSHI_BASE_URL",
    "https://external-api.kalshi.com/trade-api/v2",
).rstrip("/")

# ── Paths ─────────────────────────────────────────────────────────────────────

PROJECT_ROOT  = Path(__file__).resolve().parent.parent
MODEL_FILE    = PROJECT_ROOT / "models/big_ngboost_calibrated/ngboost_15m.joblib"
RAW_FILE      = PROJECT_ROOT / "data/raw/btc_1m.parquet"
FEATURE_FILE  = PROJECT_ROOT / "data/features/btc_1m_features.parquet"

# ── Constants ─────────────────────────────────────────────────────────────────

KALSHI_SERIES         = "KXBTC15M"
HORIZON_MINUTES       = 15
CONTRACT_VALUE        = 1.00
HTTP_TIMEOUT          = 20
MIN_MINUTES_TO_CLOSE  = 6
KELLY_FRACTION        = 0.5
MAX_POSITION_FRACTION = 0.10
MIN_NET_EDGE          = 0.05



# ── Fees ──────────────────────────────────────────────────────────────────────

def kalshi_taker_fee(n_contracts: int, price: float) -> float:
    price = max(0.0001, min(0.9999, price))
    raw   = n_contracts * 0.07 * CONTRACT_VALUE * price * (1 - price)
    return math.ceil(raw * 100) / 100


def fee_per_contract(price: float) -> float:
    return kalshi_taker_fee(1, price)


# ── Kelly ─────────────────────────────────────────────────────────────────────

def kelly_contracts(
    net_edge: float,
    price: float,
    portfolio_value: float,
    available_balance: float,
    direction: str,
) -> tuple[int, float]:
    price  = max(0.0001, min(0.9999, price))
    f_star = (
        net_edge * price / (1 - price) if direction == "buy"
        else net_edge * (1 - price) / price
    )
    f_used      = min(max(f_star, 0.0) * KELLY_FRACTION, MAX_POSITION_FRACTION)
    dollars     = min(f_used * portfolio_value, max(available_balance, 0.0))
    n_contracts = int(dollars / CONTRACT_VALUE)
    return n_contracts, n_contracts * CONTRACT_VALUE


# ── Tiingo ────────────────────────────────────────────────────────────────────

def fetch_tiingo_1m(lookback_days: int = 5) -> pd.DataFrame:
    end   = datetime.now(timezone.utc)
    start = end - timedelta(days=lookback_days)

    resp = requests.get(
        "https://api.tiingo.com/tiingo/crypto/prices",
        params={
            "tickers":      "btcusd",
            "startDate":    start.strftime("%Y-%m-%d"),
            "endDate":      end.strftime("%Y-%m-%d"),
            "resampleFreq": "1min",
            "token":        TIINGO_TOKEN,
        },
        timeout=HTTP_TIMEOUT,
    )
    resp.raise_for_status()

    payload = resp.json()
    if not payload or not payload[0].get("priceData"):
        raise RuntimeError("Tiingo returned no data.")

    df = pd.DataFrame(payload[0]["priceData"])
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
    return df[df.index < pd.Timestamp.now(tz="UTC").floor("min")]


def update_raw_data() -> pd.DataFrame:
    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_df = fetch_tiingo_1m()

    if RAW_FILE.exists():
        old_df = pd.read_parquet(RAW_FILE)
        if old_df.index.tz is None:
            old_df.index = old_df.index.tz_localize("UTC")
        df = pd.concat([old_df, new_df])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    else:
        df = new_df

    df.to_parquet(RAW_FILE)
    return df


# ── Features ──────────────────────────────────────────────────────────────────

def generate_features(df: pd.DataFrame) -> pd.DataFrame:
    f      = pd.DataFrame(index=df.index)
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

    # Returns
    for n in [1, 2, 3, 4, 5, 10, 15, 20, 30, 60, 120, 240]:
        f[f"log_return_{n}m"] = np.log(close / close.shift(n))

    # Bollinger bands
    for window in [10, 20, 50]:
        sma   = close.rolling(window).mean()
        std   = close.rolling(window).std()
        upper = sma + 2 * std
        lower = sma - 2 * std
        bw    = upper - lower
        f[f"bb_position_{window}"] = (close - sma) / (std + 1e-10)
        f[f"bb_width_{window}"]    = bw / close
        f[f"bb_pct_{window}"]      = (close - lower) / (bw + 1e-10)

    # MACD
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd   = ema_12 - ema_26
    signal = macd.ewm(span=9, adjust=False).mean()
    f["macd_line"]      = macd / close
    f["macd_signal"]    = signal / close
    f["macd_histogram"] = (macd - signal) / close
    f["macd_cross"]     = np.sign(macd - signal) - np.sign((macd - signal).shift(1))

    # Realized volatility
    log_ret_1m = f["log_return_1m"]
    for w in [5, 10, 15, 30, 60, 120, 240]:
        f[f"realized_vol_{w}m"] = log_ret_1m.rolling(w).std()

    f["vol_ratio_5_30"]   = f["realized_vol_5m"]   / (f["realized_vol_30m"]  + 1e-10)
    f["vol_ratio_5_60"]   = f["realized_vol_5m"]   / (f["realized_vol_60m"]  + 1e-10)
    f["vol_ratio_15_60"]  = f["realized_vol_15m"]  / (f["realized_vol_60m"]  + 1e-10)
    f["vol_ratio_30_120"] = f["realized_vol_30m"]  / (f["realized_vol_120m"] + 1e-10)

    vol_mean = f["realized_vol_60m"].rolling(240).mean()
    vol_std  = f["realized_vol_60m"].rolling(240).std()
    f["vol_zscore"] = (f["realized_vol_60m"] - vol_mean) / (vol_std + 1e-10)

    # Garman-Klass volatility
    f["gk_volatility"] = np.sqrt(
        0.5 * np.log(high / low) ** 2
        - (2 * np.log(2) - 1) * np.log(close / open_) ** 2
    )
    for w in [10, 30, 60]:
        f[f"gk_vol_{w}m"] = f["gk_volatility"].rolling(w).mean()

    # RSI
    for period in [7, 14, 21]:
        delta = close.diff()
        gain  = delta.clip(lower=0).rolling(period).mean()
        loss  = (-delta.clip(upper=0)).rolling(period).mean()
        f[f"rsi_{period}"] = 100 - 100 / (1 + gain / (loss + 1e-10))

    f["rsi_divergence_7_14"]  = f["rsi_7"]  - f["rsi_14"]
    f["rsi_divergence_14_21"] = f["rsi_14"] - f["rsi_21"]

    # ATR
    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    for period in [7, 14, 30]:
        f[f"atr_{period}"] = true_range.rolling(period).mean() / close

    # Moving average distances
    for w in [5, 10, 20, 50, 100, 200]:
        f[f"dist_sma_{w}"] = close / close.rolling(w).mean() - 1

    for span in [9, 21, 55]:
        f[f"dist_ema_{span}"] = close / close.ewm(span=span, adjust=False).mean() - 1

    # Microstructure
    bar_range  = (high - low).replace(0, np.nan)
    body       = (close - open_).abs()
    upper_wick = high - pd.concat([close, open_], axis=1).max(axis=1)
    lower_wick = pd.concat([close, open_], axis=1).min(axis=1) - low

    f["close_position"]   = (close - low) / bar_range
    f["body_to_range"]    = body / bar_range
    f["body_direction"]   = np.sign(close - open_)
    f["upper_wick_ratio"] = upper_wick / bar_range
    f["lower_wick_ratio"] = lower_wick / bar_range
    f["wick_imbalance"]   = (lower_wick - upper_wick) / bar_range

    net_move_10   = (close - close.shift(10)).abs()
    f["efficiency_ratio_10"] = net_move_10 / (true_range.rolling(10).sum() + 1e-10)
    net_move_30   = (close - close.shift(30)).abs()
    f["efficiency_ratio_30"] = net_move_30 / (true_range.rolling(30).sum() + 1e-10)

    # Volume
    for w in [10, 30, 60, 120]:
        vm = volume.rolling(w).mean()
        vs = volume.rolling(w).std().replace(0, np.nan)
        f[f"volume_zscore_{w}m"] = (volume - vm) / vs

    f["volume_ratio_5_60"]  = volume.rolling(5).mean()  / (volume.rolling(60).mean()  + 1e-10)
    f["volume_ratio_10_60"] = volume.rolling(10).mean() / (volume.rolling(60).mean()  + 1e-10)

    obv     = (volume * np.sign(close.diff())).cumsum()
    obv_sma = obv.rolling(20).mean()
    f["obv_momentum"]            = (obv - obv_sma) / (obv_sma.abs() + 1e-10)
    f["buy_pressure"]            = f["log_return_1m"] * f["volume_zscore_60m"]
    f["close_position_x_volume"] = f["close_position"] * f["volume_zscore_30m"]

    # Tiingo-specific
    if has_notional:
        for w in [10, 30, 60]:
            nm = notional.rolling(w).mean()
            ns = notional.rolling(w).std().replace(0, np.nan)
            f[f"notional_zscore_{w}m"] = (notional - nm) / ns
        f["notional_ratio_10_60"] = (
            notional.rolling(10).mean() / (notional.rolling(60).mean() + 1e-10)
        )

    if has_trades:
        for w in [10, 30, 60]:
            tm = trades.rolling(w).mean()
            ts = trades.rolling(w).std().replace(0, np.nan)
            f[f"trades_zscore_{w}m"] = (trades - tm) / ts
        if has_notional:
            avg_trade_size = notional / (trades + 1e-10)
            f["avg_trade_size_zscore"] = (
                (avg_trade_size - avg_trade_size.rolling(60).mean())
                / (avg_trade_size.rolling(60).std() + 1e-10)
            )

    # Momentum
    for w in [5, 10, 20, 60]:
        f[f"roc_{w}"] = close / close.shift(w) - 1

    f["momentum_accel_5"]  = f["roc_5"]  - f["roc_5"].shift(5)
    f["momentum_accel_15"] = f["log_return_15m"] - f["log_return_15m"].shift(15)

    # VWAP
    typical_price = (high + low + close) / 3
    for w in [30, 60]:
        vwap = (typical_price * volume).rolling(w).sum() / (volume.rolling(w).sum() + 1e-10)
        f[f"dist_vwap_{w}"] = close / vwap - 1

    # Price z-score
    for w in [30, 60, 120]:
        f[f"price_zscore_{w}"] = (
            (close - close.rolling(w).mean()) / (close.rolling(w).std() + 1e-10)
        )

    # Time
    mins = df.index.hour * 60 + df.index.minute
    f["hour_sin"]   = np.sin(2 * np.pi * df.index.hour / 24)
    f["hour_cos"]   = np.cos(2 * np.pi * df.index.hour / 24)
    f["minute_sin"] = np.sin(2 * np.pi * mins / 1440)
    f["minute_cos"] = np.cos(2 * np.pi * mins / 1440)
    f["dow_sin"]    = np.sin(2 * np.pi * df.index.dayofweek / 7)
    f["dow_cos"]    = np.cos(2 * np.pi * df.index.dayofweek / 7)
    f["is_weekend"] = (df.index.dayofweek >= 5).astype(int)

    hour = df.index.hour
    f["is_asia_session"]    = ((hour >= 0)  & (hour < 8)).astype(int)
    f["is_eu_session"]      = ((hour >= 7)  & (hour < 16)).astype(int)
    f["is_us_session"]      = ((hour >= 13) & (hour < 22)).astype(int)
    f["is_session_overlap"] = (
        ((hour >= 7) & (hour < 9)) | ((hour >= 13) & (hour < 16))
    ).astype(int)

    # ADX
    high_diff = high.diff()
    low_diff  = -low.diff()
    plus_dm   = high_diff.where((high_diff > low_diff) & (high_diff > 0), 0.0)
    minus_dm  = low_diff.where((low_diff > high_diff) & (low_diff > 0), 0.0)

    for period in [14, 28]:
        atr_p    = true_range.rolling(period).mean()
        plus_di  = 100 * plus_dm.rolling(period).mean()  / (atr_p + 1e-10)
        minus_di = 100 * minus_dm.rolling(period).mean() / (atr_p + 1e-10)
        dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
        f[f"adx_{period}"]            = dx.rolling(period).mean()
        f[f"di_differential_{period}"] = plus_di - minus_di

    return f.copy().replace([np.inf, -np.inf], np.nan)

# ── Model inference ───────────────────────────────────────────────────────────

def predict_prob_above(
    features: pd.DataFrame,
    origin_price: float,
    strike: float,
) -> tuple[float, float, float]:
    """
    Returns (prob_above, prob_low, prob_high).
    prob_above is np.nan if in no-trade zone.
    prob_low and prob_high are the uncertainty band edges.
    """
    bundle         = joblib.load(MODEL_FILE)
    model          = bundle["model"]
    calibrator     = bundle["calibrator"]
    target_scale   = bundle.get("target_scale", 10_000.0)
    feature_cols   = bundle["feature_columns"]
    no_trade_low   = bundle.get("no_trade_low",  0.40)
    no_trade_high  = bundle.get("no_trade_high", 0.65)
    coverage_curve = bundle.get("coverage_curve", None)

    missing = [c for c in feature_cols if c not in features.columns]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    X_live = features[feature_cols].dropna().iloc[[-1]]
    if X_live.empty:
        raise RuntimeError("No complete feature row available.")

    dist                = model.pred_dist(X_live)
    mean_bps            = dist.params["loc"][0]
    std_bps             = dist.params["scale"][0]
    required_return_bps = np.log(strike / origin_price) * target_scale

    raw_cdf        = float(laplace.cdf(required_return_bps, loc=mean_bps, scale=std_bps))
    calibrated_cdf = float(calibrator.predict([raw_cdf])[0])
    prob_above     = 1.0 - calibrated_cdf

    # ADD THESE DEBUG LINES TEMPORARILY
    print(f"  DEBUG: origin_price={origin_price:.2f}  strike={strike:.2f}")
    print(f"  DEBUG: required_return_bps={required_return_bps:.4f}")
    print(f"  DEBUG: mean_bps={mean_bps:.4f}  std_bps={std_bps:.4f}")
    print(f"  DEBUG: raw_cdf={raw_cdf:.6f}  prob_above={prob_above:.6f}")

    if coverage_curve is not None:
        cal_error = float(np.interp(
            prob_above,
            coverage_curve["prob_levels"],
            coverage_curve["calibration_errors"],
        ))
    else:
        cal_error = 0.025

    prob_low  = float(np.clip(prob_above - cal_error, 0.0, 1.0))
    prob_high = float(np.clip(prob_above + cal_error, 0.0, 1.0))

    if no_trade_low <= prob_above <= no_trade_high:
        return np.nan, prob_low, prob_high

    return prob_above, prob_low, prob_high



# ── Kalshi API ────────────────────────────────────────────────────────────────

def _sign(method: str, path: str) -> dict:
    key_data    = KALSHI_KEY_PATH.read_bytes()
    private_key = serialization.load_pem_private_key(key_data, password=None)
    ts_ms       = str(int(time.time() * 1000))
    message     = f"{ts_ms}{method.upper()}{path.split('?')[0]}".encode()
    sig = private_key.sign(
        message,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=padding.PSS.DIGEST_LENGTH,
        ),
        hashes.SHA256(),
    )
    return {
        "KALSHI-ACCESS-KEY":       KALSHI_KEY_ID,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
        "KALSHI-ACCESS-TIMESTAMP": ts_ms,
    }


def kalshi_get(endpoint: str, params: dict | None = None, auth: bool = False) -> dict:
    url  = f"{KALSHI_BASE_URL}/{endpoint.lstrip('/')}"
    path = urlparse(url).path
    hdrs = _sign("GET", path) if auth else {}
    resp = requests.get(url, headers=hdrs, params=params, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    v  = value.strip()
    v  = v[:-1] + "+00:00" if v.endswith("Z") else v
    dt = datetime.fromisoformat(v)
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def get_next_market(now: datetime) -> dict | None:
    data    = kalshi_get(
        "/markets",
        {"series_ticker": KALSHI_SERIES, "status": "open", "limit": 100},
    )
    markets = data.get("markets", [])

    bucket        = (now.minute // 15) * 15
    next_boundary = now.replace(minute=bucket, second=0, microsecond=0) + timedelta(minutes=15)

    best, best_diff = None, float("inf")
    for m in markets:
        close = parse_time(
            m.get("close_time")
            or m.get("expected_expiration_time")
            or m.get("expiration_time")
        )
        if close is None or close <= now:
            continue
        diff = abs((close - next_boundary).total_seconds())
        if diff < best_diff:
            best, best_diff = m, diff

    return best if best is not None and best_diff <= 300 else None


# ── Main signal function (called by paper_trade.py) ───────────────────────────

def get_signal(
    portfolio_value: float,
    available_balance: float,
) -> dict:
    """
    Returns a signal dict. All keys always present.
    decision: "BUY YES" | "SELL YES" | "PASS"
    """
    now = datetime.now(timezone.utc)

    # 1. Market
    market = get_next_market(now)
    if market is None:
        return {"decision": "PASS", "reason": "No suitable market found.", "now": now}

    ticker = market["ticker"]
    strike = float(market.get("floor_strike", 0))
    close_time = parse_time(
        market.get("close_time")
        or market.get("expected_expiration_time")
        or market.get("expiration_time")
    )

    if strike <= 0 or close_time is None:
        return {"decision": "PASS", "reason": "Invalid market data.", "now": now}

    minutes_to_close = (close_time - now).total_seconds() / 60
    if minutes_to_close < MIN_MINUTES_TO_CLOSE:
        return {
            "decision": "PASS",
            "reason":   f"Only {minutes_to_close:.1f} min to close.",
            "now":      now,
        }

    # 2. Bid/ask
    yes_bid_raw = market.get("yes_bid_dollars") or market.get("yes_bid")
    yes_ask_raw = market.get("yes_ask_dollars") or market.get("yes_ask")
    if yes_bid_raw is None or yes_ask_raw is None:
        return {"decision": "PASS", "reason": "Missing YES bid/ask.", "now": now}

    yes_bid = float(yes_bid_raw)
    yes_ask = float(yes_ask_raw)
    if yes_bid > 1: yes_bid /= 100
    if yes_ask > 1: yes_ask /= 100

    # 3. Data + features
    df           = update_raw_data()
    origin_price = float(df["Close"].iloc[-1])
    features     = generate_features(df)
    FEATURE_FILE.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURE_FILE)

    # 4. Model — returns (prob_above, prob_low, prob_high)
    model_prob, prob_low, prob_high = predict_prob_above(
        features, origin_price, strike
    )

    # 5. No-trade zone — driven by model bundle, not hardcoded constants
    if np.isnan(model_prob):
        return {
            "decision":     "PASS",
            "reason":       "Model in no-trade zone — calibration unreliable here.",
            "now":          now,
            "ticker":       ticker,
            "strike":       strike,
            "yes_bid":      yes_bid,
            "yes_ask":      yes_ask,
            "close_time":   close_time,
            "origin_price": origin_price,
            "prob_low":     prob_low,
            "prob_high":    prob_high,
        }

    # 6. Edge — use conservative band edges, not the point estimate
    # BUY YES:  market ask must be below prob_low  (low end of our band)
    # SELL YES: market bid must be above prob_high (high end of our band)
    raw_buy  = prob_low  - yes_ask
    raw_sell = yes_bid   - prob_high
    net_buy  = raw_buy  - fee_per_contract(yes_ask)
    net_sell = raw_sell - fee_per_contract(yes_bid)

    if net_buy >= net_sell and net_buy >= MIN_NET_EDGE:
        direction, net_edge, raw_edge, trade_price, dir_key = (
            "BUY YES", net_buy, raw_buy, yes_ask, "buy"
        )
    elif net_sell > net_buy and net_sell >= MIN_NET_EDGE:
        direction, net_edge, raw_edge, trade_price, dir_key = (
            "SELL YES", net_sell, raw_sell, yes_bid, "sell"
        )
    else:
        return {
            "decision":     "PASS",
            "reason":       f"Best net edge {max(net_buy, net_sell):+.2%} < {MIN_NET_EDGE:.2%}.",
            "now":          now,
            "ticker":       ticker,
            "strike":       strike,
            "model_prob":   model_prob,
            "prob_low":     prob_low,
            "prob_high":    prob_high,
            "yes_bid":      yes_bid,
            "yes_ask":      yes_ask,
            "close_time":   close_time,
            "origin_price": origin_price,
            "net_buy":      net_buy,
            "net_sell":     net_sell,
        }

    # 7. Kelly
    n_contracts, dollar_allocation = kelly_contracts(
        net_edge, trade_price, portfolio_value, available_balance, dir_key
    )

    if n_contracts == 0:
        return {
            "decision": "PASS",
            "reason":   "Kelly allocation rounds to 0 contracts.",
            "now":      now,
        }

    total_fee = kalshi_taker_fee(n_contracts, trade_price)

    return {
        "decision":          direction,
        "now":               now,
        "ticker":            ticker,
        "strike":            strike,
        "close_time":        close_time,
        "minutes_to_close":  minutes_to_close,
        "origin_price":      origin_price,
        "model_prob":        model_prob,
        "prob_low":          prob_low,
        "prob_high":         prob_high,
        "yes_bid":           yes_bid,
        "yes_ask":           yes_ask,
        "trade_price":       trade_price,
        "raw_edge":          raw_edge,
        "net_edge":          net_edge,
        "n_contracts":       n_contracts,
        "dollar_allocation": dollar_allocation,
        "total_fee":         total_fee,
        "net_cost":          dollar_allocation + total_fee,
        "direction_key":     dir_key,
        "reason":            "Signal qualifies.",
    }