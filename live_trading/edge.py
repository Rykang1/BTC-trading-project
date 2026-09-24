"""
paper_test/paper_test_edge.py

Signal generator for the paper trading system (15-minute horizon).
Uses a Black-Scholes-adjacent binary option model.

Imported by paper_test_run.py — do not run directly.

Exposes:
    get_signal(portfolio_value, available_balance) -> dict

Model:
    P(YES) = Student-t CDF(d2), then Platt-calibrated per vol bucket

    d2 = ln(S/K) / (σ₁₅ₘ × VOL_SCALE × time_scale)

    where:
        S          = current BTC price
        K          = Kalshi strike (floor_strike = reference price at window open)
        σ₁₅ₘ       = blended std of one 15-min log-return
        VOL_SCALE  = 0.8684  (backtest-fitted)
        time_scale = sqrt(remaining / 16.0)

    Platt calibration — per volatility bucket:
        raw d2 → Student-t CDF → raw_prob
        calibrated_prob = sigmoid(slope * logit(raw_prob) + intercept)

        Bucket edges and per-bucket constants fitted on 53,590 train samples
        using temporal split (no leakage). Each bucket corrects the specific
        underconfidence pattern for that vol regime.

    Why native 15-min units:
        Annualizing produces σ√T ≈ 0.001, making d2 explode to ±20 for
        any realistic price gap. CDF(±20) = 0 or 1 exactly — useless.
        Working in 15-min units gives d2 in the range ±1 to ±4, where
        the CDF resolves to real probabilities like 3%, 15%, 85%.

Edge logic:
    BUY YES  if prob_low  - yes_ask - fee ≥ MIN_NET_EDGE_BUY  (5%)
    SELL YES if yes_bid   - prob_high - fee ≥ MIN_NET_EDGE_SELL (13%)
"""

from __future__ import annotations

import base64
import math
import os
import re
import time
import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from dotenv import load_dotenv
from scipy.special import expit, logit
from scipy.stats import t as student_t

warnings.filterwarnings("ignore", category=DeprecationWarning)

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# ── Credentials ───────────────────────────────────────────────────────────────

KALSHI_KEY_ID   = os.environ["KALSHI_API_KEY_ID"]
KALSHI_KEY_PATH = Path(os.environ["KALSHI_PRIVATE_KEY_PATH"])
KALSHI_BASE_URL = os.getenv(
    "KALSHI_BASE_URL",
    "https://external-api.kalshi.com/trade-api/v2",
).rstrip("/")

# ── Paths ─────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Constants ─────────────────────────────────────────────────────────────────

KALSHI_SERIES         = "KXBTC15M"
CONTRACT_VALUE        = 1.00
HTTP_TIMEOUT          = 20
KELLY_FRACTION        = 0.5
MAX_POSITION_FRACTION = 0.10
MIN_NET_EDGE_BUY      = 0.06
MIN_NET_EDGE_SELL     = 0.08

# ── Model parameters ──────────────────────────────────────────────────────────

# Student-t degrees of freedom. BTC tails are fat; dof=5 is standard.
T_DOF = 5

# Vol scale: backtest showed model sigma runs ~13% above realized.
# Fitted on 53,590 train samples (temporal split, no leakage).
VOL_SCALE = 0.8684

# Vol windows in 15-min bars.
#   SHORT  =  4 bars ≈  1 hour
#   MEDIUM = 16 bars ≈  4 hours
#   LONG   = 48 bars ≈ 12 hours
VOL_SHORT_BARS    = 4
VOL_MEDIUM_BARS   = 16
VOL_LONG_BARS     = 48
VOL_SHORT_WEIGHT  = 0.50
VOL_MEDIUM_WEIGHT = 0.30
VOL_LONG_WEIGHT   = 0.20

# Garman-Klass vol weight.
GK_WEIGHT = 0.40

# Uncertainty band.
BAND_WIDTH_VOL_FRAC = 0.05
MIN_BAND_WIDTH      = 0.05

# Kalshi markets stop trading before BTC is sampled for settlement.
SETTLEMENT_BUFFER_MINUTES = 1.0
HORIZON_MINUTES           = 15.0
TOTAL_MINUTES             = HORIZON_MINUTES + SETTLEMENT_BUFFER_MINUTES  # 16.0

# ── Per-bucket Platt calibration ──────────────────────────────────────────────
#
# A single global Platt slope is unstable across data updates because low-vol
# and high-vol regimes need different corrections. Fitting per bucket fixes this.
#
# Bucket edges are sigma_scaled (post-VOL_SCALE, pre-time-scale) quintiles
# from the train set. assign_vol_bucket() maps a live sigma_scaled to a label.
#
# Re-fit by running backtest_v4.py and pasting the FITTED CONSTANTS block.

VOL_BUCKET_LABELS = ["very_low", "low", "medium", "high", "very_high"]

# Interior cut points for sigma_scaled. Values below edge[0] → very_low,
# above edge[-1] → very_high.
VOL_BUCKET_EDGES = [0.001267, 0.001608, 0.002021, 0.002736]

# (slope, intercept) per bucket — fitted on train set only.
PLATT_BY_VOL: dict[str, tuple[float, float]] = {
    "very_low":  (1.0926,  0.0484),
    "low":       (1.1277,  0.0002),
    "medium":    (1.2681, -0.0843),
    "high":      (1.2709,  0.0387),
    "very_high": (1.5324,  0.0207),
}

# Global fallback — used if bucket lookup fails (should never happen in practice).
PLATT_SLOPE_GLOBAL     = 1.2386
PLATT_INTERCEPT_GLOBAL = 0.0036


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
    f_used  = min(max(f_star, 0.0) * KELLY_FRACTION, MAX_POSITION_FRACTION)
    dollars = min(f_used * portfolio_value, max(available_balance, 0.0))

    # BUY YES  costs `price` per contract (your max loss)
    # SELL YES costs `1 - price` per contract (your max loss if YES wins)
    cost_per_contract = price if direction == "buy" else (1.0 - price)
    cost_per_contract = max(cost_per_contract, 0.01)

    n_contracts = int(dollars / cost_per_contract)
    dollar_allocation = n_contracts * cost_per_contract
    return n_contracts, dollar_allocation


# ── Price data ────────────────────────────────────────────────────────────────

def fetch_yfinance_1m(lookback_days: int = 3) -> pd.DataFrame:
    """Fetch 1-min BTC-USD bars from Yahoo Finance."""
    df = yf.download(
        "BTC-USD",
        period=f"{lookback_days}d",
        interval="1m",
        progress=False,
        auto_adjust=True,
    )

    if df.empty:
        raise RuntimeError("yfinance returned no BTC-USD data.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    df = df[df.index < pd.Timestamp.now(tz="UTC").floor("min")]
    df = df[df["Close"].notna() & (df["Close"] > 0)]
    df = df.sort_index()

    if df.empty:
        raise RuntimeError("yfinance returned no valid bars after filtering.")

    print(f"  YFINANCE: fetched {len(df)} bars  "
          f"latest={df.index[-1].strftime('%Y-%m-%d %H:%M UTC')}")
    return df


def get_price_data() -> pd.DataFrame:
    df = fetch_yfinance_1m()

    last_fresh_time = df.index[-1]
    now_utc         = pd.Timestamp.now(tz="UTC")
    age_minutes     = (now_utc - last_fresh_time).total_seconds() / 60
    if age_minutes > 5:
        raise RuntimeError(
            f"yfinance returned stale data: most recent bar is "
            f"{age_minutes:.1f} min old (bar timestamp: {last_fresh_time})."
        )

    return df


# ── Strike extraction ─────────────────────────────────────────────────────────

def extract_strike(market: dict) -> float:
    candidates = {}
    for key in ("floor_strike", "cap_strike", "strike_price", "strike"):
        val = market.get(key)
        if val is not None:
            try:
                candidates[key] = float(val)
            except (TypeError, ValueError):
                pass

    print(f"  STRIKE candidates: {candidates}")

    for key in ("floor_strike", "cap_strike", "strike_price", "strike"):
        if key in candidates and candidates[key] > 0:
            print(f"  STRIKE using field='{key}' value={candidates[key]:.2f}")
            return candidates[key]

    ticker = market.get("ticker", "")
    for part in ticker.split("-"):
        if part.startswith("T") and part[1:].isdigit():
            val = float(part[1:])
            print(f"  STRIKE parsed from ticker '{ticker}' → {val:.2f}")
            return val

    for field in ("yes_sub_title", "title", "subtitle", "question"):
        text = market.get(field, "") or ""
        match = re.search(r"\$?([\d,]+(?:\.\d+)?)", text.replace(",", ""))
        if match:
            val = float(match.group(1).replace(",", ""))
            if val > 1000:
                print(f"  STRIKE parsed from {field}='{text}' → {val:.2f}")
                return val

    print(f"  STRIKE ERROR: could not determine strike. "
          f"Market keys: {list(market.keys())}")
    return 0.0


# ── Volatility estimation ─────────────────────────────────────────────────────

def resample_to_15m(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("15min").agg({
        "Open":   "first",
        "High":   "max",
        "Low":    "min",
        "Close":  "last",
        "Volume": "sum",
    }).dropna()


def estimate_vol_15m(df: pd.DataFrame) -> tuple[float, float]:
    """
    Returns (sigma_scaled, sigma_uncertainty) in native 15-minute units.
    sigma_scaled = sigma_raw * VOL_SCALE.
    sigma_uncertainty is used for the band width but NOT for bucket assignment.
    """
    df15 = resample_to_15m(df)

    if len(df15) < VOL_LONG_BARS + 1:
        raise RuntimeError(
            f"Need at least {VOL_LONG_BARS + 1} 15-min bars; "
            f"only have {len(df15)}."
        )

    close = df15["Close"].astype(float)
    high  = df15["High"].astype(float)
    low   = df15["Low"].astype(float)
    open_ = df15["Open"].astype(float)

    log_ret = np.log(close / close.shift(1)).dropna()

    vol_short  = float(log_ret.iloc[-VOL_SHORT_BARS:].std())
    vol_medium = float(log_ret.iloc[-VOL_MEDIUM_BARS:].std())
    vol_long   = float(log_ret.iloc[-VOL_LONG_BARS:].std())

    cc_vol = (
        VOL_SHORT_WEIGHT  * vol_short
        + VOL_MEDIUM_WEIGHT * vol_medium
        + VOL_LONG_WEIGHT   * vol_long
    )

    h = np.log(high  / open_).iloc[-VOL_SHORT_BARS:]
    l = np.log(low   / open_).iloc[-VOL_SHORT_BARS:]
    c = np.log(close / open_).iloc[-VOL_SHORT_BARS:]
    gk_sq      = 0.5 * (h - l) ** 2 - (2 * math.log(2) - 1) * c ** 2
    gk_per_bar = np.sqrt(gk_sq.clip(lower=0.0))
    gk_vol     = float(gk_per_bar.mean())

    sigma_raw    = (1.0 - GK_WEIGHT) * cc_vol + GK_WEIGHT * gk_vol
    sigma_raw    = max(sigma_raw, 1e-8)
    sigma_scaled = sigma_raw * VOL_SCALE

    components        = np.array([vol_short, vol_medium, vol_long, gk_vol])
    sigma_uncertainty = float((components.max() - components.min()) / 2.0)

    print(f"  VOL 15m: short={vol_short:.5f}  medium={vol_medium:.5f}  "
          f"long={vol_long:.5f}  gk={gk_vol:.5f}")
    print(f"  VOL 15m: raw={sigma_raw:.5f}  scaled={sigma_scaled:.5f}  "
          f"uncertainty=±{sigma_uncertainty:.5f}")

    return sigma_scaled, sigma_uncertainty


# ── Vol bucket assignment ─────────────────────────────────────────────────────

def assign_vol_bucket(sigma_scaled: float) -> str:
    """
    Maps sigma_scaled (post-VOL_SCALE, pre-time-scale) to a bucket label.
    Edges are train-set quintiles — must match VOL_BUCKET_EDGES exactly.
    """
    for i, edge in enumerate(VOL_BUCKET_EDGES):
        if sigma_scaled < edge:
            return VOL_BUCKET_LABELS[i]
    return VOL_BUCKET_LABELS[-1]


# ── Calibration ───────────────────────────────────────────────────────────────

def calibrate_prob(raw_prob: float, sigma_scaled: float) -> float:
    """
    Platt scaling with per-vol-bucket constants.

    sigma_scaled determines which (slope, intercept) pair to use.
    All three band probabilities (centre, low, high) use the SAME bucket
    — determined once from sigma_scaled, not re-evaluated per band value.

    Re-fit constants by running backtest_v4.py.
    """
    bucket           = assign_vol_bucket(sigma_scaled)
    slope, intercept = PLATT_BY_VOL.get(
        bucket, (PLATT_SLOPE_GLOBAL, PLATT_INTERCEPT_GLOBAL)
    )
    lo  = float(logit(np.clip(raw_prob, 1e-6, 1.0 - 1e-6)))
    cal = float(expit(slope * lo + intercept))
    return float(np.clip(cal, 1e-6, 1.0 - 1e-6))


# ── Binary option pricing ─────────────────────────────────────────────────────

def bs_binary_prob_15m(
    S: float,
    K: float,
    sigma_eff: float,
    sigma_scaled: float,
) -> tuple[float, float]:
    """
    P(S_T > K) = Student-t CDF(d2), Platt-calibrated per vol bucket.

    sigma_eff    = sigma_scaled * time_scale  (used for d2)
    sigma_scaled = pre-time-scale sigma       (used for bucket lookup only)

    Returns (calibrated_prob, d2).
    """
    if sigma_eff <= 0 or S <= 0 or K <= 0:
        return float("nan"), float("nan")

    d2       = math.log(S / K) / sigma_eff
    raw_prob = float(np.clip(student_t.cdf(d2, df=T_DOF), 1e-6, 1.0 - 1e-6))
    cal_prob = calibrate_prob(raw_prob, sigma_scaled)

    return cal_prob, d2


def predict_prob_above(
    df: pd.DataFrame,
    origin_price: float,
    strike: float,
    T_minutes: float,
) -> tuple[float, float, float]:
    """
    Returns (prob_above, prob_low, prob_high).

    sigma_scaled is computed once and used for both pricing and bucket
    assignment. All three band probabilities share the same bucket.
    """
    sigma_scaled, sigma_unc = estimate_vol_15m(df)

    remaining   = max(T_minutes, 1.0)
    time_scale  = math.sqrt(remaining / TOTAL_MINUTES)
    time_weight = remaining / TOTAL_MINUTES
    sigma_eff   = sigma_scaled * time_scale

    bucket = assign_vol_bucket(sigma_scaled)
    print(f"  MODEL: bucket={bucket}  time_scale={time_scale:.3f}  "
          f"sigma_scaled={sigma_scaled:.5f}  sigma_eff={sigma_eff:.5f}")

    prob_above, d2 = bs_binary_prob_15m(
        origin_price, strike, sigma_eff, sigma_scaled
    )
    if math.isnan(prob_above):
        return float("nan"), float("nan"), float("nan")

    delta_sigma = BAND_WIDTH_VOL_FRAC * sigma_eff + sigma_unc * time_scale * time_weight
    sigma_lo    = max(sigma_eff - delta_sigma, 1e-8)
    sigma_hi    = sigma_eff + delta_sigma

    # Band uses same sigma_scaled for bucket — only sigma_eff varies
    prob_lo, _ = bs_binary_prob_15m(origin_price, strike, sigma_lo, sigma_scaled)
    prob_hi, _ = bs_binary_prob_15m(origin_price, strike, sigma_hi, sigma_scaled)

    raw_low  = min(prob_lo, prob_hi)
    raw_high = max(prob_lo, prob_hi)

    half_min  = MIN_BAND_WIDTH / 2.0
    prob_low  = float(np.clip(min(raw_low,  prob_above - half_min), 0.0, 1.0))
    prob_high = float(np.clip(max(raw_high, prob_above + half_min), 0.0, 1.0))

    print(f"  MODEL: d2={d2:.4f}  delta={delta_sigma:.5f}")
    print(f"  MODEL: prob={prob_above:.4f}  "
          f"raw_band=[{raw_low:.4f}, {raw_high:.4f}]  "
          f"final_band=[{prob_low:.4f}, {prob_high:.4f}]")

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


# ── Main signal function ──────────────────────────────────────────────────────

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

    # 2. Strike
    strike = extract_strike(market)
    if strike <= 0:
        return {"decision": "PASS", "reason": "Could not determine strike.", "now": now}

    # 3. Timing
    close_time = parse_time(
        market.get("close_time")
        or market.get("expected_expiration_time")
        or market.get("expiration_time")
    )
    if close_time is None:
        return {"decision": "PASS", "reason": "Invalid market timing.", "now": now}

    settlement_time   = close_time + timedelta(minutes=SETTLEMENT_BUFFER_MINUTES)
    minutes_to_close  = (close_time - now).total_seconds() / 60
    minutes_to_settle = (settlement_time - now).total_seconds() / 60

    # 4. Bid/ask
    def _parse_price(dollars_val, cents_val):
        raw = dollars_val if dollars_val is not None else cents_val
        if raw is None:
            return None
        v = float(raw)
        if v > 1.0:
            v /= 100.0
        if not (0.0 < v < 1.0):
            return None
        return v

    yes_bid = _parse_price(market.get("yes_bid_dollars"), market.get("yes_bid"))
    yes_ask = _parse_price(market.get("yes_ask_dollars"), market.get("yes_ask"))

    print(f"  BID/ASK: yes_bid_dollars={market.get('yes_bid_dollars')!r}  "
          f"yes_ask_dollars={market.get('yes_ask_dollars')!r}  "
          f"→ yes_bid={yes_bid}  yes_ask={yes_ask}")

    if yes_bid is None or yes_ask is None:
        return {"decision": "PASS", "reason": "Missing or invalid YES bid/ask.", "now": now}
    if yes_bid >= yes_ask:
        return {"decision": "PASS",
                "reason": f"Crossed market: bid={yes_bid:.4f} >= ask={yes_ask:.4f}.",
                "now": now}
    if yes_bid < 0.05 or yes_ask > 0.95:
        return {"decision": "PASS",
                "reason": f"Extreme bid/ask: bid={yes_bid:.4f} ask={yes_ask:.4f} — likely stale or illiquid.",
                "now": now,
                "ticker": ticker,
                "strike": strike,
                "model_prob": 0,
                "prob_low": 0,
                "prob_high": 0}

    # 5. Price data
    df           = get_price_data()
    last_bar     = df.index[-1]
    origin_price = float(df["Close"].iloc[-1])
    age_seconds  = (pd.Timestamp.now(tz="UTC") - last_bar).total_seconds()

    print(f"  PRICE: BTC={origin_price:.2f}  "
          f"bar_time={last_bar.strftime('%H:%M UTC')}  "
          f"age={age_seconds:.0f}s")
    print(f"  MARKET: ticker={ticker}  strike={strike:.2f}  "
          f"BTC={origin_price:.2f}  "
          f"T_close={minutes_to_close:.1f}m  T_settle={minutes_to_settle:.1f}m")

    # 6. Model
    model_prob, prob_low, prob_high = predict_prob_above(
        df, origin_price, strike, minutes_to_settle
    )

    if math.isnan(model_prob):
        return {"decision": "PASS", "reason": "Model returned NaN.", "now": now}

    # 7. Edge
    raw_buy  = prob_low  - yes_ask
    raw_sell = yes_bid   - prob_high
    net_buy  = raw_buy  - fee_per_contract(yes_ask)
    net_sell = raw_sell - fee_per_contract(yes_bid)

    print(f"  EDGE: raw_buy={raw_buy:+.4f}  net_buy={net_buy:+.4f}  "
          f"raw_sell={raw_sell:+.4f}  net_sell={net_sell:+.4f}")

    buy_qualifies  = net_buy  >= MIN_NET_EDGE_BUY
    sell_qualifies = net_sell >= MIN_NET_EDGE_SELL
    if buy_qualifies and (not sell_qualifies or net_buy >= net_sell):
        direction, net_edge, raw_edge, trade_price, dir_key = (
            "BUY YES", net_buy, raw_buy, min(yes_ask + 0.01, 0.99), "buy"
        )
    elif sell_qualifies:
        direction, net_edge, raw_edge, trade_price, dir_key = (
            "SELL YES", net_sell, raw_sell, max(yes_bid - 0.01, 0.01), "sell"
        )
    else:
        return {
            "decision":     "PASS",
            "reason":       (f"No edge: buy {net_buy:+.2%} "
                             f"(need {MIN_NET_EDGE_BUY:.0%}), "
                             f"sell {net_sell:+.2%} "
                             f"(need {MIN_NET_EDGE_SELL:.0%})."),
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

    # 8. Kelly sizing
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