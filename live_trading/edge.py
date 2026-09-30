"""
edge.py

Signal generator for the live trading system (15-minute horizon).
Uses a Black-Scholes-adjacent binary option model.

Imported by live_trading.py, calibration.py and refit_calibration.py.

Exposes:
    get_signal(portfolio_value, available_balance) -> dict

Model:
    sigma_raw  = 60/40 blend of close-to-close and Garman-Klass vol, each
                 blended over 4 / 16 / 48 fifteen-minute bars (50/30/20)
    bucket     = vol regime of sigma_raw (edges from calibration params)
    sigma_eff  = sigma_raw × VOL_SCALE[bucket] × sqrt(remaining / 16)
    d2         = ln(S/K) / sigma_eff
    raw_prob   = Student-t(5) CDF(d2)
    P(YES)     = sigmoid(slope[bucket] × logit(raw_prob) + intercept[bucket])

    Why native 15-min units:
        Annualizing produces σ√T ≈ 0.001, making d2 explode to ±20 for any
        realistic price gap. Working in 15-min units keeps d2 in ±1 to ±4,
        where the CDF resolves to real probabilities.

Calibration:
    Bucket edges, per-bucket vol scales and per-bucket Platt constants live in
    calibration_params.json (written by calibration.py / refit_calibration.py).
    The file is re-checked on every get_signal() call and hot-reloaded when it
    changes, so a running live_trading.py picks up a promoted refit without a
    restart. If the file is missing or invalid, built-in defaults reproduce the
    original backtest-fitted model exactly (VOL_SCALE = 0.8684 in every bucket).

Edge logic:
    BUY YES  if prob_low  - yes_ask - fee ≥ MIN_NET_EDGE_BUY  (5%)
    SELL YES if yes_bid   - prob_high - fee ≥ MIN_NET_EDGE_SELL (8%)

Sizing:
    Fee-aware Kelly on the conservative band edge (prob_low for buys,
    prob_high for sells), × KELLY_FRACTION, capped per direction.
"""

from __future__ import annotations

import base64
import json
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
# Read with getenv (not os.environ[...]) so calibration scripts can import this
# module without Kalshi keys. _sign() raises if keys are missing when auth is needed.

KALSHI_KEY_ID   = os.getenv("KALSHI_API_KEY_ID", "")
_KEY_PATH_RAW   = os.getenv("KALSHI_PRIVATE_KEY_PATH", "")
KALSHI_KEY_PATH = Path(_KEY_PATH_RAW) if _KEY_PATH_RAW else None
KALSHI_BASE_URL = os.getenv(
    "KALSHI_BASE_URL",
    "https://external-api.kalshi.com/trade-api/v2",
).rstrip("/")

# ── Paths ─────────────────────────────────────────────────────────────────────

PROJECT_ROOT     = Path(__file__).resolve().parent
CALIBRATION_FILE = PROJECT_ROOT / "calibration_params.json"

# ── Trading constants ─────────────────────────────────────────────────────────

KALSHI_SERIES              = "KXBTC15M"
CONTRACT_VALUE             = 1.00
HTTP_TIMEOUT               = 20
KELLY_FRACTION             = 0.5
MAX_POSITION_FRACTION_BUY  = 0.10
MAX_POSITION_FRACTION_SELL = 0.05
MIN_NET_EDGE_BUY           = 0.05
MIN_NET_EDGE_SELL          = 0.08
SELL_MIN_BID               = 0.08   # don't sell YES below this bid
SELL_MAX_SPREAD            = 0.10   # don't sell YES into a wider spread
SIGNAL_MAX_AGE_SECONDS     = 20     # executor must discard older signals

# ── Model parameters ──────────────────────────────────────────────────────────

T_DOF = 5

VOL_SHORT_BARS    = 4
VOL_MEDIUM_BARS   = 16
VOL_LONG_BARS     = 48
VOL_SHORT_WEIGHT  = 0.50
VOL_MEDIUM_WEIGHT = 0.30
VOL_LONG_WEIGHT   = 0.20

GK_WEIGHT = 0.40

# Probability band.
# delta_sigma = VOL_UNCERTAINTY_MULT × sigma_unc × time_scale, capped at
# MAX_BAND_SIGMA_FRAC × sigma_eff so sigma_lo can never collapse toward zero
# (which would snap the band to [0, 1] and silently block all trading).
# The minimum band is ATM_MIN_BAND_WIDTH at the money and decays with |d2|.
VOL_UNCERTAINTY_MULT = 1.0
MAX_BAND_SIGMA_FRAC  = 0.5
ATM_MIN_BAND_WIDTH   = 0.05

SETTLEMENT_BUFFER_MINUTES = 1.0
HORIZON_MINUTES           = 15.0
TOTAL_MINUTES             = HORIZON_MINUTES + SETTLEMENT_BUFFER_MINUTES  # 16.0

MIN_MINUTES_TO_CLOSE      = 2.5
MAX_MINUTES_TO_CLOSE      = HORIZON_MINUTES + 3.0
MAX_BOUNDARY_DIFF_SECONDS = 120

LOOKBACK_DAYS = 2   # yfinance "Nd" = N calendar days, not a rolling 24h window; 2 always covers ≥24h
MAX_GAP_BARS  = 3

MAX_FALLBACK_BAR_AGE_SECONDS = 90

# ── Calibration parameters (hot-reloadable) ───────────────────────────────────

VOL_BUCKET_LABELS = ["very_low", "low", "medium", "high", "very_high"]

LEGACY_VOL_SCALE      = 0.8684
# Original edges were defined on sigma_scaled = sigma_raw × 0.8684.
# Buckets are now assigned on sigma_raw, so convert once to keep identical behavior.
_LEGACY_SCALED_EDGES  = [0.001267, 0.001608, 0.002021, 0.002736]

DEFAULT_CALIBRATION: dict = {
    "version": "legacy-default",
    "bucket_edges_raw": [e / LEGACY_VOL_SCALE for e in _LEGACY_SCALED_EDGES],
    "vol_scale_by_bucket": {b: LEGACY_VOL_SCALE for b in VOL_BUCKET_LABELS},
    "platt_by_vol": {
        "very_low":  [1.0926,  0.0484],
        "low":       [1.1277,  0.0002],
        "medium":    [1.2681, -0.0843],
        "high":      [1.2709,  0.0387],
        "very_high": [1.5324,  0.0207],
    },
    "platt_global": [1.2386, 0.0036],
}


def validate_calibration(params: dict) -> dict:
    """Return a normalized copy of params, or raise ValueError if unusable."""
    edges = [float(x) for x in params["bucket_edges_raw"]]
    if len(edges) != len(VOL_BUCKET_LABELS) - 1:
        raise ValueError(f"need {len(VOL_BUCKET_LABELS) - 1} bucket edges, got {len(edges)}")
    if edges[0] <= 0 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"bucket edges must be positive and strictly increasing: {edges}")

    scales = {b: float(params["vol_scale_by_bucket"][b]) for b in VOL_BUCKET_LABELS}
    if any(not (0.1 <= s <= 5.0) for s in scales.values()):
        raise ValueError(f"vol scale out of range [0.1, 5]: {scales}")

    platt = {
        b: [float(params["platt_by_vol"][b][0]), float(params["platt_by_vol"][b][1])]
        for b in VOL_BUCKET_LABELS
    }
    if any(not (0.1 <= a <= 5.0) or abs(c) > 2.0 for a, c in platt.values()):
        raise ValueError(f"Platt constants out of range: {platt}")

    glob = params.get("platt_global", DEFAULT_CALIBRATION["platt_global"])
    out  = dict(params)
    out.update(
        bucket_edges_raw=edges,
        vol_scale_by_bucket=scales,
        platt_by_vol=platt,
        platt_global=[float(glob[0]), float(glob[1])],
    )
    out.setdefault("version", "unversioned")
    return out


_calibration: dict = validate_calibration(DEFAULT_CALIBRATION)
_calibration_mtime: float | None = None


def load_calibration(force: bool = False) -> dict:
    """
    Load calibration_params.json if it exists and has changed since last load.
    On any error the previously active parameters are kept.
    """
    global _calibration, _calibration_mtime
    try:
        mtime = CALIBRATION_FILE.stat().st_mtime
    except FileNotFoundError:
        return _calibration
    if not force and mtime == _calibration_mtime:
        return _calibration

    _calibration_mtime = mtime   # record even on failure so we don't retry every call
    try:
        params = validate_calibration(json.loads(CALIBRATION_FILE.read_text()))
    except Exception as e:
        print(f"  CALIBRATION: could not load {CALIBRATION_FILE.name} ({e}) — "
              f"keeping '{_calibration['version']}'")
        return _calibration

    _calibration = params
    print(f"  CALIBRATION: loaded '{params['version']}' from {CALIBRATION_FILE.name}")
    return _calibration


def get_calibration() -> dict:
    return _calibration


load_calibration()


def assign_vol_bucket(sigma_raw: float, params: dict | None = None) -> str:
    edges = (params or _calibration)["bucket_edges_raw"]
    for i, edge in enumerate(edges):
        if sigma_raw < edge:
            return VOL_BUCKET_LABELS[i]
    return VOL_BUCKET_LABELS[-1]


def get_vol_scale(bucket: str, params: dict | None = None) -> float:
    return float((params or _calibration)["vol_scale_by_bucket"].get(bucket, LEGACY_VOL_SCALE))


def calibrate_prob(raw_prob: float, bucket: str, params: dict | None = None) -> float:
    p = params or _calibration
    slope, intercept = p["platt_by_vol"].get(bucket, p["platt_global"])
    lo  = float(logit(np.clip(raw_prob, 1e-6, 1.0 - 1e-6)))
    cal = float(expit(slope * lo + intercept))
    return float(np.clip(cal, 1e-6, 1.0 - 1e-6))


# ── Fees ──────────────────────────────────────────────────────────────────────

def kalshi_taker_fee(n_contracts: int, price: float) -> float:
    price = max(0.0001, min(0.9999, price))
    raw   = n_contracts * 0.07 * CONTRACT_VALUE * price * (1 - price)
    return math.ceil(raw * 100) / 100


def fee_per_contract(price: float) -> float:
    return kalshi_taker_fee(1, price)


# ── Kelly ─────────────────────────────────────────────────────────────────────

def kelly_contracts(
    prob_yes: float,
    price: float,
    portfolio_value: float,
    available_balance: float,
    direction: str,
) -> tuple[int, float]:
    """
    Fee-aware Kelly sizing for a $1 binary contract.

    prob_yes : P(YES). Pass the conservative band edge — prob_low for buys,
               prob_high for sells — so sizing matches the edge gate.
    price    : fill price (YES ask for buys, YES bid for sells).

    Payoffs per contract (fee paid regardless of outcome):
        buy : win = 1 - price - fee      loss = price + fee
        sell: win = price - fee          loss = (1 - price) + fee
    Optimal fraction of bankroll put at risk:
        f* = (p_win × win - p_lose × loss) / win
    Contracts = (f_used × bankroll) / loss, then capped by what cash can cover.

    Returns (n_contracts, dollar_allocation) where dollar_allocation is
    n × price (buy) or n × (1 - price) (sell margin), fees excluded.
    """
    price = max(0.0001, min(0.9999, price))
    fee   = fee_per_contract(price)

    if direction == "buy":
        p_win, win, loss, cost = prob_yes, CONTRACT_VALUE - price - fee, price + fee, price
        max_fraction = MAX_POSITION_FRACTION_BUY
    elif direction == "sell":
        p_win, win, loss, cost = 1.0 - prob_yes, price - fee, CONTRACT_VALUE - price + fee, 1.0 - price
        max_fraction = MAX_POSITION_FRACTION_SELL
    else:
        raise ValueError(f"direction must be 'buy' or 'sell', got {direction!r}")

    if win <= 0 or loss <= 0:
        return 0, 0.0

    f_star = (p_win * win - (1.0 - p_win) * loss) / win
    f_used = min(max(f_star, 0.0) * KELLY_FRACTION, max_fraction)

    cash         = max(available_balance, 0.0)
    risk_dollars = min(f_used * portfolio_value, cash)
    n_contracts  = int(risk_dollars / loss)

    # Never exceed what cash covers including fees (per-contract fee rounds up,
    # so n × (cost + fee) is an upper bound on the true total cost).
    n_contracts = min(n_contracts, int(cash / (max(cost, 0.01) + fee)))
    n_contracts = max(n_contracts, 0)
    return n_contracts, n_contracts * cost


# ── Price data ────────────────────────────────────────────────────────────────

_price_cache: dict = {"df": None, "fetched_at": None}
CACHE_MAX_AGE_SECONDS = 50


def fetch_yfinance_1m(lookback_days: int = LOOKBACK_DAYS) -> pd.DataFrame:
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
    now_utc = pd.Timestamp.now(tz="UTC")

    if (
        _price_cache["df"] is not None
        and _price_cache["fetched_at"] is not None
        and (now_utc - _price_cache["fetched_at"]).total_seconds() < CACHE_MAX_AGE_SECONDS
    ):
        print(f"  YFINANCE: using cached data  "
              f"(age={(now_utc - _price_cache['fetched_at']).total_seconds():.0f}s)")
        return _price_cache["df"]

    df = fetch_yfinance_1m()

    age_minutes = (now_utc - df.index[-1]).total_seconds() / 60
    if age_minutes > 5:
        raise RuntimeError(
            f"yfinance returned stale data: most recent bar is "
            f"{age_minutes:.1f} min old (bar timestamp: {df.index[-1]})."
        )

    _price_cache["df"]         = df
    _price_cache["fetched_at"] = now_utc
    return df


COINBASE_TICKER_URL  = "https://api.exchange.coinbase.com/products/BTC-USD/ticker"
MAX_SPOT_AGE_SECONDS = 10


def fetch_spot_price() -> float | None:
    """Live BTC-USD mid price from Coinbase. Returns None if unavailable or stale."""
    try:
        resp = requests.get(COINBASE_TICKER_URL, timeout=5)
        resp.raise_for_status()
        d = resp.json()

        bid   = float(d.get("bid") or 0)
        ask   = float(d.get("ask") or 0)
        price = (bid + ask) / 2 if bid > 0 and ask > 0 else float(d.get("price") or 0)
        if price <= 0:
            print(f"  SPOT: invalid Coinbase response: {d}")
            return None

        try:
            t = parse_time(d.get("time"))
            if t is not None:
                age = (datetime.now(timezone.utc) - t).total_seconds()
                if age > MAX_SPOT_AGE_SECONDS:
                    print(f"  SPOT: Coinbase price is {age:.0f}s old — treating as stale")
                    return None
        except Exception:
            pass

        print(f"  SPOT: Coinbase BTC={price:.2f}  (bid={bid:.2f} ask={ask:.2f})")
        return price
    except Exception as e:
        print(f"  SPOT: Coinbase fetch failed: {e}")
        return None


def get_origin_price(df: pd.DataFrame) -> tuple[float, bool]:
    """
    Returns (price, is_live). Falls back to the last yfinance close only if
    that bar is younger than MAX_FALLBACK_BAR_AGE_SECONDS; otherwise raises.
    """
    spot = fetch_spot_price()
    if spot is not None:
        return spot, True

    age       = (pd.Timestamp.now(tz="UTC") - df.index[-1]).total_seconds()
    bar_price = float(df["Close"].iloc[-1])

    if age > MAX_FALLBACK_BAR_AGE_SECONDS:
        raise RuntimeError(
            f"Coinbase unavailable and last yfinance bar is {age:.0f}s old "
            f"(limit={MAX_FALLBACK_BAR_AGE_SECONDS}s) — refusing to trade on stale price."
        )

    print(f"  SPOT: WARNING — Coinbase down, using stale bar close "
          f"{bar_price:.2f}  (bar age={age:.0f}s)")
    return bar_price, False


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
        text  = market.get(field, "") or ""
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


def validate_resampled_bars(df15: pd.DataFrame) -> None:
    """Raise if the resampled 15-min series is stale, gappy, or too short."""
    now_utc = pd.Timestamp.now(tz="UTC")

    last_bar_age_min = (now_utc - df15.index[-1]).total_seconds() / 60
    if last_bar_age_min > 20:
        raise RuntimeError(
            f"Most recent 15-min bar is {last_bar_age_min:.1f} min old — data too stale."
        )

    diffs      = df15.index.to_series().diff().dropna()
    large_gaps = diffs[diffs > pd.Timedelta(minutes=15 * (MAX_GAP_BARS + 1))]
    if not large_gaps.empty:
        raise RuntimeError(
            f"Gap(s) detected in 15-min bars: {large_gaps.values} — vol estimate unreliable."
        )

    if len(df15) < VOL_LONG_BARS + 1:
        raise RuntimeError(
            f"Only {len(df15)} clean 15-min bars available; need at least {VOL_LONG_BARS + 1}."
        )


def compute_vol_components(open_, high, low, close) -> dict:
    """
    Pure vol calculation on 15-min OHLC arrays (oldest → newest, last element
    may be the partial current bar, exactly as in live). Shared by the live
    signal and calibration.py so both compute sigma_raw identically.
    """
    o = np.asarray(open_, dtype=float)
    h = np.asarray(high,  dtype=float)
    l = np.asarray(low,   dtype=float)
    c = np.asarray(close, dtype=float)
    if len(c) < VOL_LONG_BARS + 1:
        raise ValueError(f"need ≥ {VOL_LONG_BARS + 1} bars, got {len(c)}")

    log_ret = np.diff(np.log(c))

    def _cc(n: int) -> float:
        return float(np.std(log_ret[-n:], ddof=1))

    def _gk(n: int) -> float:
        hh = np.log(h[-n:] / o[-n:])
        ll = np.log(l[-n:] / o[-n:])
        cc = np.log(c[-n:] / o[-n:])
        gk_sq = 0.5 * (hh - ll) ** 2 - (2 * math.log(2) - 1) * cc ** 2
        return float(np.sqrt(np.clip(gk_sq, 0.0, None)).mean())

    cc_s, cc_m, cc_l = _cc(VOL_SHORT_BARS), _cc(VOL_MEDIUM_BARS), _cc(VOL_LONG_BARS)
    gk_s, gk_m, gk_l = _gk(VOL_SHORT_BARS), _gk(VOL_MEDIUM_BARS), _gk(VOL_LONG_BARS)

    cc_vol = VOL_SHORT_WEIGHT * cc_s + VOL_MEDIUM_WEIGHT * cc_m + VOL_LONG_WEIGHT * cc_l
    gk_vol = VOL_SHORT_WEIGHT * gk_s + VOL_MEDIUM_WEIGHT * gk_m + VOL_LONG_WEIGHT * gk_l

    sigma_raw  = max((1.0 - GK_WEIGHT) * cc_vol + GK_WEIGHT * gk_vol, 1e-8)
    components = np.array([cc_s, cc_m, cc_l, gk_s, gk_m, gk_l])
    sigma_unc  = float((components.max() - components.min()) / 2.0)

    return {
        "sigma_raw": sigma_raw, "sigma_unc": sigma_unc,
        "cc_short": cc_s, "cc_medium": cc_m, "cc_long": cc_l,
        "gk_short": gk_s, "gk_medium": gk_m, "gk_long": gk_l,
    }


def estimate_vol_15m(df: pd.DataFrame) -> dict:
    df15 = resample_to_15m(df)
    validate_resampled_bars(df15)

    vol = compute_vol_components(
        df15["Open"].values, df15["High"].values, df15["Low"].values, df15["Close"].values
    )
    bucket       = assign_vol_bucket(vol["sigma_raw"])
    scale        = get_vol_scale(bucket)
    sigma_scaled = vol["sigma_raw"] * scale

    print(f"  VOL 15m: cc={vol['cc_short']:.5f}/{vol['cc_medium']:.5f}/{vol['cc_long']:.5f}  "
          f"gk={vol['gk_short']:.5f}/{vol['gk_medium']:.5f}/{vol['gk_long']:.5f}")
    print(f"  VOL 15m: raw={vol['sigma_raw']:.5f}  bucket={bucket}  scale={scale:.4f}  "
          f"scaled={sigma_scaled:.5f}  unc=±{vol['sigma_unc']:.5f}")

    return {**vol, "bucket": bucket, "vol_scale": scale, "sigma_scaled": sigma_scaled}


# ── Binary option pricing ─────────────────────────────────────────────────────

def bs_binary_prob_15m(
    S: float,
    K: float,
    sigma_eff: float,
    bucket: str,
    params: dict | None = None,
) -> tuple[float, float]:
    if sigma_eff <= 0 or S <= 0 or K <= 0:
        return float("nan"), float("nan")

    d2       = math.log(S / K) / sigma_eff
    raw_prob = float(np.clip(student_t.cdf(d2, df=T_DOF), 1e-6, 1.0 - 1e-6))
    return calibrate_prob(raw_prob, bucket, params), d2


def compute_prob_band(
    S: float,
    K: float,
    sigma_scaled: float,
    sigma_unc: float,
    T_minutes: float,
    bucket: str,
    params: dict | None = None,
) -> dict:
    remaining  = max(T_minutes, 1.0)
    time_scale = math.sqrt(remaining / TOTAL_MINUTES)
    sigma_eff  = sigma_scaled * time_scale

    prob, d2 = bs_binary_prob_15m(S, K, sigma_eff, bucket, params)
    if math.isnan(prob):
        nan = float("nan")
        return {"prob": nan, "prob_low": nan, "prob_high": nan, "d2": nan,
                "sigma_eff": sigma_eff, "delta_sigma": nan, "time_scale": time_scale}

    delta_sigma = min(VOL_UNCERTAINTY_MULT * sigma_unc * time_scale,
                      MAX_BAND_SIGMA_FRAC * sigma_eff)

    p_lo, _ = bs_binary_prob_15m(S, K, sigma_eff - delta_sigma, bucket, params)
    p_hi, _ = bs_binary_prob_15m(S, K, sigma_eff + delta_sigma, bucket, params)
    raw_low, raw_high = min(p_lo, p_hi), max(p_lo, p_hi)

    # Minimum band: full width at the money, shrinking as |d2| grows. Deep ITM/OTM
    # the model already sits near 0/1, so a flat 5pp floor there only suppresses
    # legitimate signals.
    half_min  = ATM_MIN_BAND_WIDTH * math.exp(-0.5 * d2 ** 2) / 2.0
    prob_low  = float(np.clip(min(raw_low,  prob - half_min), 0.0, 1.0))
    prob_high = float(np.clip(max(raw_high, prob + half_min), 0.0, 1.0))

    return {
        "prob": prob, "prob_low": prob_low, "prob_high": prob_high, "d2": d2,
        "sigma_eff": sigma_eff, "delta_sigma": delta_sigma, "time_scale": time_scale,
        "raw_low": raw_low, "raw_high": raw_high,
    }


def predict_prob_above(
    df: pd.DataFrame,
    origin_price: float,
    strike: float,
    T_minutes: float,
) -> tuple[float, float, float, dict]:
    vol  = estimate_vol_15m(df)
    band = compute_prob_band(origin_price, strike, vol["sigma_scaled"],
                             vol["sigma_unc"], T_minutes, vol["bucket"])

    if not math.isnan(band["prob"]):
        print(f"  MODEL: time_scale={band['time_scale']:.3f}  sigma_eff={band['sigma_eff']:.5f}  "
              f"d2={band['d2']:.4f}  delta={band['delta_sigma']:.5f}")
        print(f"  MODEL: prob={band['prob']:.4f}  "
              f"raw_band=[{band['raw_low']:.4f}, {band['raw_high']:.4f}]  "
              f"final_band=[{band['prob_low']:.4f}, {band['prob_high']:.4f}]")

    return band["prob"], band["prob_low"], band["prob_high"], {**vol, **band}


# ── Kalshi API ────────────────────────────────────────────────────────────────

def _sign(method: str, path: str) -> dict:
    if not KALSHI_KEY_ID or KALSHI_KEY_PATH is None:
        raise RuntimeError("KALSHI_API_KEY_ID / KALSHI_PRIVATE_KEY_PATH not set — "
                           "authenticated Kalshi calls are unavailable.")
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

    if best is None or best_diff > MAX_BOUNDARY_DIFF_SECONDS:
        print(f"  MARKET: no match within {MAX_BOUNDARY_DIFF_SECONDS}s of boundary "
              f"(best_diff={best_diff:.0f}s)")
        return None
    return best


# ── Quote helpers ─────────────────────────────────────────────────────────────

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


def fetch_quote(ticker: str) -> tuple[float | None, float | None]:
    """Fresh YES bid/ask for one market."""
    data = kalshi_get(f"/markets/{ticker}")
    m    = data.get("market", data)
    return (
        _parse_price(m.get("yes_bid_dollars"), m.get("yes_bid")),
        _parse_price(m.get("yes_ask_dollars"), m.get("yes_ask")),
    )


def quote_problem(yes_bid: float | None, yes_ask: float | None) -> str | None:
    """Returns a PASS reason if the quote is unusable, else None."""
    if yes_bid is None or yes_ask is None:
        return "Missing or invalid YES bid/ask."
    if yes_bid >= yes_ask:
        return f"Crossed market: bid={yes_bid:.4f} >= ask={yes_ask:.4f}."
    if yes_bid < 0.05 or yes_ask > 0.95:
        return f"Extreme bid/ask: bid={yes_bid:.4f} ask={yes_ask:.4f} — likely stale or illiquid."
    return None


def compute_edges(
    prob_low: float,
    prob_high: float,
    yes_bid: float,
    yes_ask: float,
) -> tuple[float, float, float, float]:
    """Returns (raw_buy, net_buy, raw_sell, net_sell)."""
    raw_buy  = prob_low - yes_ask
    raw_sell = yes_bid  - prob_high
    return (
        raw_buy,  raw_buy  - fee_per_contract(yes_ask),
        raw_sell, raw_sell - fee_per_contract(yes_bid),
    )


# ── Main signal function ──────────────────────────────────────────────────────

def get_signal(
    portfolio_value: float,
    available_balance: float,
) -> dict:
    calib = load_calibration()   # cheap mtime check; hot-reloads a promoted refit
    now   = datetime.now(timezone.utc)

    # Every return (PASS or trade) includes whatever context has been gathered
    # so far, so the executor and CSV always get consistent fields.
    ctx: dict = {"now": now, "calibration_version": calib["version"]}

    def _pass(reason: str) -> dict:
        return {**ctx, "decision": "PASS", "reason": reason}

    # 1. Market identity
    market = get_next_market(now)
    if market is None:
        return _pass("No suitable market found.")
    ctx["ticker"] = market["ticker"]

    strike = extract_strike(market)
    if strike <= 0:
        return _pass("Could not determine strike.")
    ctx["strike"] = strike

    close_time = parse_time(
        market.get("close_time")
        or market.get("expected_expiration_time")
        or market.get("expiration_time")
    )
    if close_time is None:
        return _pass("Invalid market timing.")
    ctx["close_time"] = close_time

    # 2. Cheap pre-filter on the listing quote
    pre_bid = _parse_price(market.get("yes_bid_dollars"), market.get("yes_bid"))
    pre_ask = _parse_price(market.get("yes_ask_dollars"), market.get("yes_ask"))
    problem = quote_problem(pre_bid, pre_ask)
    if problem:
        return _pass(problem)

    # 3. Price data (slow)
    df                          = get_price_data()
    last_bar                    = df.index[-1]
    origin_price, is_live_price = get_origin_price(df)
    age_seconds                 = (pd.Timestamp.now(tz="UTC") - last_bar).total_seconds()

    # Single authoritative timestamp, taken after all slow I/O
    now = datetime.now(timezone.utc)
    ctx["now"] = now
    settlement_time   = close_time + timedelta(minutes=SETTLEMENT_BUFFER_MINUTES)
    minutes_to_close  = (close_time - now).total_seconds() / 60
    minutes_to_settle = (settlement_time - now).total_seconds() / 60
    ctx.update(origin_price=origin_price, is_live_price=is_live_price,
               minutes_to_close=minutes_to_close)

    print(f"  PRICE: BTC={origin_price:.2f}  live={is_live_price}  "
          f"bar_time={last_bar.strftime('%H:%M UTC')}  age={age_seconds:.0f}s")
    print(f"  MARKET: ticker={ctx['ticker']}  strike={strike:.2f}  "
          f"T_close={minutes_to_close:.1f}m  T_settle={minutes_to_settle:.1f}m")

    if minutes_to_close < MIN_MINUTES_TO_CLOSE:
        return _pass(f"Contract expires in {minutes_to_close:.1f}m "
                     f"(min={MIN_MINUTES_TO_CLOSE}m) — too close to expiry.")
    if minutes_to_close > MAX_MINUTES_TO_CLOSE:
        return _pass(f"Contract expires in {minutes_to_close:.1f}m "
                     f"(max={MAX_MINUTES_TO_CLOSE}m) — likely wrong contract.")

    # 4. Model
    model_prob, prob_low, prob_high, info = predict_prob_above(
        df, origin_price, strike, minutes_to_settle
    )
    if math.isnan(model_prob):
        return _pass("Model returned NaN.")
    ctx.update(model_prob=model_prob, prob_low=prob_low, prob_high=prob_high,
               sigma_raw=info["sigma_raw"], vol_bucket=info["bucket"],
               vol_scale=info["vol_scale"])

    # 5. Fresh quote — fetched last so it's as current as possible
    yes_bid, yes_ask = fetch_quote(ctx["ticker"])
    print(f"  QUOTE (fresh): bid={yes_bid}  ask={yes_ask}  "
          f"(listing was bid={pre_bid} ask={pre_ask})")
    ctx.update(yes_bid=yes_bid, yes_ask=yes_ask)
    problem = quote_problem(yes_bid, yes_ask)
    if problem:
        return _pass(problem)

    # 6. Edge
    raw_buy, net_buy, raw_sell, net_sell = compute_edges(prob_low, prob_high, yes_bid, yes_ask)
    print(f"  EDGE: raw_buy={raw_buy:+.4f}  net_buy={net_buy:+.4f}  "
          f"raw_sell={raw_sell:+.4f}  net_sell={net_sell:+.4f}")
    ctx.update(net_buy=net_buy, net_sell=net_sell)

    buy_qualifies  = net_buy  >= MIN_NET_EDGE_BUY
    sell_qualifies = net_sell >= MIN_NET_EDGE_SELL

    if buy_qualifies and (not sell_qualifies or net_buy >= net_sell):
        direction, net_edge, raw_edge, dir_key = "BUY YES", net_buy, raw_buy, "buy"
        trade_price = min(yes_ask + 0.01, 0.99)
        kelly_prob  = prob_low
        min_edge    = MIN_NET_EDGE_BUY
    elif sell_qualifies:
        spread = yes_ask - yes_bid
        if yes_bid < SELL_MIN_BID:
            return _pass(f"SELL YES skipped: bid {yes_bid:.4f} below floor {SELL_MIN_BID}.")
        if spread > SELL_MAX_SPREAD:
            return _pass(f"SELL YES skipped: spread {spread:.4f} too wide.")
        direction, net_edge, raw_edge, dir_key = "SELL YES", net_sell, raw_sell, "sell"
        trade_price = max(yes_bid, 0.01)
        kelly_prob  = prob_high
        min_edge    = MIN_NET_EDGE_SELL
    else:
        return _pass(f"No edge: buy {net_buy:+.2%} (need {MIN_NET_EDGE_BUY:.0%}), "
                     f"sell {net_sell:+.2%} (need {MIN_NET_EDGE_SELL:.0%}).")

    # 7. Kelly sizing (conservative band edge as the probability)
    n_contracts, dollar_allocation = kelly_contracts(
        kelly_prob, trade_price, portfolio_value, available_balance, dir_key
    )
    if n_contracts == 0:
        return _pass("Kelly allocation rounds to 0 contracts.")

    total_fee = kalshi_taker_fee(n_contracts, trade_price)

    # 8. Execution guidance: how edge degrades at worse fills
    edge_at_prices = {}
    for offset in (0.00, 0.01, 0.02, 0.03):
        if dir_key == "buy":
            test_ask = min(yes_ask + offset, 0.99)
            edge_at_prices[f"ask+{int(round(offset * 100))}c"] = round(
                compute_edges(prob_low, prob_high, yes_bid, test_ask)[1], 4)
        else:
            test_bid = max(yes_bid - offset, 0.01)
            edge_at_prices[f"bid-{int(round(offset * 100))}c"] = round(
                compute_edges(prob_low, prob_high, test_bid, yes_ask)[3], 4)

    return {
        **ctx,
        "decision":                direction,
        "direction_key":           dir_key,
        "trade_price":             trade_price,
        "raw_edge":                raw_edge,
        "net_edge":                net_edge,
        "n_contracts":             n_contracts,
        "dollar_allocation":       dollar_allocation,
        "total_fee":               total_fee,
        "net_cost":                dollar_allocation + total_fee,
        "signal_max_age_seconds":  SIGNAL_MAX_AGE_SECONDS,
        "min_acceptable_net_edge": min_edge,
        "edge_at_prices":          edge_at_prices,
        "reason":                  "Signal qualifies.",
    }