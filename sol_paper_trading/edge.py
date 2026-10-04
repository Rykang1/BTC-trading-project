"""
edge.py  —  SOL edition (KXSOL15M)

Signal generator for the live trading system (15-minute SOL up/down markets).

Imported by live_trading.py, calibration.py and refit_calibration.py.

Exposes:
    get_signal(portfolio_value, available_balance) -> dict
    fetch_book_quote(ticker) -> dict          (live order book, snapshot fallback)
    limit_price_for(...) -> dict              (tick-aware limit pricing)

Contract
────────
    KXSOL15M resolves YES if the simple average of the sixty 1-second
    CF Benchmarks SOLUSD_RTI prints before the window close is at least the
    same average before the window open (= floor_strike), rounded to 4 dp.
    Same mechanics as KXETH15M, so the settlement-aware horizon carries over.

Model: v3 only, hot-reloaded from calibration_params.json
─────────────────────────────────────────────────────────
  Stage 1 — volatility, fitted on continuous realized variance:
      r_t        1-minute Coinbase SOL-USD log return
      s(h, we)   intraday vol factor per UTC hour × {weekday, weekend}
      RV_L       mean of (r_t / s_t)^2 over the last L = 15 / 60 / 240 / 1440 min
      log v̂      b0 + Σ_L b_L · log RV_L                       (HAR)
      sigma_min  s(hour of window) × sqrt(v̂ · smear)        per-minute vol
  Settlement-aware horizon:
      The settlement is a 60-second average, so the variance left at
      time-to-close t is σ²·(t − 2/3 min).  tau_eff = t + tau_offset_min,
      with tau_offset_min profiled from data (theory −0.667).
  Stage 2 — probability, fitted on Kalshi outcomes:
      z     = (ln(S/K) − basis) / (sigma_min · sqrt(tau_eff))
      mom   = ln(S/window_open) / (sigma_min · sqrt(t_elapsed))
      P     = sigmoid(a[b]·z + c[b]·mom + d[b]),  b = vol bucket of
              sigma_min·sqrt(15); bucket params are ridge-shrunk to global.
      basis = median ln(Coinbase / RTI), estimated from settled markets.

SOL-specific choices (vs the ETH bot)
─────────────────────────────────────
  • No legacy v1/v2/v2.1 path and NO built-in default parameters.  The ETH
    defaults were fitted on another asset; until calibration_params.json
    holds a v3 fit for SOL-USD / KXSOL15M, get_signal() returns PASS.  The
    file must declare product + series, so an ETH file copied into this
    directory is rejected instead of silently traded.
  • 15-minute RV term in the HAR.  SOL vol bursts (liquidation cascades,
    ecosystem news) start abruptly; with 60 minutes as the shortest window
    the forecast lags a burst by most of an hour.  The probability band
    still uses only the ≥60-minute components — 15 one-minute returns are
    too noisy to measure "disagreement between vol estimates".
  • Variance clamp widened to [1/16, 16] × RV_1440 [ETH 9], and the bot
    PASSES when the upper clamp binds: the forecast is then outside the
    range the model was fitted on.
  • Strike sanity check |ln(spot/strike)| ≤ 5%.  The strike is the window
    open, so a larger gap means bad data — and a bad strike pins z at ±6,
    which looks like a huge edge.  The title fallback only parses
    "$"-prefixed numbers (SOL strikes are ~3 digits; "15 mins" would parse).
  • Spot-vs-last-bar divergence guard 1.5% [ETH 1%]: SOL moves ~1.4× ETH.
  • Bars come only from Coinbase SOL-USD candles (the training source).
    The yfinance fallback is gone — v3 refused to trade on it anyway.
  • Tighter risk (see "Trading constants").

Quotes / execution / edge / sizing logic: unchanged from the ETH bot
    BUY YES  if prob_low  − ask_tick − fee ≥ MIN_NET_EDGE_BUY
    SELL YES if bid_tick  − prob_high − fee ≥ MIN_NET_EDGE_SELL
    Fee-aware Kelly on the conservative band edge, evaluated at the LIMIT
    price, × KELLY_FRACTION, capped per direction.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from dotenv import load_dotenv
from scipy.special import expit

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# ── Credentials ───────────────────────────────────────────────────────────────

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

# ── Market + price source (single source of truth for live AND calibration) ──

KALSHI_SERIES        = "KXSOL15M"
COINBASE_PRODUCT     = "SOL-USD"
SETTLEMENT_INDEX     = "CF Benchmarks SOLUSD_RTI, 60-second average"
COINBASE_API_BASE    = "https://api.exchange.coinbase.com"
COINBASE_CANDLES_URL = f"{COINBASE_API_BASE}/products/{COINBASE_PRODUCT}/candles"
COINBASE_TICKER_URL  = f"{COINBASE_API_BASE}/products/{COINBASE_PRODUCT}/ticker"
COINBASE_MAX_CANDLES = 300          # Coinbase returns at most 300 candles/request

# ── Trading constants ─────────────────────────────────────────────────────────
# [ETH-bot value in brackets].  Deliberately tighter: no live SOL track record
# yet, KXSOL15M books are thinner than KXETH15M, and if this instance shares a
# Kalshi account with the ETH bot, both size off the same balance — combined
# exposure is the SUM of both instances' caps.  Loosen after a few hundred
# settled live trades confirm the calibration.

CONTRACT_VALUE             = 1.00
HTTP_TIMEOUT               = 20
KELLY_FRACTION             = 0.35    # [0.50]
MAX_POSITION_FRACTION_BUY  = 0.06    # [0.10]
MAX_POSITION_FRACTION_SELL = 0.03    # [0.05]
MIN_NET_EDGE_BUY           = 0.06    # [0.05]
MIN_NET_EDGE_SELL          = 0.09    # [0.08]
SELL_MIN_BID               = 0.08
SELL_MAX_SPREAD            = 0.10
SIGNAL_MAX_AGE_SECONDS     = 45      # [120] model prob is not refreshed per order attempt

# ── Execution pricing ─────────────────────────────────────────────────────────

PRICE_TICK           = 0.01
MAX_SLIPPAGE_DOLLARS = 0.02          # [0.03] thin book: deep sweeps fill adversely
ORDERBOOK_DEPTH      = 10

# ── Probability band ──────────────────────────────────────────────────────────

VOL_UNCERTAINTY_MULT = 1.0
MAX_BAND_SIGMA_FRAC  = 0.5
ATM_MIN_BAND_WIDTH   = 0.05

# ── Timing / data guards ──────────────────────────────────────────────────────

HORIZON_MINUTES              = 15.0
MIN_MINUTES_TO_CLOSE         = 2.5
MAX_MINUTES_TO_CLOSE         = HORIZON_MINUTES + 3.0
MAX_BOUNDARY_DIFF_SECONDS    = 120
MAX_FALLBACK_BAR_AGE_SECONDS = 90
MAX_SPOT_AGE_SECONDS         = 10
MAX_STRIKE_SPOT_LOG_DIFF     = 0.05  # strike = window open; further away ⇒ bad data
CACHE_MAX_AGE_SECONDS        = 50

# ── v3 model constants ────────────────────────────────────────────────────────
# Changing any of these changes the meaning of fitted parameters.  If you
# change them, delete calibration_edges.json and refit — validate_calibration
# rejects files whose rv_windows_min / sigma_definition don't match.

PARAMS_VERSION              = "v3"
V3_SIGMA_DEFINITION         = "v3-har4-rv1m-seasonal"
V3_RV_WINDOWS_MIN           = (15, 60, 240, 1440)   # 15 m / 1 h / 4 h / 24 h
V3_BAND_WINDOWS_MIN         = (60, 240, 1440)       # components for the band
V3_MIN_RV_COVERAGE          = 0.80                  # ≥80% valid minutes per window
V3_MAX_FFILL_MIN            = 5                     # no-trade minutes → zero return
V3_RV_FLOOR                 = 1e-10                 # per-minute variance floor
V3_VAR_CLAMP_RATIO          = 16.0                  # [9] forecast var within [1/16, 16]×RV_1440
V3_PASS_ON_VAR_CLAMP        = True                  # don't trade when the upper clamp binds
V3_FEATURE_CLIP             = 6.0
V3_MIN_TAU_MIN              = 0.25
V3_THEORY_TAU_OFFSET        = -2.0 / 3.0            # 60 s settlement average
V3_ENTRY_MINUTES            = list(range(1, 14))    # minutes into window trained on
V3_MAX_MINUTES_TO_CLOSE     = HORIZON_MINUTES - min(V3_ENTRY_MINUTES)   # 14.0
V3_LOOKBACK_MARGIN_MIN      = 10                    # must exceed V3_MAX_FFILL_MIN
V3_LIVE_MAX_BAR_LAG_SECONDS = 180
V3_MAX_SPOT_BAR_DIVERGENCE  = 0.015                 # [0.01] |ln(spot / last bar close)|

MAX_ABS_BASIS_LOG = 0.0025   # validation limit on ln(Coinbase/RTI): 25 bp

LIVE_LOOKBACK_MINUTES = max(V3_RV_WINDOWS_MIN) + 120   # 26 h of 1-min bars

VOL_BUCKET_LABELS = ["very_low", "low", "medium", "high", "very_high"]

_MIN1 = pd.Timedelta(minutes=1)


# ── Calibration parameters (hot-reloadable) ───────────────────────────────────

def _check_coefs(entry: list[float], name: str) -> list[float]:
    if len(entry) != 3 or not all(math.isfinite(v) for v in entry):
        raise ValueError(f"{name} must be 3 finite floats [z, mom, intercept], got {entry}")
    z_coef, mom_coef, intercept = entry
    if not (0.0 < z_coef <= 10.0):
        raise ValueError(f"{name} z_coef {z_coef} out of (0, 10]")
    if abs(mom_coef) > 5.0:
        raise ValueError(f"{name} mom_coef {mom_coef} out of [-5, 5]")
    if abs(intercept) > 2.0:
        raise ValueError(f"{name} intercept {intercept} out of [-2, 2]")
    return entry


def validate_calibration(params: dict) -> dict:
    """Return a normalised copy of a SOL v3 parameter file, or raise ValueError."""
    pver = params.get("params_version")
    if pver != PARAMS_VERSION:
        raise ValueError(f"params_version {pver!r} not supported — the SOL bot only "
                         f"runs {PARAMS_VERSION!r} files written by calibration.py")
    product, series = params.get("product"), params.get("series")
    if product != COINBASE_PRODUCT or series != KALSHI_SERIES:
        raise ValueError(f"file was fitted for product={product!r} series={series!r}; "
                         f"this bot trades {COINBASE_PRODUCT} / {KALSHI_SERIES}")

    windows = [int(x) for x in params.get("rv_windows_min", [])]
    if tuple(windows) != tuple(V3_RV_WINDOWS_MIN):
        raise ValueError(f"rv_windows_min {windows} != code {list(V3_RV_WINDOWS_MIN)}; "
                         f"refit with the current calibration.py")
    sdef = params.get("sigma_definition")
    if sdef != V3_SIGMA_DEFINITION:
        raise ValueError(f"sigma_definition {sdef!r} != {V3_SIGMA_DEFINITION!r}")

    edges = [float(x) for x in params["bucket_edges_raw"]]
    if len(edges) != len(VOL_BUCKET_LABELS) - 1:
        raise ValueError(f"need {len(VOL_BUCKET_LABELS) - 1} bucket edges, got {len(edges)}")
    if (not all(math.isfinite(e) for e in edges) or edges[0] <= 0
            or any(b <= a for a, b in zip(edges, edges[1:]))):
        raise ValueError(f"bucket edges must be positive and strictly increasing: {edges}")

    platt = {b: _check_coefs([float(x) for x in params["platt_by_vol"][b]],
                             f"platt_by_vol[{b}]")
             for b in VOL_BUCKET_LABELS}
    glob = _check_coefs([float(x) for x in params["platt_global"]], "platt_global")

    seasonal = {}
    for key in ("weekday", "weekend"):
        vals = [float(x) for x in params["seasonal_vol"][key]]
        if len(vals) != 24:
            raise ValueError(f"seasonal_vol[{key}] must have 24 entries")
        if any(not (0.2 <= v <= 5.0) for v in vals):
            raise ValueError(f"seasonal_vol[{key}] entries out of [0.2, 5]: {vals}")
        seasonal[key] = vals

    har = [float(x) for x in params["har_coef"]]
    if len(har) != 1 + len(windows) or not all(math.isfinite(x) for x in har):
        raise ValueError(f"har_coef must be {1 + len(windows)} finite floats: {har}")
    slopes = har[1:]
    if any(not (-0.5 <= b <= 1.5) for b in slopes) or not (0.1 <= sum(slopes) <= 1.5):
        raise ValueError(f"HAR slopes implausible (each in [-0.5, 1.5], "
                         f"sum in [0.1, 1.5]): {slopes}")
    smear = float(params["har_smear"])
    if not (0.5 <= smear <= 3.0):
        raise ValueError(f"har_smear out of [0.5, 3]: {smear}")

    basis = float(params.get("basis_log", 0.0))
    if not math.isfinite(basis) or abs(basis) > MAX_ABS_BASIS_LOG:
        raise ValueError(f"basis_log {basis} implausible (> {MAX_ABS_BASIS_LOG * 1e4:.0f} bp)")
    tau_off = float(params.get("tau_offset_min", V3_THEORY_TAU_OFFSET))
    if not (-1.5 <= tau_off <= 1.5):
        raise ValueError(f"tau_offset_min {tau_off} out of [-1.5, 1.5]")

    out = dict(params)
    out.update(
        rv_windows_min=windows, sigma_definition=sdef, bucket_edges_raw=edges,
        platt_by_vol=platt, platt_global=glob, seasonal_vol=seasonal,
        har_coef=har, har_smear=smear, basis_log=basis, tau_offset_min=tau_off,
    )
    out.setdefault("version", "unversioned")
    return out


_calibration: dict | None = None
_calibration_mtime: float | None = None


def load_calibration(force: bool = False) -> dict | None:
    """
    Load calibration_params.json if it changed since the last load.
    Returns None until a valid SOL v3 file has been loaded (→ the bot PASSes).
    On a bad file the previously active parameters (or None) are kept.
    """
    global _calibration, _calibration_mtime
    try:
        mtime = CALIBRATION_FILE.stat().st_mtime
    except FileNotFoundError:
        return _calibration
    if not force and mtime == _calibration_mtime:
        return _calibration

    _calibration_mtime = mtime
    try:
        params = validate_calibration(json.loads(CALIBRATION_FILE.read_text()))
    except Exception as e:
        kept = f"'{_calibration['version']}'" if _calibration else "nothing (not trading)"
        print(f"  CALIBRATION: could not load {CALIBRATION_FILE.name} ({e}) — keeping {kept}")
        return _calibration

    _calibration = params
    labels = params.get("labels", "?")
    warn   = "" if labels == "kalshi" else f"  ⚠ fitted on {labels!r} labels"
    print(f"  CALIBRATION: loaded '{params['version']}' ({PARAMS_VERSION}, "
          f"{COINBASE_PRODUCT}/{KALSHI_SERIES}) from {CALIBRATION_FILE.name}{warn}")
    return _calibration


def get_calibration() -> dict | None:
    return _calibration


load_calibration()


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
    n_contracts  = min(n_contracts, int(cash / (max(cost, 0.01) + fee)))
    n_contracts  = max(n_contracts, 0)
    return n_contracts, n_contracts * cost


# ── Price data (Coinbase SOL-USD only) ────────────────────────────────────────

_price_cache: dict = {"df": None, "fetched_at": None}


def _parse_coinbase_candles(rows: list) -> pd.DataFrame:
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
    # Coinbase candle layout: [time, low, high, open, close, volume]
    df = pd.DataFrame(rows, columns=["time", "Low", "High", "Open", "Close", "Volume"])
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.drop_duplicates("time").set_index("time").sort_index()
    return df[cols].astype(float)


def fetch_coinbase_1m(start, end, pause: float = 0.12) -> pd.DataFrame:
    """
    1-minute Coinbase SOL-USD candles with start time in [start, end).
    Shared by the live path and calibration.py so both see identical bars.
    Raises if any chunk cannot be fetched (no silent holes).
    """
    start = pd.Timestamp(start)
    end   = pd.Timestamp(end)
    rows: list = []
    cur  = start
    step = pd.Timedelta(minutes=COINBASE_MAX_CANDLES - 1)
    while cur < end:
        nxt = min(cur + step, end)
        for attempt in range(5):
            try:
                r = requests.get(
                    COINBASE_CANDLES_URL,
                    params={"granularity": 60,
                            "start": cur.isoformat(),
                            "end":   nxt.isoformat()},
                    timeout=HTTP_TIMEOUT,
                )
                if r.status_code == 429:
                    time.sleep(1.0 + attempt)
                    continue
                r.raise_for_status()
                rows.extend(r.json())
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(1.0 + attempt)
        else:
            raise RuntimeError(f"Coinbase candles rate-limited 5× for {cur} → {nxt}")
        cur = nxt
        if cur < end:
            time.sleep(pause)

    df = _parse_coinbase_candles(rows)
    return df[(df.index >= start) & (df.index < end)]


def _fetch_live_coinbase(now_utc: pd.Timestamp) -> pd.DataFrame:
    """Completed 1-minute bars for the last LIVE_LOOKBACK_MINUTES, incremental."""
    end        = now_utc.floor("min")                     # exclusive
    full_start = end - pd.Timedelta(minutes=LIVE_LOOKBACK_MINUTES)
    cached     = _price_cache["df"]

    if (cached is not None and len(cached)
            and end - cached.index[-1] < pd.Timedelta(minutes=120)
            and cached.index[0] <= full_start + pd.Timedelta(minutes=30)):
        # refetch the last 10 minutes too: Coinbase can revise just-closed bars
        new  = fetch_coinbase_1m(cached.index[-1] - pd.Timedelta(minutes=10), end)
        df   = pd.concat([cached, new])
        df   = df[~df.index.duplicated(keep="last")].sort_index()
        mode = "incremental"
    else:
        df   = fetch_coinbase_1m(full_start, end)
        mode = "full"

    df = df[(df.index >= full_start) & (df.index < end)]
    df = df[df["Close"].notna() & (df["Close"] > 0)]
    if df.empty:
        raise RuntimeError(f"Coinbase returned no valid {COINBASE_PRODUCT} bars.")
    print(f"  COINBASE BARS ({mode}): {len(df)} bars  "
          f"latest={df.index[-1].strftime('%Y-%m-%d %H:%M UTC')}")
    return df


def get_price_data() -> pd.DataFrame:
    """
    Coinbase SOL-USD 1-minute bars.  There is deliberately no fallback source:
    the model is calibrated on Coinbase bars, so if Coinbase is down we don't
    trade (the exception surfaces in live_trading as a Signal error).
    """
    now_utc = pd.Timestamp.now(tz="UTC")

    if (
        _price_cache["df"] is not None
        and _price_cache["fetched_at"] is not None
        and (now_utc - _price_cache["fetched_at"]).total_seconds() < CACHE_MAX_AGE_SECONDS
    ):
        print(f"  BARS: using cached coinbase data  "
              f"(age={(now_utc - _price_cache['fetched_at']).total_seconds():.0f}s)")
        return _price_cache["df"]

    df = _fetch_live_coinbase(now_utc)

    age_minutes = (now_utc - df.index[-1]).total_seconds() / 60
    if age_minutes > 5:
        raise RuntimeError(
            f"Coinbase returned stale data: most recent bar is "
            f"{age_minutes:.1f} min old (bar timestamp: {df.index[-1]})."
        )

    _price_cache["df"]         = df
    _price_cache["fetched_at"] = now_utc
    return df


def fetch_spot_price() -> float | None:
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

        print(f"  SPOT: Coinbase SOL={price:.4f}  (bid={bid:.4f} ask={ask:.4f})")
        return price
    except Exception as e:
        print(f"  SPOT: Coinbase fetch failed: {e}")
        return None


def get_origin_price(df: pd.DataFrame) -> tuple[float, bool]:
    spot = fetch_spot_price()
    if spot is not None:
        return spot, True

    age       = (pd.Timestamp.now(tz="UTC") - df.index[-1]).total_seconds()
    bar_price = float(df["Close"].iloc[-1])

    if age > MAX_FALLBACK_BAR_AGE_SECONDS:
        raise RuntimeError(
            f"Coinbase unavailable and last bar is {age:.0f}s old "
            f"(limit={MAX_FALLBACK_BAR_AGE_SECONDS}s) — refusing to trade on stale price."
        )

    print(f"  SPOT: WARNING — Coinbase ticker down, using bar close "
          f"{bar_price:.4f}  (bar age={age:.0f}s)")
    return bar_price, False


# ── Strike extraction ─────────────────────────────────────────────────────────

_TICKER_STRIKE_RE = re.compile(r"^T(\d+(?:\.\d+)?)$")
_TEXT_STRIKE_RE   = re.compile(r"\$\s*(\d[\d,]*(?:\.\d+)?)")


def extract_strike(market: dict) -> float:
    """
    KXSOL15M strikes are ~3-digit prices with 4 decimals (e.g. 117.9692).
    Fallbacks are stricter than the ETH bot's: the ETH title parser accepted
    any number > 1000, which for SOL would have to accept "15" from
    "SOL price up in next 15 mins?".  Only "$"-prefixed numbers are parsed,
    and get_signal() additionally checks the strike against spot.
    """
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
        if key in candidates and math.isfinite(candidates[key]) and candidates[key] > 0:
            print(f"  STRIKE using field='{key}' value={candidates[key]:.4f}")
            return candidates[key]

    ticker = market.get("ticker", "")
    for part in ticker.split("-"):
        m = _TICKER_STRIKE_RE.match(part)
        if m:
            val = float(m.group(1))
            print(f"  STRIKE parsed from ticker '{ticker}' → {val:.4f}")
            return val

    for field in ("yes_sub_title", "title", "subtitle", "question"):
        text  = market.get(field, "") or ""
        match = _TEXT_STRIKE_RE.search(text)
        if match:
            val = float(match.group(1).replace(",", ""))
            if val > 0:
                print(f"  STRIKE parsed from {field}='{text}' → {val:.4f}")
                return val

    print(f"  STRIKE ERROR: could not determine strike. "
          f"Market keys: {list(market.keys())}")
    return 0.0


# ── v3 model: seasonal HAR realized vol + settlement-aware logistic ──────────
# Everything below is shared verbatim by calibration.py (vectorised over all
# samples) and the live path (one decision point), so training and live
# features are produced by the same code.

def _to_utc_ts(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def v3_cell_of(ts):
    """Seasonal cell = hour_utc*2 + is_weekend (Sat/Sun UTC).  0..47."""
    if isinstance(ts, pd.DatetimeIndex):
        return ts.hour.to_numpy() * 2 + (ts.dayofweek.to_numpy() >= 5).astype(int)
    t = _to_utc_ts(ts)
    return int(t.hour * 2 + (1 if t.dayofweek >= 5 else 0))


def v3_seasonal_table48(params: dict) -> np.ndarray:
    sv  = params["seasonal_vol"]
    out = np.empty(48)
    out[0::2] = np.asarray(sv["weekday"], dtype=float)
    out[1::2] = np.asarray(sv["weekend"], dtype=float)
    return out


def v3_bucket_index(sigma15, edges) -> np.ndarray:
    """Bucket i is the first with sigma15 < edge[i]; above the last edge → last bucket."""
    return np.searchsorted(np.asarray(edges, dtype=float),
                           np.asarray(sigma15, dtype=float), side="right")


class V3Bars:
    """
    Minute-grid view of 1-minute OHLC bars.

    Grid index i ↔ bar starting at grid[i].  r[i] = ln(C[i] / C[i-1]) is the
    return over bar i.  A *decision index* t means bars [0, t) are complete:
    the decision time is grid[0] + t minutes and spot ≈ C[t-1].
    Missing minutes (Coinbase omits no-trade candles) are forward-filled for
    up to V3_MAX_FFILL_MIN minutes (zero return); longer gaps stay invalid.
    """

    def __init__(self, bars: pd.DataFrame, start=None, end=None):
        b   = bars[["Open", "High", "Low", "Close"]].copy()
        idx = pd.DatetimeIndex(b.index)
        idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
        b.index = idx.floor("min")
        b = b[~b.index.duplicated(keep="last")].sort_index()

        if start is None:
            if b.empty:
                raise ValueError("V3Bars: no bars")
            start = b.index[0]
        if end is None:
            end = b.index[-1] + _MIN1
        start = _to_utc_ts(start).floor("min")
        end   = _to_utc_ts(end).floor("min")
        if end <= start:
            raise ValueError(f"V3Bars: empty grid {start} → {end}")

        grid = pd.date_range(start, end - _MIN1, freq="1min")
        g    = b.reindex(grid)

        self.grid  = grid
        self.start = start
        self.n     = len(grid)
        self.open_raw  = g["Open"].to_numpy(dtype=float)
        self.high_raw  = g["High"].to_numpy(dtype=float)
        self.low_raw   = g["Low"].to_numpy(dtype=float)
        self.close_raw = g["Close"].to_numpy(dtype=float)
        self.close_ff  = g["Close"].ffill(limit=V3_MAX_FFILL_MIN).to_numpy(dtype=float)

        r = np.full(self.n, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            r[1:] = np.log(self.close_ff[1:] / self.close_ff[:-1])
        self.r     = r
        self.valid = np.isfinite(r)
        self.cell  = v3_cell_of(grid)
        self.cnt   = np.concatenate([[0], np.cumsum(self.valid)])

    def index_of(self, ts) -> int:
        """Exact grid index of a minute-aligned timestamp (may be out of range)."""
        k = (_to_utc_ts(ts) - self.start) / _MIN1
        if abs(k - round(k)) > 1e-9:
            raise ValueError(f"{ts} is not minute-aligned with the grid")
        return int(round(k))

    def prefix(self, params: dict) -> np.ndarray:
        """Prefix sums of deseasonalised squared returns: P[k] = Σ_{i<k} (r_i/s_i)²."""
        s  = v3_seasonal_table48(params)[self.cell]
        sq = np.where(self.valid, (np.nan_to_num(self.r) / s) ** 2, 0.0)
        return np.concatenate([[0.0], np.cumsum(sq)])

    def window_rv(self, P: np.ndarray, t_idx, L: int, min_count: int):
        """Mean deseasonalised squared return over bars [t-L, t)."""
        t  = np.asarray(t_idx, dtype=int)
        a  = t - L
        ok = (a >= 0) & (t <= self.n)
        ac = np.clip(a, 0, self.n)
        tc = np.clip(t, 0, self.n)
        cnt = self.cnt[tc] - self.cnt[ac]
        ok &= cnt >= min_count
        rv = (P[tc] - P[ac]) / np.maximum(cnt, 1)
        return np.where(ok, rv, np.nan), ok

    def rv_ok(self, t_idx, windows=V3_RV_WINDOWS_MIN) -> np.ndarray:
        """Coverage check only (independent of fitted parameters)."""
        t  = np.asarray(t_idx, dtype=int)
        ok = (t >= 0) & (t <= self.n)
        tc = np.clip(t, 0, self.n)
        for L in windows:
            a  = t - L
            ac = np.clip(a, 0, self.n)
            ok &= (a >= 0) & ((self.cnt[tc] - self.cnt[ac])
                              >= math.ceil(V3_MIN_RV_COVERAGE * L))
        return ok

    def vol_state(self, t_idx, fc_cell, params: dict,
                  P: np.ndarray | None = None) -> dict:
        """HAR forecast of per-minute vol for decisions at t_idx."""
        if P is None:
            P = self.prefix(params)
        windows = tuple(int(x) for x in params.get("rv_windows_min", V3_RV_WINDOWS_MIN))
        t  = np.asarray(t_idx, dtype=int)
        ok = np.ones(len(t), dtype=bool)
        rvs = []
        for L in windows:
            rv, okL = self.window_rv(P, t, L, math.ceil(V3_MIN_RV_COVERAGE * L))
            rvs.append(rv)
            ok &= okL
        RV = np.column_stack(rvs)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            X       = np.log(np.maximum(RV, V3_RV_FLOOR))
            b       = np.asarray(params["har_coef"], dtype=float)
            var_har = np.exp(b[0] + X @ b[1:]) * float(params["har_smear"])
            long    = RV[:, windows.index(max(windows))]
            hi      = long * V3_VAR_CLAMP_RATIO
            clamped = ok & (var_har > hi)
            var     = np.clip(var_har, long / V3_VAR_CLAMP_RATIO, hi)
        s_fc = v3_seasonal_table48(params)[np.asarray(fc_cell, dtype=int)]
        sigma_min = s_fc * np.sqrt(var)
        comps     = s_fc[:, None] * np.sqrt(RV)
        return {
            "ok":             ok,
            "sigma_min":      np.where(ok, sigma_min, np.nan),
            "var_deseas":     var,
            "var_clamped_hi": clamped,
            "seas_mult":      s_fc,
            "comp_sigma_min": comps,       # per-window seasonalised vols
            "windows":        windows,
        }


def v3_inputs(log_m, log_mom, t_close, t_elapsed, sigma_min,
              basis_log: float, tau_offset_min: float,
              sigma_mult: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (z, mom).  mom = 0 where window_open is unknown or < 1 min elapsed."""
    log_m     = np.asarray(log_m,     dtype=float)
    log_mom   = np.asarray(log_mom,   dtype=float)
    t_close   = np.asarray(t_close,   dtype=float)
    t_elapsed = np.asarray(t_elapsed, dtype=float)
    sig = np.asarray(sigma_min, dtype=float) * sigma_mult
    tau = np.maximum(t_close + tau_offset_min, V3_MIN_TAU_MIN)
    with np.errstate(divide="ignore", invalid="ignore"):
        z       = (log_m - basis_log) / (sig * np.sqrt(tau))
        mom_raw = log_mom / (sig * np.sqrt(np.maximum(t_elapsed, 1.0)))
    z = np.clip(z, -V3_FEATURE_CLIP, V3_FEATURE_CLIP)
    has_mom = np.isfinite(mom_raw) & (t_elapsed >= 1.0)
    mom = np.where(has_mom, np.clip(np.nan_to_num(mom_raw),
                                    -V3_FEATURE_CLIP, V3_FEATURE_CLIP), 0.0)
    return z, mom


def v3_coef_matrix(params: dict) -> np.ndarray:
    return np.array([params["platt_by_vol"][b] for b in VOL_BUCKET_LABELS], dtype=float)


def v3_probability(log_m, log_mom, t_close, t_elapsed, sigma_min, bucket_idx,
                   params: dict, sigma_mult: float = 1.0):
    """Return (p, z, mom) arrays."""
    z, mom = v3_inputs(
        log_m, log_mom, t_close, t_elapsed, sigma_min,
        float(params.get("basis_log", 0.0)),
        float(params.get("tau_offset_min", V3_THEORY_TAU_OFFSET)),
        sigma_mult,
    )
    c   = v3_coef_matrix(params)[np.asarray(bucket_idx, dtype=int)]
    eta = c[:, 0] * z + c[:, 1] * mom + c[:, 2]
    return np.clip(expit(eta), 1e-6, 1.0 - 1e-6), z, mom


def v3_model_from_bars(
    df: pd.DataFrame,
    T,
    window_start,
    spot: float,
    strike: float,
    t_close: float,
    t_elapsed: float,
    params: dict,
) -> dict:
    """
    Full v3 evaluation for one decision point.  Uses only bars with start
    time < T.  calibration.consistency_check_v3 calls this exact function on
    historical rows and compares against the vectorised training features.
    """
    T  = _to_utc_ts(T)
    W  = _to_utc_ts(window_start)
    lookback = max(V3_RV_WINDOWS_MIN) + V3_LOOKBACK_MARGIN_MIN
    start    = T - pd.Timedelta(minutes=lookback)
    sub = df[(df.index >= start) & (df.index < T)]
    if sub.empty:
        raise RuntimeError("v3: no 1-minute bars in lookback")
    vb  = V3Bars(sub, start=start, end=T)

    t_idx   = np.array([vb.n])
    fc_cell = np.array([v3_cell_of(W)])
    st = vb.vol_state(t_idx, fc_cell, params)
    if not bool(st["ok"][0]):
        raise RuntimeError("v3: insufficient 1-minute bar coverage for RV windows")

    sigma_min = float(st["sigma_min"][0])
    sigma15   = sigma_min * math.sqrt(HORIZON_MINUTES)
    b_idx     = v3_bucket_index(np.array([sigma15]), params["bucket_edges_raw"])

    window_open = None
    if start <= W < T:
        o = vb.open_raw[vb.index_of(W)]
        if np.isfinite(o) and o > 0:
            window_open = float(o)

    log_m   = math.log(spot / strike)
    log_mom = math.log(spot / window_open) if window_open else float("nan")
    args = (np.array([log_m]), np.array([log_mom]),
            np.array([float(t_close)]), np.array([float(t_elapsed)]),
            np.array([sigma_min]), b_idx, params)

    p, z, mom = v3_probability(*args)
    prob = float(p[0])

    # Band: disagreement between the ≥60-minute vol estimates and the forecast.
    band_cols   = [st["windows"].index(L) for L in V3_BAND_WINDOWS_MIN
                   if L in st["windows"]]
    comps15     = (np.append(st["comp_sigma_min"][0, band_cols], sigma_min)
                   * math.sqrt(HORIZON_MINUTES))
    sigma_unc15 = float((comps15.max() - comps15.min()) / 2.0)
    delta15     = min(VOL_UNCERTAINTY_MULT * sigma_unc15, MAX_BAND_SIGMA_FRAC * sigma15)
    rel         = delta15 / sigma15 if sigma15 > 0 else 0.0
    p_a = float(v3_probability(*args, sigma_mult=1.0 - rel)[0][0])
    p_b = float(v3_probability(*args, sigma_mult=1.0 + rel)[0][0])
    raw_low, raw_high = min(p_a, p_b), max(p_a, p_b)

    zf        = float(z[0])
    half_min  = ATM_MIN_BAND_WIDTH * math.exp(-0.5 * zf ** 2) / 2.0
    prob_low  = float(np.clip(min(raw_low,  prob - half_min), 0.0, 1.0))
    prob_high = float(np.clip(max(raw_high, prob + half_min), 0.0, 1.0))

    tau_off = float(params.get("tau_offset_min", V3_THEORY_TAU_OFFSET))
    return {
        "prob": prob, "prob_low": prob_low, "prob_high": prob_high,
        "raw_low": raw_low, "raw_high": raw_high,
        "z": zf, "momentum": float(mom[0]),
        "sigma_min": sigma_min, "sigma15": sigma15,
        "sigma15_deseas": float(math.sqrt(st["var_deseas"][0]) * math.sqrt(HORIZON_MINUTES)),
        "sigma_unc15": sigma_unc15, "delta_sigma15": delta15,
        "seas_mult": float(st["seas_mult"][0]),
        "var_clamped": bool(st["var_clamped_hi"][0]),
        "bucket_idx": int(b_idx[0]), "bucket": VOL_BUCKET_LABELS[int(b_idx[0])],
        "window_open": window_open,
        "t_close": float(t_close), "t_elapsed": float(t_elapsed),
        "tau_eff": max(float(t_close) + tau_off, V3_MIN_TAU_MIN),
        "basis_log": float(params.get("basis_log", 0.0)),
    }


def predict_prob_above_v3(
    df: pd.DataFrame,
    origin_price: float,
    strike: float,
    close_time: datetime,
    now: datetime,
    params: dict,
) -> tuple[float, float, float, dict]:
    now_ts   = _to_utc_ts(now)
    close_ts = _to_utc_ts(close_time)
    W        = close_ts - pd.Timedelta(minutes=HORIZON_MINUTES)

    last_bar = df.index[-1]
    T   = min(now_ts.floor("min"), last_bar + _MIN1)
    lag = (now_ts - T).total_seconds()
    if lag > V3_LIVE_MAX_BAR_LAG_SECONDS:
        raise RuntimeError(f"v3: newest complete bar ends {lag:.0f}s before now "
                           f"(limit {V3_LIVE_MAX_BAR_LAG_SECONDS}s)")

    last_close = float(df.loc[df.index < T, "Close"].iloc[-1])
    div = abs(math.log(origin_price / last_close))
    if div > V3_MAX_SPOT_BAR_DIVERGENCE:
        raise RuntimeError(f"v3: spot {origin_price:.4f} vs last bar close "
                           f"{last_close:.4f} differ by {div:.2%}")

    t_close   = (close_ts - now_ts).total_seconds() / 60.0
    t_elapsed = (now_ts - W).total_seconds() / 60.0
    res = v3_model_from_bars(df, T, W, origin_price, strike,
                             t_close, t_elapsed, params)

    print(f"  VOL v3: sigma15={res['sigma15']:.5f}  deseas={res['sigma15_deseas']:.5f}  "
          f"seas_mult={res['seas_mult']:.3f}  bucket={res['bucket']}  "
          f"unc=±{res['sigma_unc15']:.5f}{'  [CLAMPED]' if res['var_clamped'] else ''}")
    print(f"  MODEL v3: t_close={t_close:.2f}m  tau_eff={res['tau_eff']:.2f}m  "
          f"basis={res['basis_log'] * 1e4:+.2f}bp  z={res['z']:+.3f}  "
          f"mom={res['momentum']:+.3f}")
    print(f"  MODEL v3: prob={res['prob']:.4f}  "
          f"raw_band=[{res['raw_low']:.4f}, {res['raw_high']:.4f}]  "
          f"final_band=[{res['prob_low']:.4f}, {res['prob_high']:.4f}]")

    info = {
        **res,
        # keys kept identical to the ETH bot for live_trading.py / CSV logs
        "sigma_raw":  res["sigma15_deseas"],
        "sigma_seas": res["sigma15"],
        "vol_scale":  1.0,
        "bar_lag_seconds": lag,
    }
    return res["prob"], res["prob_low"], res["prob_high"], info


# ── Kalshi API ────────────────────────────────────────────────────────────────

_private_key_cache = None


def _get_private_key():
    global _private_key_cache
    if _private_key_cache is None:
        if KALSHI_KEY_PATH is None or not KALSHI_KEY_PATH.exists():
            raise RuntimeError("KALSHI_PRIVATE_KEY_PATH not set or file missing")
        _private_key_cache = serialization.load_pem_private_key(
            KALSHI_KEY_PATH.read_bytes(), password=None
        )
    return _private_key_cache


def _sign(method: str, path: str) -> dict:
    if not KALSHI_KEY_ID or KALSHI_KEY_PATH is None:
        raise RuntimeError("KALSHI_API_KEY_ID / KALSHI_PRIVATE_KEY_PATH not set — "
                           "authenticated Kalshi calls are unavailable.")
    private_key = _get_private_key()
    ts_ms   = str(int(time.time() * 1000))
    message = f"{ts_ms}{method.upper()}{path.split('?')[0]}".encode()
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


def fetch_snapshot_quote(ticker: str) -> tuple[float | None, float | None]:
    """Top of book from the /markets/{ticker} snapshot. Can lag the live book."""
    data = kalshi_get(f"/markets/{ticker}")
    m    = data.get("market", data)
    return (
        _parse_price(m.get("yes_bid_dollars"), m.get("yes_bid")),
        _parse_price(m.get("yes_ask_dollars"), m.get("yes_ask")),
    )


def _parse_level(level) -> tuple[float | None, float]:
    try:
        if isinstance(level, dict):
            raw_p = level.get("price_dollars", level.get("price"))
            raw_q = (level.get("count_fp") or level.get("count")
                     or level.get("quantity") or level.get("size") or 0)
        else:
            raw_p, raw_q = level[0], level[1]
        p = float(raw_p)
        q = float(raw_q)
    except (TypeError, ValueError, IndexError, KeyError):
        return None, 0.0
    if p > 1.0:
        p /= 100.0
    if not (0.0 < p < 1.0) or q <= 0:
        return None, 0.0
    return round(p, 4), q


def _best_level(levels) -> tuple[float | None, float]:
    best_p, best_q = None, 0.0
    for lvl in levels or []:
        p, q = _parse_level(lvl)
        if p is not None and (best_p is None or p > best_p):
            best_p, best_q = p, q
    return best_p, best_q


def fetch_orderbook_quote(ticker: str, depth: int = ORDERBOOK_DEPTH) -> dict:
    data = kalshi_get(f"/markets/{ticker}/orderbook", {"depth": depth})
    ob   = data.get("orderbook_fp") or data.get("orderbook") or data
    yes_levels = ob.get("yes_dollars") or ob.get("yes") or []
    no_levels  = ob.get("no_dollars")  or ob.get("no")  or []

    yes_bid, bid_size  = _best_level(yes_levels)
    no_bid,  ask_size  = _best_level(no_levels)
    yes_ask = round(1.0 - no_bid, 4) if no_bid is not None else None
    return {"yes_bid": yes_bid, "yes_ask": yes_ask,
            "bid_size": bid_size, "ask_size": ask_size, "source": "orderbook"}


def fetch_book_quote(ticker: str) -> dict:
    try:
        book = fetch_orderbook_quote(ticker)
        if book["yes_bid"] is not None and book["yes_ask"] is not None:
            return book
        print(f"  QUOTE: order book one-sided for {ticker} "
              f"(bid={book['yes_bid']} ask={book['yes_ask']}) — using snapshot")
    except Exception as e:
        print(f"  QUOTE: order book fetch failed for {ticker} ({e}) — using snapshot")
    bid, ask = fetch_snapshot_quote(ticker)
    return {"yes_bid": bid, "yes_ask": ask,
            "bid_size": 0.0, "ask_size": 0.0, "source": "snapshot"}


def fetch_quote(ticker: str) -> tuple[float | None, float | None]:
    q = fetch_book_quote(ticker)
    return q["yes_bid"], q["yes_ask"]


def quote_problem(yes_bid: float | None, yes_ask: float | None) -> str | None:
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
    raw_buy  = prob_low - yes_ask
    raw_sell = yes_bid  - prob_high
    return (
        raw_buy,  raw_buy  - fee_per_contract(yes_ask),
        raw_sell, raw_sell - fee_per_contract(yes_bid),
    )


# ── Execution pricing ─────────────────────────────────────────────────────────

def ceil_to_tick(price: float, tick: float = PRICE_TICK) -> float:
    return round(math.ceil(round(price / tick, 6)) * tick, 2)


def floor_to_tick(price: float, tick: float = PRICE_TICK) -> float:
    return round(math.floor(round(price / tick, 6)) * tick, 2)


def net_edge_at(price: float, direction: str,
                prob_low: float, prob_high: float) -> float:
    if direction == "buy":
        return prob_low - price - fee_per_contract(price)
    return price - prob_high - fee_per_contract(price)


def limit_price_for(
    direction: str,
    prob_low: float,
    prob_high: float,
    yes_bid: float,
    yes_ask: float,
    min_edge: float,
    max_slippage: float = MAX_SLIPPAGE_DOLLARS,
) -> dict:
    if direction == "buy":
        touch = min(ceil_to_tick(yes_ask), 0.99)
        step  = PRICE_TICK
        bound = min(yes_ask + max_slippage, 0.99)
    elif direction == "sell":
        touch = max(floor_to_tick(yes_bid), 0.01)
        step  = -PRICE_TICK
        bound = max(yes_bid - max_slippage, 0.01)
    else:
        raise ValueError(f"direction must be 'buy' or 'sell', got {direction!r}")

    edge_touch = net_edge_at(touch, direction, prob_low, prob_high)
    if edge_touch < min_edge:
        return {"limit": None, "touch": touch,
                "edge_at_limit": edge_touch, "edge_at_touch": edge_touch}

    limit = touch
    while True:
        nxt = round(limit + step, 2)
        past_bound = nxt > bound + 1e-9 if direction == "buy" else nxt < bound - 1e-9
        if past_bound or not (0.01 <= nxt <= 0.99):
            break
        if net_edge_at(nxt, direction, prob_low, prob_high) < min_edge:
            break
        limit = nxt

    return {"limit": limit, "touch": touch,
            "edge_at_limit": net_edge_at(limit, direction, prob_low, prob_high),
            "edge_at_touch": edge_touch}


# ── Main signal function ──────────────────────────────────────────────────────

def get_signal(
    portfolio_value: float,
    available_balance: float,
) -> dict:
    calib = load_calibration()
    now   = datetime.now(timezone.utc)

    ctx: dict = {"now": now,
                 "calibration_version": calib["version"] if calib else "none",
                 "params_version": PARAMS_VERSION}

    def _pass(reason: str) -> dict:
        return {**ctx, "decision": "PASS", "reason": reason}

    # 0. Never trade without a SOL-fitted calibration
    if calib is None:
        return _pass(f"No {COINBASE_PRODUCT}/{KALSHI_SERIES} calibration deployed — "
                     f"run calibration.py --write.")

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

    now = datetime.now(timezone.utc)
    ctx["now"] = now
    minutes_to_close = (close_time - now).total_seconds() / 60
    ctx.update(origin_price=origin_price, is_live_price=is_live_price,
               minutes_to_close=minutes_to_close, bar_source="coinbase")

    print(f"  PRICE: SOL={origin_price:.4f}  live={is_live_price}  "
          f"bar_time={last_bar.strftime('%H:%M UTC')}  age={age_seconds:.0f}s")
    print(f"  MARKET: ticker={ctx['ticker']}  strike={strike:.4f}  "
          f"T_close={minutes_to_close:.1f}m  model={PARAMS_VERSION}")

    if minutes_to_close < MIN_MINUTES_TO_CLOSE:
        return _pass(f"Contract expires in {minutes_to_close:.1f}m "
                     f"(min={MIN_MINUTES_TO_CLOSE}m) — too close to expiry.")
    if minutes_to_close > MAX_MINUTES_TO_CLOSE:
        return _pass(f"Contract expires in {minutes_to_close:.1f}m "
                     f"(max={MAX_MINUTES_TO_CLOSE}m) — likely wrong contract.")
    if minutes_to_close > V3_MAX_MINUTES_TO_CLOSE:
        return _pass(f"Contract expires in {minutes_to_close:.1f}m — outside the "
                     f"calibrated range (≤{V3_MAX_MINUTES_TO_CLOSE:.0f}m).")

    # 4. Strike sanity: a 15-minute market's strike is the window-open price
    gap = abs(math.log(origin_price / strike))
    if gap > MAX_STRIKE_SPOT_LOG_DIFF:
        return _pass(f"Strike {strike:.4f} is {gap:.1%} from spot {origin_price:.4f} "
                     f"(limit {MAX_STRIKE_SPOT_LOG_DIFF:.0%}) — strike or price data suspect.")

    # 5. Model
    try:
        model_prob, prob_low, prob_high, info = predict_prob_above_v3(
            df, origin_price, strike, close_time, now, calib)
    except RuntimeError as e:
        return _pass(f"v3 model unavailable: {e}")

    ctx.update(window_open=info.get("window_open"), z=info["z"],
               sigma_min=info["sigma_min"], tau_eff=info["tau_eff"],
               basis_bp=info["basis_log"] * 1e4, var_clamped=info["var_clamped"])
    if math.isnan(model_prob):
        return _pass("Model returned NaN.")
    ctx.update(model_prob=model_prob, prob_low=prob_low, prob_high=prob_high,
               sigma_raw=info["sigma_raw"], sigma_seas=info["sigma_seas"],
               seas_mult=info["seas_mult"], vol_bucket=info["bucket"],
               vol_scale=info["vol_scale"], momentum=info.get("momentum", 0.0))
    if V3_PASS_ON_VAR_CLAMP and info["var_clamped"]:
        return _pass(f"Vol forecast hit the upper clamp ({V3_VAR_CLAMP_RATIO:.0f}× 24h RV) "
                     f"— outside the fitted range, not trading.")

    # 6. Fresh quote — live order book (snapshot only as fallback)
    book = fetch_book_quote(ctx["ticker"])
    yes_bid, yes_ask = book["yes_bid"], book["yes_ask"]
    print(f"  QUOTE ({book['source']}): bid={yes_bid} x{book['bid_size']:.0f}  "
          f"ask={yes_ask} x{book['ask_size']:.0f}  "
          f"(listing was bid={pre_bid} ask={pre_ask})")
    ctx.update(yes_bid=yes_bid, yes_ask=yes_ask, quote_source=book["source"])
    problem = quote_problem(yes_bid, yes_ask)
    if problem:
        return _pass(problem)

    # 7. Edge (screen on the raw touch)
    raw_buy, net_buy, raw_sell, net_sell = compute_edges(
        prob_low, prob_high, yes_bid, yes_ask)
    print(f"  EDGE: raw_buy={raw_buy:+.4f}  net_buy={net_buy:+.4f}  "
          f"raw_sell={raw_sell:+.4f}  net_sell={net_sell:+.4f}")
    ctx.update(net_buy=net_buy, net_sell=net_sell)

    buy_qualifies  = net_buy  >= MIN_NET_EDGE_BUY
    sell_qualifies = net_sell >= MIN_NET_EDGE_SELL

    if buy_qualifies and (not sell_qualifies or net_buy >= net_sell):
        direction, dir_key = "BUY YES", "buy"
        kelly_prob = prob_low
        min_edge   = MIN_NET_EDGE_BUY
    elif sell_qualifies:
        spread = yes_ask - yes_bid
        if yes_bid < SELL_MIN_BID:
            return _pass(f"SELL YES skipped: bid {yes_bid:.4f} below floor {SELL_MIN_BID}.")
        if spread > SELL_MAX_SPREAD:
            return _pass(f"SELL YES skipped: spread {spread:.4f} too wide.")
        direction, dir_key = "SELL YES", "sell"
        kelly_prob = prob_high
        min_edge   = MIN_NET_EDGE_SELL
    else:
        return _pass(f"No edge: buy {net_buy:+.2%} (need {MIN_NET_EDGE_BUY:.0%}), "
                     f"sell {net_sell:+.2%} (need {MIN_NET_EDGE_SELL:.0%}).")

    # 8. Tick-aware limit price
    px = limit_price_for(dir_key, prob_low, prob_high, yes_bid, yes_ask, min_edge)
    if px["limit"] is None:
        return _pass(f"{direction}: edge {px['edge_at_touch']:+.2%} at whole-cent touch "
                     f"{px['touch']:.2f} below min {min_edge:.0%}.")
    trade_price = px["limit"]
    raw_edge = (prob_low - px["touch"]) if dir_key == "buy" else (px["touch"] - prob_high)
    net_edge = px["edge_at_touch"]

    # 9. Kelly sizing at the LIMIT (worst-case) price
    n_contracts, dollar_allocation = kelly_contracts(
        kelly_prob, trade_price, portfolio_value, available_balance, dir_key
    )
    if n_contracts == 0:
        return _pass("Kelly allocation rounds to 0 contracts.")

    total_fee = kalshi_taker_fee(n_contracts, trade_price)

    # 10. Execution guidance
    edge_at_prices = {}
    for k in range(4):
        if dir_key == "buy":
            p = round(px["touch"] + k * PRICE_TICK, 2)
            edge_at_prices[f"touch+{k}c"] = round(
                net_edge_at(p, "buy", prob_low, prob_high), 4)
        else:
            p = round(px["touch"] - k * PRICE_TICK, 2)
            edge_at_prices[f"touch-{k}c"] = round(
                net_edge_at(p, "sell", prob_low, prob_high), 4)

    return {
        **ctx,
        "decision":                direction,
        "direction_key":           dir_key,
        "trade_price":             trade_price,
        "touch_price":             px["touch"],
        "net_edge_at_limit":       px["edge_at_limit"],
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