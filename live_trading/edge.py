"""
edge.py

Signal generator for Kalshi KXBTC15M (BTC up/down over 15-minute windows).
Imported by live_trading.py, calibration.py and refit_calibration.py, so the live
signal and the calibration fit run the *same* feature and probability code.

Main entry point
    get_signal(bankroll, available_cash, allow_unfitted=False) -> dict

What the contract pays (this drives the whole model)
    • YES pays $1 if the CF Benchmarks BRTI averaged over the 60 seconds before
      close_time is above floor_strike, which is fixed when the window opens.
    • Because settlement is a 60-second average, the variance still to come with
      τ minutes left is σ²·(τ − 2/3), not σ²·τ. (The old code used σ²·(τ + 1),
      which made the model far too unsure late in the window.)
    • We observe Coinbase, not BRTI. The Coinbase↔BRTI basis at the open shows up in
      the strike itself: b_open = ln K − ln(Coinbase average over the minute before
      the open). The model learns how much of that basis persists (ρ).

Probability model (every parameter is fitted by calibration.py; none hand-tuned)
    d_i      = r_i² / f(bin_i)        1-min squared log returns, deseasonalised by a
                                      US-Eastern time-of-day × weekday/weekend profile f
    v_k      = mean d over the last 15 / 60 / 240 / 1440 minutes
    ln v̂     = c0 + Σ w_k · ln v_k     HAR forecast of per-minute variance
    var      = s²·f(window)·v̂·τ_eff·(τ_eff/τ_ref)^γ + σ_b²
    x        = ln(S/K) + ρ·b_open + β
    p_model  = T_ν( x/√var · √(ν/(ν−2)) )          unit-variance Student-t
    p        = σ(a·logit p_model + c·logit mid + b)  market blend, used only if it was
                                                     fitted and beat p_model out of sample

Edge logic (fees included, evaluated at the worst price the IOC order can fill)
    BUY YES  if p − limit_buy − fee  ≥ MIN_NET_EDGE_BUY     limit_buy  = ask + SLIPPAGE
    SELL YES if limit_sell − p − fee ≥ MIN_NET_EDGE_SELL    limit_sell = bid − SLIPPAGE
             (selling YES = buying NO at 1 − limit_sell)

Sizing
    Fractional Kelly on p with exact $1-binary payoffs, capped per trade and by cash.

Calibration file
    calibration_params.json is re-checked on every get_signal() call and hot-reloaded
    when it changes. Old-format files (from the previous model) are rejected; until a
    fitted file exists, get_signal() still computes probabilities but returns PASS
    unless allow_unfitted=True (dry runs).
"""

from __future__ import annotations

import base64
import json
import math
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, padding
from dotenv import load_dotenv
from scipy.special import expit, logit
from scipy.stats import t as student_t

warnings.filterwarnings("ignore", category=DeprecationWarning)

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT.parent / ".env")
load_dotenv(PROJECT_ROOT / ".env")   # either location works; existing env vars win

# ── Credentials ───────────────────────────────────────────────────────────────
# getenv (not os.environ[...]) so calibration can run without Kalshi keys:
# all market-data endpoints it uses are public.

KALSHI_KEY_ID   = os.getenv("KALSHI_API_KEY_ID", "")
_KEY_PATH_RAW   = os.getenv("KALSHI_PRIVATE_KEY_PATH", "")
KALSHI_KEY_PATH = Path(_KEY_PATH_RAW).expanduser() if _KEY_PATH_RAW else None
KALSHI_BASE_URL = os.getenv(
    "KALSHI_BASE_URL", "https://external-api.kalshi.com/trade-api/v2"
).rstrip("/")

CALIBRATION_FILE = PROJECT_ROOT / "calibration_params.json"

# ── Market definition ─────────────────────────────────────────────────────────

KALSHI_SERIES          = "KXBTC15M"
WINDOW_MINUTES         = 15
SETTLE_AVG_MINUTES     = 1.0              # settlement = 60-second average before close
ENTRY_MINUTES          = tuple(range(1, 13))   # minutes into the window live may trade
MIN_MINUTES_TO_CLOSE   = 2.5
MAX_MINUTES_TO_CLOSE   = WINDOW_MINUTES + 0.5
DECISION_LAG_MINUTES   = 0.08             # ≈5 s from the minute mark to the decision
MAX_BOUNDARY_DIFF_SECONDS = 120
DEFAULT_EXCHANGE_INDEX = int(os.getenv("KALSHI_EXCHANGE_INDEX", "2"))   # crypto shard
ACCEPTED_STRIKE_TYPES  = {None, "", "greater", "greater_or_equal"}

# ── Trading constants ─────────────────────────────────────────────────────────

CONTRACT_VALUE             = 1.00
TAKER_FEE_RATE             = float(os.getenv("KALSHI_TAKER_FEE_RATE", "0.07"))
HTTP_TIMEOUT               = 10
KELLY_FRACTION             = 0.25     # quarter Kelly on the calibrated probability
MAX_POSITION_FRACTION_BUY  = 0.10     # max fraction of bankroll at risk per trade
MAX_POSITION_FRACTION_SELL = 0.05
MAX_CONTRACTS_PER_ORDER    = 1000
MIN_NET_EDGE_BUY           = 0.05
MIN_NET_EDGE_SELL          = 0.08
SLIPPAGE                   = 0.01     # IOC limit is 1¢ through the touch; edge checked there
MIN_QUOTE_PRICE            = 0.05     # skip quotes outside [5¢, 95¢]
MAX_QUOTE_PRICE            = 0.95
MAX_SPREAD_BUY             = 0.10
SELL_MIN_BID               = 0.08     # don't sell YES below this bid (= buy NO above 92¢)
SELL_MAX_SPREAD            = 0.10
SIGNAL_MAX_AGE_SECONDS     = 20       # executor must discard older signals
MAX_CALIBRATION_AGE_DAYS   = 21       # live trading blocks on staler parameters

# ── Model constants ───────────────────────────────────────────────────────────

MODEL_NAME          = "har_t_v2"
HAR_LOOKBACKS       = (15, 60, 240, 1440)
HISTORY_MINUTES     = max(HAR_LOOKBACKS) + 90
FFILL_LIMIT_MINUTES = 5
MIN_VALID_FRACTION  = 0.8
N_SEASON_BINS       = 192              # 96 quarter-hours (US Eastern) × {weekday, weekend}
TAU_REF             = 7.0
B_OPEN_MAX          = 0.0020           # |ln K − ln open_avg| > 20 bps ⇒ not a basis, use 0
EPS                 = 1e-6
VOL_BUCKET_LABELS   = ["very_low", "low", "medium", "high", "very_high"]

# Data-quality guards (live)
MAX_CANDLE_AGE_MINUTES = 3.0
MAX_SPOT_AGE_SECONDS   = 10
MAX_SPOT_VS_CANDLE     = 0.01          # spot more than 1% from last 1-min close ⇒ bad data
MAX_VENUE_DEV_BPS      = 15.0          # Coinbase vs Kraken/Bitstamp median
CROSS_CHECK_VENUES     = True

COINBASE_BASE = "https://api.exchange.coinbase.com"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_time(value) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    v = str(value).strip()
    if v.endswith("Z"):
        v = v[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(v)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _to_float(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


# ═════════════════════════════════════════════════════════════════════════════
#  Calibration parameters (hot-reloadable)
# ═════════════════════════════════════════════════════════════════════════════

DEFAULT_CALIBRATION: dict = {
    "model":   MODEL_NAME,
    "version": "unfitted-default",
    "fitted":  False,
    "seasonal": [1.0] * N_SEASON_BINS,
    "har": {"c0": 0.0, "w": [0.30, 0.30, 0.20, 0.20], "logv_floor": 1e-12},
    "link": {"scale": 1.0, "rho": 0.0, "beta": 0.0, "noise_sd": 2e-5,
             "gamma": 0.0, "nu": 5.0, "tau_ref": TAU_REF},
    "regime_edges": [-8.4, -8.0, -7.7, -7.3],     # ln per-minute vol forecast
    "market_blend": {"enabled": False, "a": 1.0, "c": 0.0, "b": 0.0},
}


def validate_calibration(params: dict) -> dict:
    """Return a normalised copy, or raise ValueError if unusable / wrong model."""
    if params.get("model") != MODEL_NAME:
        raise ValueError(f"incompatible calibration (model={params.get('model')!r}, "
                         f"expected {MODEL_NAME!r}) — refit with calibration.py")

    seasonal = [float(x) for x in params["seasonal"]]
    if len(seasonal) != N_SEASON_BINS or not all(0.05 <= s <= 20 for s in seasonal):
        raise ValueError("seasonal profile must have 192 factors in [0.05, 20]")

    har = params["har"]
    w = [float(x) for x in har["w"]]
    c0, floor = float(har["c0"]), float(har.get("logv_floor", 1e-12))
    if len(w) != len(HAR_LOOKBACKS) or not all(math.isfinite(x) and abs(x) <= 3 for x in w):
        raise ValueError(f"bad HAR weights {w}")
    if not math.isfinite(c0) or abs(c0) > 30 or not (0 < floor < 1e-3):
        raise ValueError(f"bad HAR intercept/floor {c0}, {floor}")

    lk = {k: float(v) for k, v in params["link"].items()}
    lk.setdefault("tau_ref", TAU_REF)
    checks = [
        (0.2 <= lk["scale"] <= 5.0, "scale"), (-1.0 <= lk["rho"] <= 2.0, "rho"),
        (abs(lk["beta"]) <= 0.005, "beta"), (0.0 <= lk["noise_sd"] <= 0.01, "noise_sd"),
        (-1.0 <= lk["gamma"] <= 1.0, "gamma"), (2.05 < lk["nu"] <= 1000.0, "nu"),
    ]
    bad = [name for ok, name in checks if not ok]
    if bad:
        raise ValueError(f"link parameters out of range: {bad} in {lk}")

    edges = [float(x) for x in params.get("regime_edges", DEFAULT_CALIBRATION["regime_edges"])]
    if len(edges) != len(VOL_BUCKET_LABELS) - 1 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError(f"regime edges must be 4 increasing values: {edges}")

    mb = dict(DEFAULT_CALIBRATION["market_blend"], **(params.get("market_blend") or {}))
    mb = {"enabled": bool(mb["enabled"]), "a": float(mb["a"]),
          "c": float(mb["c"]), "b": float(mb["b"])}
    if not (0 <= mb["a"] <= 5 and -1 <= mb["c"] <= 5 and abs(mb["b"]) <= 3):
        raise ValueError(f"market blend out of range: {mb}")

    out = dict(params)
    out.update(seasonal=seasonal, har={"c0": c0, "w": w, "logv_floor": floor},
               link=lk, regime_edges=edges, market_blend=mb)
    out.setdefault("version", "unversioned")
    out["fitted"] = bool(out.get("fitted", False))
    return out


_calibration: dict = validate_calibration(DEFAULT_CALIBRATION)
_calibration_mtime: float | None = None
_calibration_lock = threading.Lock()


def load_calibration(force: bool = False) -> dict:
    """Hot-reload calibration_params.json when its mtime changes; keep the old one on error."""
    global _calibration, _calibration_mtime
    with _calibration_lock:
        try:
            mtime = CALIBRATION_FILE.stat().st_mtime
        except FileNotFoundError:
            return _calibration
        if not force and mtime == _calibration_mtime:
            return _calibration
        _calibration_mtime = mtime          # record even on failure: don't retry every call
        try:
            params = validate_calibration(json.loads(CALIBRATION_FILE.read_text()))
        except Exception as e:
            print(f"  CALIBRATION: could not use {CALIBRATION_FILE.name} ({e}) — "
                  f"keeping '{_calibration['version']}'")
            return _calibration
        _calibration = params
        print(f"  CALIBRATION: loaded '{params['version']}' (fitted={params['fitted']})")
        return _calibration


def get_calibration() -> dict:
    return _calibration


def calibration_age_days(params: dict | None = None) -> float | None:
    t = parse_time((params or _calibration).get("fitted_at"))
    return None if t is None else (utcnow() - t).total_seconds() / 86400


def calibration_block_reason(params: dict | None = None) -> str | None:
    """Why live orders must not use these parameters, or None if they are fine."""
    p = params or _calibration
    if not p.get("fitted"):
        return "No fitted calibration — run calibration.py --write (or refit_calibration.py)."
    age = calibration_age_days(p)
    if age is not None and age > MAX_CALIBRATION_AGE_DAYS:
        return f"Calibration '{p['version']}' is {age:.0f} days old (max {MAX_CALIBRATION_AGE_DAYS})."
    return None


load_calibration()


# ═════════════════════════════════════════════════════════════════════════════
#  Model — pure functions shared by live and calibration
# ═════════════════════════════════════════════════════════════════════════════

def season_bins(times) -> np.ndarray:
    """0..95 = US-Eastern quarter-hour on weekdays, 96..191 = same on Sat/Sun."""
    idx = pd.DatetimeIndex(times)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    et = idx.tz_convert("America/New_York")
    q = np.asarray(et.hour) * 4 + np.asarray(et.minute) // 15
    weekend = np.asarray(et.dayofweek) >= 5
    return (q + 96 * weekend).astype(np.int64)


def prepare_minute_grid(bars: pd.DataFrame) -> dict:
    """
    Put 1-min OHLC bars (UTC bar-start index) on a gap-free minute grid.
    Missing closes are forward-filled for up to FFILL_LIMIT_MINUTES; returns
    across longer gaps are marked invalid.
    """
    idx = pd.date_range(bars.index[0].floor("min"), bars.index[-1].floor("min"),
                        freq="1min", tz="UTC")
    b = bars.reindex(idx)
    close_raw = b["Close"].to_numpy(dtype=float)
    present = np.isfinite(close_raw) & (close_raw > 0)
    close = (pd.Series(np.where(present, close_raw, np.nan), index=idx)
             .ffill(limit=FFILL_LIMIT_MINUTES).to_numpy())
    r = np.full(len(idx), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        r[1:] = np.diff(np.log(close))
    r_ok = np.isfinite(r)
    return {
        "times": idx,
        "open": b["Open"].to_numpy(dtype=float),
        "close_raw": close_raw,
        "close": close,
        "present": present,
        "r": np.where(r_ok, r, 0.0),
        "r_ok": r_ok,
        "bins": season_bins(idx),
    }


def deseasonalised_sq_returns(grid: dict, seasonal) -> np.ndarray:
    return grid["r"] ** 2 / np.asarray(seasonal, dtype=float)[grid["bins"]]


def cumulative_sums(d: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, d, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok.astype(np.int64))])
    return cs, cn


def har_log_features(d, ok, end_idx, floor, cums=None) -> tuple[np.ndarray, np.ndarray]:
    """ln(mean deseasonalised squared return) over each HAR lookback ending at end_idx."""
    cs, cn = cums if cums is not None else cumulative_sums(d, ok)
    end = np.asarray(end_idx, dtype=np.int64) + 1
    feats = np.empty((len(end), len(HAR_LOOKBACKS)))
    good = np.ones(len(end), dtype=bool)
    for j, L in enumerate(HAR_LOOKBACKS):
        start = end - L
        s0 = np.clip(start, 0, None)
        cnt = cn[end] - cn[s0]
        good &= (start >= 0) & (cnt >= MIN_VALID_FRACTION * L)
        mean = (cs[end] - cs[s0]) / np.maximum(cnt, 1)
        feats[:, j] = np.log(np.maximum(mean, floor))
    return feats, good


def forecast_logv(feats: np.ndarray, params: dict) -> np.ndarray:
    har = params["har"]
    return har["c0"] + np.asarray(feats) @ np.asarray(har["w"], dtype=float)


def tau_effective(tau_min) -> np.ndarray:
    """Variance-equivalent minutes left when settlement averages the final minute."""
    tau = np.asarray(tau_min, dtype=float)
    A = SETTLE_AVG_MINUTES
    return np.where(tau >= A, tau - 2.0 * A / 3.0, np.maximum(tau, 0.0) ** 3 / (3.0 * A * A))


def open_basis(strike, open_avg) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        b = np.log(np.asarray(strike, dtype=float)) - np.log(np.asarray(open_avg, dtype=float))
    return np.where(np.isfinite(b) & (np.abs(b) <= B_OPEN_MAX), b, 0.0)


def model_components(log_moneyness, b_open, logv, f_target, tau_min, params):
    """Returns (p_model, variance of the remaining log return, location x)."""
    lk = params["link"]
    te = np.maximum(tau_effective(tau_min), 1e-4)
    var = (lk["scale"] ** 2 * np.asarray(f_target) * np.exp(logv) * te
           * (te / lk.get("tau_ref", TAU_REF)) ** lk["gamma"] + lk["noise_sd"] ** 2)
    x = np.asarray(log_moneyness) + lk["rho"] * np.asarray(b_open) + lk["beta"]
    nu = lk["nu"]
    z = x / np.sqrt(var) * math.sqrt(nu / (nu - 2.0))
    return np.clip(student_t.cdf(z, df=nu), EPS, 1 - EPS), var, x


def model_prob(log_moneyness, b_open, logv, f_target, tau_min, params) -> np.ndarray:
    return model_components(log_moneyness, b_open, logv, f_target, tau_min, params)[0]


def blend_prob(p_model, mid, params) -> np.ndarray:
    mb = params.get("market_blend") or {}
    p_model = np.asarray(p_model, dtype=float)
    if not mb.get("enabled"):
        return p_model
    lm = logit(np.clip(p_model, EPS, 1 - EPS))
    lq = logit(np.clip(np.asarray(mid, dtype=float), 0.01, 0.99))
    return np.clip(expit(mb["a"] * lm + mb["c"] * lq + mb["b"]), EPS, 1 - EPS)


def vol_bucket(log_sigma_min: float, params: dict | None = None) -> str:
    edges = (params or _calibration)["regime_edges"]
    for i, e in enumerate(edges):
        if log_sigma_min < e:
            return VOL_BUCKET_LABELS[i]
    return VOL_BUCKET_LABELS[-1]


def compute_live_features(candles: pd.DataFrame, window_start, params: dict) -> dict:
    """
    Model inputs from complete 1-min candles, exactly as calibration.py computes them:
    HAR features end at the last complete candle; open_avg is the (O+C)/2 of the
    candle covering the minute before the window opened.
    """
    ws = pd.Timestamp(window_start)
    ws = ws.tz_localize("UTC") if ws.tzinfo is None else ws.tz_convert("UTC")
    df = candles[candles.index >= candles.index[-1] - pd.Timedelta(minutes=HISTORY_MINUTES)]
    grid = prepare_minute_grid(df)
    d = deseasonalised_sq_returns(grid, params["seasonal"])
    n = len(grid["times"]) - 1
    feats, good = har_log_features(d, grid["r_ok"], np.array([n]), params["har"]["logv_floor"])
    logv = float(forecast_logv(feats, params)[0])

    pos = int(grid["times"].get_indexer([ws - pd.Timedelta(minutes=1)])[0])
    open_avg = (0.5 * (grid["open"][pos] + grid["close_raw"][pos])
                if pos >= 0 and grid["present"][pos] else float("nan"))
    f_target = float(np.asarray(params["seasonal"])[season_bins([ws])[0]])
    return {
        "logv": logv, "features_ok": bool(good[0]), "f_target": f_target,
        "open_avg": float(open_avg), "feats": feats[0].tolist(),
        "last_close": float(grid["close"][n]), "last_bar_time": grid["times"][n],
        "log_sigma_min": 0.5 * (logv + math.log(f_target)),
    }


# ═════════════════════════════════════════════════════════════════════════════
#  HTTP + Kalshi API
# ═════════════════════════════════════════════════════════════════════════════

_tls = threading.local()


def _session() -> requests.Session:
    s = getattr(_tls, "session", None)
    if s is None:
        s = requests.Session()
        _tls.session = s
    return s


_private_key = None


def _load_private_key():
    global _private_key
    if _private_key is None:
        if not KALSHI_KEY_ID or KALSHI_KEY_PATH is None:
            raise RuntimeError("KALSHI_API_KEY_ID / KALSHI_PRIVATE_KEY_PATH not set — "
                               "authenticated Kalshi calls are unavailable.")
        _private_key = serialization.load_pem_private_key(KALSHI_KEY_PATH.read_bytes(),
                                                          password=None)
    return _private_key


def _sign(method: str, path: str) -> dict:
    key   = _load_private_key()
    ts_ms = str(int(time.time() * 1000))
    msg   = f"{ts_ms}{method.upper()}{path.split('?')[0]}".encode()
    if isinstance(key, ed25519.Ed25519PrivateKey):
        sig = key.sign(msg)
    else:
        sig = key.sign(msg, padding.PSS(mgf=padding.MGF1(hashes.SHA256()),
                                        salt_length=padding.PSS.DIGEST_LENGTH),
                       hashes.SHA256())
    return {"KALSHI-ACCESS-KEY": KALSHI_KEY_ID,
            "KALSHI-ACCESS-SIGNATURE": base64.b64encode(sig).decode(),
            "KALSHI-ACCESS-TIMESTAMP": ts_ms}


def kalshi_request(method: str, endpoint: str, params: dict | None = None,
                   body: dict | None = None, auth: bool = False,
                   retries: int | None = None, timeout: float = HTTP_TIMEOUT) -> dict:
    """
    One Kalshi REST call. GETs retry on 429/5xx/network errors; POSTs never retry
    (an order write must not be repeated blindly). Raises requests.HTTPError.
    """
    url  = f"{KALSHI_BASE_URL}/{endpoint.lstrip('/')}"
    path = urlparse(url).path
    if retries is None:
        retries = 2 if method.upper() == "GET" else 0
    for attempt in range(retries + 1):
        hdrs = _sign(method, path) if auth else {}
        if body is not None:
            hdrs["Content-Type"] = "application/json"
        try:
            resp = _session().request(method, url, headers=hdrs, params=params,
                                      json=body, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            if attempt < retries:
                time.sleep(0.5 * 2 ** attempt)
                continue
            raise
        if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries:
            time.sleep(0.5 * 2 ** attempt + (1.0 if resp.status_code == 429 else 0.0))
            continue
        resp.raise_for_status()
        return resp.json() if resp.content else {}
    raise RuntimeError("unreachable")


def kalshi_get(endpoint: str, params: dict | None = None, auth: bool = False,
               retries: int = 2) -> dict:
    return kalshi_request("GET", endpoint, params=params, auth=auth, retries=retries)


def kalshi_post(endpoint: str, body: dict) -> dict:
    return kalshi_request("POST", endpoint, body=body, auth=True, retries=0)


def parse_price(*values) -> float | None:
    """First usable price among dollar strings ("0.5600") or legacy cents (56)."""
    for v in values:
        x = _to_float(v)
        if x is None:
            continue
        if x > 1.0:
            x /= 100.0
        if 0.0 < x < 1.0:
            return x
    return None


def market_quote(m: dict) -> tuple[float | None, float | None, float, float]:
    bid = parse_price(m.get("yes_bid_dollars"), m.get("yes_bid"))
    ask = parse_price(m.get("yes_ask_dollars"), m.get("yes_ask"))
    bid_sz = _to_float(m.get("yes_bid_size_fp")) or 0.0
    ask_sz = _to_float(m.get("yes_ask_size_fp")) or 0.0
    return bid, ask, bid_sz, ask_sz


def market_exchange_index(m: dict) -> int:
    v = m.get("exchange_index")
    try:
        return int(v) if v is not None and int(v) >= 0 else DEFAULT_EXCHANGE_INDEX
    except (TypeError, ValueError):
        return DEFAULT_EXCHANGE_INDEX


def market_close_time(m: dict) -> datetime | None:
    return parse_time(m.get("close_time") or m.get("expected_expiration_time")
                      or m.get("expiration_time"))


def extract_strike(m: dict) -> float | None:
    """floor_strike only. A mis-parsed strike is the most expensive bug possible, so no guessing."""
    k = _to_float(m.get("floor_strike"))
    return k if k is not None and k > 1000 else None


def fetch_market(ticker: str) -> dict:
    data = kalshi_get(f"/markets/{ticker}")
    return data.get("market", data)


def fetch_quote(ticker: str) -> tuple[float | None, float | None]:
    bid, ask, _, _ = market_quote(fetch_market(ticker))
    return bid, ask


def quote_problem(yes_bid: float | None, yes_ask: float | None) -> str | None:
    if yes_bid is None or yes_ask is None:
        return "Missing YES bid/ask."
    if yes_bid >= yes_ask:
        return f"Crossed market: bid={yes_bid:.4f} >= ask={yes_ask:.4f}."
    if yes_bid < MIN_QUOTE_PRICE or yes_ask > MAX_QUOTE_PRICE:
        return f"Quote outside [{MIN_QUOTE_PRICE}, {MAX_QUOTE_PRICE}]: bid={yes_bid:.4f} ask={yes_ask:.4f}."
    return None


def get_current_market(now: datetime) -> dict | None:
    """The open KXBTC15M market whose close is the next quarter-hour boundary."""
    data    = kalshi_get("/markets", {"series_ticker": KALSHI_SERIES, "status": "open",
                                      "limit": 100})
    boundary = (now.replace(minute=(now.minute // 15) * 15, second=0, microsecond=0)
                + timedelta(minutes=15))
    best, best_diff = None, float("inf")
    for m in data.get("markets", []) or []:
        close = market_close_time(m)
        if close is None or close <= now:
            continue
        diff = abs((close - boundary).total_seconds())
        if diff < best_diff:
            best, best_diff = m, diff
    if best is None or best_diff > MAX_BOUNDARY_DIFF_SECONDS:
        print(f"  MARKET: no open market within {MAX_BOUNDARY_DIFF_SECONDS}s of {boundary:%H:%M} UTC")
        return None
    return best


def price_step(market: dict | None, price: float) -> float:
    for rng in (market or {}).get("price_ranges") or []:
        lo, hi = _to_float(rng.get("start")), _to_float(rng.get("end"))
        step = _to_float(rng.get("step"))
        if None not in (lo, hi, step) and step > 0 and lo - 1e-9 <= price <= hi + 1e-9:
            return step
    return 0.01


def snap_price(price: float, step: float, direction: str) -> float:
    k = price / step
    k = math.floor(k + 1e-9) if direction == "down" else math.ceil(k - 1e-9)
    return round(k * step, 4)


# ── Fees and sizing ───────────────────────────────────────────────────────────

def taker_fee_rate(price: float) -> float:
    """Per-contract taker fee before rounding: 0.07 × P × (1 − P)."""
    return TAKER_FEE_RATE * price * (1.0 - price)


def kalshi_taker_fee(n_contracts: int, price: float) -> float:
    """Total taker fee for an order, rounded up to the cent (conservative estimate)."""
    raw = TAKER_FEE_RATE * n_contracts * price * (1.0 - price)
    return math.ceil(round(raw * 100, 6)) / 100


def kelly_contracts(prob_yes: float, price: float, bankroll: float,
                    available_cash: float, direction: str) -> tuple[int, float]:
    """
    Fee-aware fractional Kelly for a $1 binary.
        buy : win = 1 − price − fee        loss = price + fee           p_win = p
        sell: win = price − fee            loss = 1 − price + fee       p_win = 1 − p
        f*  = (p_win·win − p_lose·loss) / win      (fraction of bankroll put at risk)
    Returns (contracts, dollar_allocation) with allocation = n × cost (fees excluded).
    """
    price = min(max(price, 0.0001), 0.9999)
    fee   = taker_fee_rate(price)
    if direction == "buy":
        p_win, win, loss, cost = prob_yes, 1.0 - price - fee, price + fee, price
        cap = MAX_POSITION_FRACTION_BUY
    elif direction == "sell":
        p_win, win, loss, cost = 1.0 - prob_yes, price - fee, 1.0 - price + fee, 1.0 - price
        cap = MAX_POSITION_FRACTION_SELL
    else:
        raise ValueError(f"direction must be 'buy' or 'sell', got {direction!r}")
    if win <= 0 or loss <= 0:
        return 0, 0.0

    f_star = (p_win * win - (1.0 - p_win) * loss) / win
    f_used = min(max(f_star, 0.0) * KELLY_FRACTION, cap)
    cash   = max(available_cash, 0.0)
    n = int(min(f_used * max(bankroll, 0.0), cash) / loss)
    n = min(n, MAX_CONTRACTS_PER_ORDER, int(cash / (cost + fee)))
    while n > 0 and n * cost + kalshi_taker_fee(n, price) > cash + 1e-9:
        n -= 1                     # total fee rounds up to the cent; never exceed cash
    return n, n * cost


def evaluate_edges(prob: float, bid: float, ask: float, market: dict | None = None) -> dict:
    """Net edges at the IOC limit prices (worst fill), fees included."""
    limit_buy  = snap_price(min(ask + SLIPPAGE, 0.99), price_step(market, ask), "down")
    limit_sell = snap_price(max(bid - SLIPPAGE, 0.01), price_step(market, bid), "up")
    net_buy  = prob - limit_buy - taker_fee_rate(limit_buy)
    net_sell = limit_sell - prob - taker_fee_rate(limit_sell)
    return {"raw_buy": prob - ask, "raw_sell": bid - prob,
            "net_buy": net_buy, "net_sell": net_sell,
            "limit_buy": limit_buy, "limit_sell": limit_sell}


def compute_edges(prob: float, yes_bid: float, yes_ask: float,
                  market: dict | None = None) -> tuple[float, float, float, float]:
    """(raw_buy, net_buy, raw_sell, net_sell) — kept for scripts that used the old API."""
    e = evaluate_edges(prob, yes_bid, yes_ask, market)
    return e["raw_buy"], e["net_buy"], e["raw_sell"], e["net_sell"]


# ═════════════════════════════════════════════════════════════════════════════
#  Price data (Coinbase — the same source calibration.py fits on)
# ═════════════════════════════════════════════════════════════════════════════

def fetch_coinbase_candles(start: datetime, end: datetime, pause: float = 0.0) -> pd.DataFrame:
    """1-min BTC-USD candles in [start, end) (UTC bar-start index). ≤300 candles per call."""
    rows: list = []
    cur = start
    step = timedelta(minutes=299)
    while cur < end:
        nxt = min(cur + step, end)
        for attempt in range(5):
            try:
                r = _session().get(f"{COINBASE_BASE}/products/BTC-USD/candles",
                                   params={"granularity": 60, "start": cur.isoformat(),
                                           "end": nxt.isoformat()},
                                   timeout=HTTP_TIMEOUT)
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
        cur = nxt
        if pause:
            time.sleep(pause)
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"],
                            index=pd.DatetimeIndex([], tz="UTC"))
    df = pd.DataFrame(rows, columns=["time", "Low", "High", "Open", "Close", "Volume"])
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.drop_duplicates("time", keep="last").set_index("time").sort_index()
    df = df[(df.index >= pd.Timestamp(start)) & (df.index < pd.Timestamp(end))]
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)


class CandleStore:
    """Rolling store of complete 1-min candles; full reload rarely, small top-ups each cycle."""

    def __init__(self, minutes: int = HISTORY_MINUTES + 30):
        self.minutes = minutes
        self.df: pd.DataFrame | None = None
        self.full_at: datetime | None = None
        self._lock = threading.Lock()

    def update(self, now: datetime | None = None) -> pd.DataFrame:
        with self._lock:
            now = now or utcnow()
            cur = pd.Timestamp(now).floor("min")
            stale = (self.df is None or self.df.empty or self.full_at is None
                     or (now - self.full_at) > timedelta(hours=6)
                     or (cur - self.df.index[-1]) > pd.Timedelta(minutes=30))
            if stale:
                df = fetch_coinbase_candles((cur - pd.Timedelta(minutes=self.minutes)).to_pydatetime(),
                                            cur.to_pydatetime())
                self.full_at = now
            else:
                recent = fetch_coinbase_candles((cur - pd.Timedelta(minutes=20)).to_pydatetime(),
                                                cur.to_pydatetime())
                df = pd.concat([self.df[~self.df.index.isin(recent.index)], recent]).sort_index()
            df = df[(df.index < cur) & (df.index >= cur - pd.Timedelta(minutes=self.minutes))]
            if df.empty:
                raise RuntimeError("Coinbase returned no candles.")
            self.df = df
            return df


_CANDLES = CandleStore()


def fetch_coinbase_spot() -> tuple[float | None, str]:
    try:
        r = _session().get(f"{COINBASE_BASE}/products/BTC-USD/ticker", timeout=5)
        r.raise_for_status()
        d = r.json()
        bid, ask = _to_float(d.get("bid")) or 0.0, _to_float(d.get("ask")) or 0.0
        if bid <= 0 or ask <= 0 or ask < bid:
            return None, f"invalid Coinbase ticker {d}"
        t = parse_time(d.get("time"))
        if t is not None and (utcnow() - t).total_seconds() > MAX_SPOT_AGE_SECONDS:
            return None, f"Coinbase ticker {(utcnow() - t).total_seconds():.0f}s old"
        return 0.5 * (bid + ask), "ok"
    except Exception as e:
        return None, f"Coinbase ticker failed: {e}"


def _kraken_mid() -> float | None:
    try:
        r = requests.get("https://api.kraken.com/0/public/Ticker", params={"pair": "XBTUSD"},
                         timeout=4)
        res = (r.json().get("result") or {})
        t = next(iter(res.values()))
        return 0.5 * (float(t["a"][0]) + float(t["b"][0]))
    except Exception:
        return None


def _bitstamp_mid() -> float | None:
    try:
        d = requests.get("https://www.bitstamp.net/api/v2/ticker/btcusd/", timeout=4).json()
        return 0.5 * (float(d["bid"]) + float(d["ask"]))
    except Exception:
        return None


def get_spot(candles: pd.DataFrame) -> tuple[float | None, dict]:
    """
    Coinbase mid (the source the model was fitted on), sanity-checked against the
    last 1-min close and, if reachable, against Kraken/Bitstamp. Never substitutes
    another venue's price — that would break the calibration's basis assumptions.
    """
    info: dict = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_cb = ex.submit(fetch_coinbase_spot)
        f_kr = ex.submit(_kraken_mid) if CROSS_CHECK_VENUES else None
        f_bs = ex.submit(_bitstamp_mid) if CROSS_CHECK_VENUES else None
        spot, status = f_cb.result()
        refs = [x for x in ((f_kr.result() if f_kr else None),
                            (f_bs.result() if f_bs else None)) if x]
    if spot is None:
        info["problem"] = status
        return None, info
    last_close = float(candles["Close"].iloc[-1])
    if abs(math.log(spot / last_close)) > MAX_SPOT_VS_CANDLE:
        info["problem"] = f"spot {spot:.2f} vs last 1-min close {last_close:.2f} — bad data"
    if refs:
        ref = float(np.median(refs))
        dev = abs(math.log(spot / ref)) * 1e4
        info.update(venue_ref=ref, venue_dev_bps=dev)
        if dev > MAX_VENUE_DEV_BPS:
            info["problem"] = (f"Coinbase {spot:.2f} is {dev:.1f} bps from other venues "
                               f"({ref:.2f}) — dislocated, not trading")
    return spot, info


# ═════════════════════════════════════════════════════════════════════════════
#  Signal
# ═════════════════════════════════════════════════════════════════════════════

def get_signal(bankroll: float, available_cash: float, allow_unfitted: bool = False) -> dict:
    """
    Build one trading decision for the current KXBTC15M window.
    Every return (PASS or trade) carries all context gathered so far, so the executor
    can log the model's output even when it doesn't trade.
    """
    calib = load_calibration()
    now   = utcnow()
    ctx: dict = {"now": now, "calibration_version": calib["version"],
                 "calibration_fitted": calib["fitted"]}

    def _pass(reason: str) -> dict:
        return {**ctx, "decision": "PASS", "reason": reason}

    # 1. Market identity
    market = get_current_market(now)
    if market is None:
        return _pass("No suitable market found.")
    ctx["ticker"] = market["ticker"]
    ctx["exchange_index"] = market_exchange_index(market)
    strike = extract_strike(market)
    if strike is None:
        return _pass("Market has no usable floor_strike.")
    if market.get("strike_type") not in ACCEPTED_STRIKE_TYPES:
        return _pass(f"Unexpected strike_type {market.get('strike_type')!r}.")
    close_time = market_close_time(market)
    if close_time is None:
        return _pass("Invalid market timing.")
    window_start = close_time - timedelta(minutes=WINDOW_MINUTES)
    ctx.update(strike=strike, close_time=close_time, window_start=window_start)

    pre_bid, pre_ask, _, _ = market_quote(market)
    problem = quote_problem(pre_bid, pre_ask)
    if problem:
        return _pass(problem)

    # 2. Price data
    candles  = _CANDLES.update()
    bar_age  = (utcnow() - candles.index[-1].to_pydatetime()).total_seconds() / 60 - 1.0
    if bar_age > MAX_CANDLE_AGE_MINUTES:
        return _pass(f"Coinbase candles stale (last complete bar ended {bar_age:.1f} min ago).")
    spot, spot_info = get_spot(candles)
    ctx.update(venue_dev_bps=spot_info.get("venue_dev_bps"))
    if spot is None or spot_info.get("problem"):
        return _pass(f"Spot problem: {spot_info.get('problem')}")

    now = utcnow()                                   # authoritative time, after slow I/O
    ctx["now"] = now
    tau    = (close_time - now).total_seconds() / 60
    minute = (now - window_start).total_seconds() / 60
    ctx.update(origin_price=spot, minutes_to_close=tau, minute_in_window=minute)
    if tau < MIN_MINUTES_TO_CLOSE:
        return _pass(f"{tau:.1f} min to close (min {MIN_MINUTES_TO_CLOSE}).")
    if tau > MAX_MINUTES_TO_CLOSE:
        return _pass(f"{tau:.1f} min to close — wrong contract?")
    if not (min(ENTRY_MINUTES) - 0.5 <= minute < max(ENTRY_MINUTES) + 1):
        return _pass(f"Minute {minute:.1f} of window is outside the calibrated entry range.")

    # 3. Model
    feat = compute_live_features(candles, window_start, calib)
    if not feat["features_ok"]:
        return _pass("Not enough clean 1-min history for the volatility features.")
    b_open = float(open_basis(strike, feat["open_avg"]))
    p_arr, var, _ = model_components(math.log(spot / strike), b_open, feat["logv"],
                                     feat["f_target"], tau, calib)
    p_model = float(p_arr)
    bucket = vol_bucket(feat["log_sigma_min"], calib)
    ctx.update(model_prob=p_model, b_open_bps=b_open * 1e4, sigma_window=math.sqrt(float(var)),
               logv=feat["logv"], vol_bucket=bucket)
    print(f"  MODEL: S={spot:.2f} K={strike:.2f} τ={tau:.2f}m  b_open={b_open*1e4:+.2f}bp  "
          f"σ_win={math.sqrt(float(var))*1e4:.1f}bp  p_model={p_model:.4f}  ({bucket})")

    # 4. Fresh quote (fetched last so it's as current as possible)
    fresh = fetch_market(ctx["ticker"])
    yes_bid, yes_ask, bid_sz, ask_sz = market_quote(fresh)
    ctx.update(yes_bid=yes_bid, yes_ask=yes_ask, bid_size=bid_sz, ask_size=ask_sz)
    problem = quote_problem(yes_bid, yes_ask)
    if problem:
        return _pass(problem)
    mid  = 0.5 * (yes_bid + yes_ask)
    prob = float(blend_prob(p_model, mid, calib))
    ctx.update(market_mid=mid, prob=prob)

    # 5. Edges
    e = evaluate_edges(prob, yes_bid, yes_ask, fresh)
    ctx.update(net_buy=e["net_buy"], net_sell=e["net_sell"])
    print(f"  EDGE: p={prob:.4f} mid={mid:.4f}  net_buy={e['net_buy']:+.4f}@{e['limit_buy']:.2f}  "
          f"net_sell={e['net_sell']:+.4f}@{e['limit_sell']:.2f}")

    block = calibration_block_reason(calib)
    if block and not allow_unfitted:
        return _pass(block)

    spread = yes_ask - yes_bid
    buy_ok  = e["net_buy"] >= MIN_NET_EDGE_BUY and spread <= MAX_SPREAD_BUY
    sell_ok = (e["net_sell"] >= MIN_NET_EDGE_SELL and yes_bid >= SELL_MIN_BID
               and spread <= SELL_MAX_SPREAD)
    if buy_ok and (not sell_ok or e["net_buy"] >= e["net_sell"]):
        direction, dir_key, price = "BUY YES", "buy", e["limit_buy"]
        net_edge, raw_edge, min_edge = e["net_buy"], e["raw_buy"], MIN_NET_EDGE_BUY
    elif sell_ok:
        direction, dir_key, price = "SELL YES", "sell", e["limit_sell"]
        net_edge, raw_edge, min_edge = e["net_sell"], e["raw_sell"], MIN_NET_EDGE_SELL
    else:
        why = []
        if e["net_buy"] >= MIN_NET_EDGE_BUY:
            why.append(f"buy blocked: spread {spread:.2f}")
        if e["net_sell"] >= MIN_NET_EDGE_SELL:
            why.append("sell blocked: bid/spread guard")
        return _pass(f"No edge: buy {e['net_buy']:+.2%} (need {MIN_NET_EDGE_BUY:.0%}), "
                     f"sell {e['net_sell']:+.2%} (need {MIN_NET_EDGE_SELL:.0%})"
                     + (f" [{'; '.join(why)}]" if why else "") + ".")

    # 6. Sizing
    n, allocation = kelly_contracts(prob, price, bankroll, available_cash, dir_key)
    if n == 0:
        return _pass("Kelly allocation rounds to 0 contracts.")
    total_fee = kalshi_taker_fee(n, price)
    exact_edge = (prob - price if dir_key == "buy" else price - prob) - total_fee / n
    if exact_edge < min_edge:
        return _pass(f"Edge {exact_edge:+.2%} after exact fee rounding is below {min_edge:.0%}.")

    return {
        **ctx,
        "decision":                direction,
        "direction_key":           dir_key,
        "trade_price":             price,
        "raw_edge":                raw_edge,
        "net_edge":                exact_edge,
        "n_contracts":             n,
        "dollar_allocation":       allocation,
        "total_fee":               total_fee,
        "net_cost":                allocation + total_fee,
        "signal_max_age_seconds":  SIGNAL_MAX_AGE_SECONDS,
        "min_acceptable_net_edge": min_edge,
        "market":                  fresh,
        "reason":                  "Signal qualifies.",
    }