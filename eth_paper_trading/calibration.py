"""
calibration.py

Fits the model's calibration constants from history and writes them to
calibration_params.json, which edge.py hot-loads (a running live_trading.py
picks up the new file on its next signal — no restart).

What it fits (on a temporal TRAIN split, scored on a later TEST split):
    bucket_edges_raw     20/40/60/80th percentiles of sigma_seas → 5 vol regimes
    hourly_vol_mult      per-hour (UTC 0-23) seasonality multiplier on sigma_raw
    vol_scale_by_bucket  per-regime multiplier on sigma_seas minimising log-loss
    platt_by_vol         per-regime 3-param Platt on top of that:
                           [slope, mom_coef, intercept]
                           - slope: stretches/compresses the logit of raw_prob
                           - mom_coef: weight on the momentum feature
                           - intercept: global bias
    platt_global         same fit on all regimes (fallback)
    t_dof                Student-t degrees of freedom (fitted, not fixed at 5)

Fitting order:
    1. t_dof         — changes the shape of the raw CDF; fit first
    2. hourly_mult   — adjusts sigma_raw for time-of-day before bucketing
    3. vol_scale     — per-bucket amplitude correction on sigma_seas
    4. Platt (3-param) — residual calibration + momentum signal

Data:
    Features : Coinbase BTC-USD 1-minute candles (public API, cached per day
               under data_cache/coinbase_1m/), or your own file via --bars-csv.
    Labels   : --labels kalshi     real settled KXBTC15M markets (default)
               --labels synthetic  strike = BTC open at window start,
                                   YES = BTC close at window end > strike.

    Every market produces one sample per live entry minute (2..12), built the
    way edge.py sees it at that moment in live.

Usage:
    python calibration.py --days 90
    python calibration.py --days 90 --write
    python calibration.py --start 2026-06-01 --end 2026-09-01
    python calibration.py --bars-csv btc_1m.csv --labels synthetic --write
    python calibration.py --days 120 --walk-forward --write

Caveats:
    • Coinbase is not the CF Benchmarks index Kalshi settles on.
    • 11 samples per market are strongly correlated; effective n ≈ n_markets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import edge  # noqa: E402
from edge import (  # noqa: E402
    CALIBRATION_FILE, KALSHI_SERIES, TOTAL_MINUTES, VOL_BUCKET_LABELS,
    VOL_LONG_BARS, compute_vol_components, kalshi_get, parse_time,
    resample_to_15m, validate_calibration,
)

# ── Config ────────────────────────────────────────────────────────────────────

CACHE_DIR      = ROOT / "data_cache" / "coinbase_1m"
HISTORY_DIR    = ROOT / "calibration_history"
CANDIDATE_FILE = ROOT / "calibration_candidate.json"

COINBASE_CANDLES_URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"

ENTRY_MINUTES       = list(range(2, 13))
DECISION_LAG_MIN    = 0.1
MIN_BUCKET_SAMPLES  = 500
MIN_TOTAL_SAMPLES   = 2000
BUCKET_QUANTILES    = [0.2, 0.4, 0.6, 0.8]
SCALE_BOUNDS        = (0.3, 3.0)
PLATT_SLOPE_BOUNDS  = (0.1, 5.0)
PLATT_INTER_BOUNDS  = (-2.0, 2.0)
PLATT_MOM_BOUNDS    = (-5.0, 5.0)
T_DOF_BOUNDS        = (2.0, 50.0)
EPS                 = 1e-6

# Smoothing strength for hourly seasonality (higher = smoother, more regularised).
# Expressed as the number of "pseudo-observations" added per hour.
HOURLY_SMOOTH_WEIGHT = 50.0


# ── Data: BTC 1-minute bars ───────────────────────────────────────────────────

def _fetch_coinbase_range(start: datetime, end: datetime) -> pd.DataFrame:
    rows: list = []
    cur  = start
    step = timedelta(minutes=299)
    while cur < end:
        nxt = min(cur + step, end)
        for attempt in range(5):
            try:
                r = requests.get(
                    COINBASE_CANDLES_URL,
                    params={"granularity": 60, "start": cur.isoformat(), "end": nxt.isoformat()},
                    timeout=20,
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
        cur = nxt
        time.sleep(0.12)

    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame(rows, columns=["time", "Low", "High", "Open", "Close", "Volume"])
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.drop_duplicates("time").set_index("time").sort_index()
    df = df[(df.index >= start) & (df.index < end)]
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def load_coinbase_1m(start: datetime, end: datetime, refresh: bool = False) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    today  = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    day    = start.replace(hour=0, minute=0, second=0, microsecond=0)
    frames = []
    while day < end:
        nxt  = day + timedelta(days=1)
        path = CACHE_DIR / f"{day:%Y-%m-%d}.csv"
        if path.exists() and not refresh and day < today:
            df = pd.read_csv(path, index_col=0)
            df.index = pd.to_datetime(df.index, utc=True)
        else:
            print(f"  COINBASE: fetching {day:%Y-%m-%d} ...")
            df = _fetch_coinbase_range(day, min(nxt, datetime.now(timezone.utc)))
            if day < today and len(df) > 0:
                df.to_csv(path)
        frames.append(df)
        day = nxt

    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[(df.index >= start) & (df.index < end)]


def load_bars_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    cols = {c.lower(): c for c in df.columns}
    out  = pd.DataFrame(index=df.index)
    for name in ("Open", "High", "Low", "Close"):
        if name.lower() not in cols:
            raise ValueError(f"{path} is missing a '{name}' column")
        out[name] = df[cols[name.lower()]].astype(float)
    out["Volume"] = df[cols["volume"]].astype(float) if "volume" in cols else 0.0
    return out.sort_index()


# ── Data: market windows + labels ─────────────────────────────────────────────

def fetch_kalshi_settled(start: datetime, end: datetime) -> pd.DataFrame:
    rows, cursor, pages = [], None, 0
    while True:
        params = {
            "series_ticker": KALSHI_SERIES,
            "status":        "settled",
            "min_close_ts":  int(start.timestamp()),
            "max_close_ts":  int(end.timestamp()),
            "limit":         1000,
        }
        if cursor:
            params["cursor"] = cursor
        data    = kalshi_get("/markets", params)
        markets = data.get("markets", []) or []
        pages  += 1
        for m in markets:
            result = (m.get("result") or "").lower()
            close  = parse_time(m.get("close_time") or m.get("expiration_time"))
            strike = m.get("floor_strike")
            if result not in ("yes", "no") or close is None or strike is None:
                continue
            ws = close - timedelta(minutes=15)
            if ws.minute % 15 or ws.second:
                continue
            rows.append({"ticker": m.get("ticker", ""), "window_start": ws,
                         "strike": float(strike), "yes": int(result == "yes")})
        cursor = data.get("cursor")
        if not cursor or not markets:
            break
        time.sleep(0.1)

    print(f"  KALSHI: {len(rows)} settled markets across {pages} page(s)")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["window_start"] = pd.to_datetime(df["window_start"], utc=True)
    return df.drop_duplicates("window_start").sort_values("window_start").reset_index(drop=True)


def synthetic_windows(bars: pd.DataFrame, start: datetime, end: datetime) -> pd.DataFrame:
    first = pd.Timestamp(start).ceil("15min")
    last  = pd.Timestamp(end) - pd.Timedelta(minutes=15)
    ws    = pd.date_range(first, last, freq="15min", tz="UTC")
    opens  = bars["Open"].reindex(ws).values
    closes = bars["Close"].reindex(ws + pd.Timedelta(minutes=14)).values
    df = pd.DataFrame({"window_start": ws, "strike": opens,
                       "yes": (closes > opens).astype(int), "_close": closes})
    df = df.dropna().drop(columns="_close").reset_index(drop=True)
    print(f"  SYNTHETIC: {len(df)} windows")
    return df


# ── Sample construction ────────────────────────────────────────────────────────

def build_samples(bars: pd.DataFrame, windows: pd.DataFrame,
                  entry_minutes: list[int] = ENTRY_MINUTES) -> pd.DataFrame:
    grid  = pd.date_range(bars.index[0].floor("min"), bars.index[-1].floor("min"),
                          freq="1min", tz="UTC")
    b     = bars.reindex(grid)
    o, h, l, c = (b[k].values for k in ("Open", "High", "Low", "Close"))
    valid = ~(np.isnan(o) | np.isnan(h) | np.isnan(l) | np.isnan(c))

    df15 = resample_to_15m(bars)
    t15  = df15.index
    O15, H15, L15, C15 = (df15[k].values for k in ("Open", "High", "Low", "Close"))

    bar15    = pd.Timedelta(minutes=15)
    max_m    = max(entry_minutes)
    records  = []
    skipped  = 0

    for row in windows.itertuples(index=False):
        W = pd.Timestamp(row.window_start)
        k = int(t15.searchsorted(W))
        if (k < VOL_LONG_BARS
                or t15[k - 1] != W - bar15
                or t15[k - VOL_LONG_BARS] != W - VOL_LONG_BARS * bar15):
            skipped += 1
            continue
        i0 = int((W - grid[0]) / pd.Timedelta(minutes=1))
        if i0 < 0 or i0 + max_m > len(grid):
            skipped += 1
            continue

        hs = slice(k - VOL_LONG_BARS, k)
        ho, hh, hl, hc = O15[hs], H15[hs], L15[hs], C15[hs]

        # Window open: first 1-min open of the 15-min window.
        window_open = float(o[i0]) if not np.isnan(o[i0]) else None

        for m in entry_minutes:
            seg = slice(i0, i0 + m)
            if not valid[seg].all():
                continue
            spot = c[i0 + m - 1]
            comps = compute_vol_components(
                np.append(ho, o[i0]),
                np.append(hh, np.max(h[seg])),
                np.append(hl, np.min(l[seg])),
                np.append(hc, spot),
            )
            # Hour of the window start for seasonality lookup.
            hour_utc = int(W.hour)
            # Raw momentum (unnormalised — we normalise by sigma_eff in predict_probs).
            raw_momentum = (math.log(spot / window_open)
                            if window_open and window_open > 0 else 0.0)

            records.append((
                W, m, float(row.strike), float(spot),
                TOTAL_MINUTES - m - DECISION_LAG_MIN,
                comps["sigma_raw"], comps["sigma_unc"],
                int(row.yes), hour_utc, raw_momentum,
                window_open if window_open else spot,
            ))

    out = pd.DataFrame(records, columns=[
        "window_start", "minute", "strike", "spot", "t_minutes",
        "sigma_raw", "sigma_unc", "yes", "hour_utc", "raw_momentum", "window_open",
    ])
    print(f"  SAMPLES: {len(out)} from {out['window_start'].nunique() if len(out) else 0} "
          f"markets ({skipped} markets skipped for missing history)")
    return out


# ── Vol with seasonality applied ──────────────────────────────────────────────

def apply_seasonality(sigma_raw: np.ndarray, hour_utc: np.ndarray,
                      hourly_mult: list[float]) -> np.ndarray:
    mult = np.array(hourly_mult, dtype=float)
    return sigma_raw * mult[hour_utc % 24]


# ── Vectorised model ───────────────────────────────────────────────────────────

def raw_probs(S, K, T, sigma_raw, scale, t_dof=5.0) -> np.ndarray:
    time_scale = np.sqrt(np.maximum(T, 1.0) / TOTAL_MINUTES)
    d2 = np.log(S / K) / (sigma_raw * scale * time_scale)
    return np.clip(student_t.cdf(d2, df=t_dof), EPS, 1 - EPS)


def momentum_feature(spot, window_open, sigma_raw, scale, T) -> np.ndarray:
    """Normalised in-window momentum: log(S/open) / sigma_eff."""
    time_scale = np.sqrt(np.maximum(T, 1.0) / TOTAL_MINUTES)
    sigma_eff  = sigma_raw * scale * time_scale
    with np.errstate(divide="ignore", invalid="ignore"):
        mom = np.log(np.where(window_open > 0, spot / window_open, 1.0)) / np.where(sigma_eff > 0, sigma_eff, 1.0)
    return np.clip(mom, -5.0, 5.0)


def bucket_index(sigma_seas, edges) -> np.ndarray:
    return np.searchsorted(np.asarray(edges), sigma_seas, side="right")


def predict_probs(s: pd.DataFrame, params: dict) -> np.ndarray:
    hourly_mult = params.get("hourly_vol_mult", [1.0] * 24)
    t_dof       = float(params.get("t_dof", 5.0))

    sigma_seas = apply_seasonality(
        s["sigma_raw"].values,
        s["hour_utc"].values.astype(int),
        hourly_mult,
    )
    idx = bucket_index(sigma_seas, params["bucket_edges_raw"])
    out = np.empty(len(s))

    for i, label in enumerate(VOL_BUCKET_LABELS):
        mask = idx == i
        if not mask.any():
            continue
        scale = params["vol_scale_by_bucket"][label]
        rp = raw_probs(
            s["spot"].values[mask], s["strike"].values[mask],
            s["t_minutes"].values[mask], sigma_seas[mask],
            scale, t_dof=t_dof,
        )
        mom = momentum_feature(
            s["spot"].values[mask], s["window_open"].values[mask],
            sigma_seas[mask], scale, s["t_minutes"].values[mask],
        )
        entry = params["platt_by_vol"][label]
        # Support both legacy 2-element [slope, intercept] and new 3-element
        # [slope, mom_coef, intercept] — current params on disk may be old format.
        if len(entry) == 2:
            slope, mom_coef, intercept = entry[0], 0.0, entry[1]
        else:
            slope, mom_coef, intercept = entry[0], entry[1], entry[2]
        out[mask] = np.clip(
            expit(slope * logit(rp) + mom_coef * mom + intercept),
            EPS, 1 - EPS,
        )
    return out


def consistency_check(s: pd.DataFrame, params: dict, n: int = 25) -> None:
    """Assert the vectorised path above equals edge.py's live functions."""
    sub = s.sample(min(n, len(s)), random_state=0)
    vec = predict_probs(sub, params)
    for (_, r), pv in zip(sub.iterrows(), vec):
        hourly_mult = params.get("hourly_vol_mult", [1.0] * 24)
        sigma_seas  = float(r.sigma_raw) * hourly_mult[int(r.hour_utc) % 24]
        bucket  = edge.assign_vol_bucket(sigma_seas, params)
        ts      = math.sqrt(max(r.t_minutes, 1.0) / TOTAL_MINUTES)
        scale   = edge.get_vol_scale(bucket, params)
        sigma_eff = sigma_seas * scale * ts
        mom = (math.log(r.spot / r.window_open) / sigma_eff
               if r.window_open > 0 and sigma_eff > 0 else 0.0)
        mom = float(np.clip(mom, -5.0, 5.0))
        live, _ = edge.bs_binary_prob_15m(r.spot, r.strike, sigma_eff, bucket,
                                          momentum=mom, params=params)
        if abs(live - pv) > 1e-9:
            raise AssertionError(f"calibration/live mismatch: {pv} vs {live} on {dict(r)}")


# ── Metrics ───────────────────────────────────────────────────────────────────

def log_loss(y, p) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    return float(np.mean((p - y) ** 2))


def reliability(y, p, n_bins: int = 10) -> tuple[float, list[dict]]:
    bins  = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    table, ece = [], 0.0
    for i in range(n_bins):
        mask = bins == i
        if not mask.any():
            continue
        pred, real = float(p[mask].mean()), float(y[mask].mean())
        ece += mask.mean() * abs(pred - real)
        table.append({"bin": f"{i / n_bins:.1f}-{(i + 1) / n_bins:.1f}",
                      "n": int(mask.sum()), "pred": round(pred, 4), "real": round(real, 4)})
    return float(ece), table


def score(s: pd.DataFrame, params: dict) -> dict:
    p = predict_probs(s, params)
    y = s["yes"].values.astype(float)
    ece, _ = reliability(y, p)
    return {"log_loss": round(log_loss(y, p), 6), "brier": round(brier(y, p), 6),
            "ece": round(ece, 6), "n": int(len(s))}


# ── Fitting ───────────────────────────────────────────────────────────────────

def fit_t_dof(s: pd.DataFrame) -> float:
    """
    Fit the Student-t degrees-of-freedom parameter globally on the training set.
    Uses a neutral scale (1.0) and no Platt correction so the shape of the
    distribution tail is fitted cleanly before the other params are estimated.
    """
    S, K, T, sig, y = (s[c].values for c in ("spot", "strike", "t_minutes", "sigma_raw", "yes"))
    hourly_mult = [1.0] * 24   # neutral during dof fitting

    sigma_seas = apply_seasonality(sig, s["hour_utc"].values.astype(int), hourly_mult)

    def _loss(dof: float) -> float:
        time_scale = np.sqrt(np.maximum(T, 1.0) / TOTAL_MINUTES)
        d2 = np.log(S / K) / np.maximum(sigma_seas * time_scale, 1e-8)
        p  = np.clip(student_t.cdf(d2, df=dof), EPS, 1 - EPS)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    res = minimize_scalar(_loss, bounds=T_DOF_BOUNDS, method="bounded",
                          options={"xatol": 0.01})
    return float(res.x)


def fit_hourly_mult(s: pd.DataFrame, t_dof: float) -> list[float]:
    """
    Fit a per-UTC-hour multiplicative adjustment to sigma_raw.

    Approach: for each hour h, the optimal multiplier minimises log-loss on
    samples from that hour. We regularise toward 1.0 by adding HOURLY_SMOOTH_WEIGHT
    pseudo-samples per hour, split 50/50 YES/NO at sigma_raw (i.e. they are
    perfectly ATM and contribute a symmetric signal that pulls mult → 1.0).

    Returns a list of 24 floats, normalised so their mean is 1.0 (so the overall
    vol level is not changed — only the intraday shape).
    """
    S, K, T, sig = (s[c].values for c in ("spot", "strike", "t_minutes", "sigma_raw"))
    y            = s["yes"].values.astype(float)
    hours        = s["hour_utc"].values.astype(int) % 24

    mults = []
    for h in range(24):
        mask = hours == h
        n    = mask.sum()

        # Build pseudo-samples (ATM, pull toward mult=1.0)
        pseudo_n   = int(HOURLY_SMOOTH_WEIGHT)
        pseudo_sig = np.full(pseudo_n, float(np.median(sig[mask])) if n > 0 else float(sig.mean()))
        pseudo_S   = pseudo_sig * 0 + 1.0      # S=K=1 → ATM
        pseudo_K   = pseudo_sig * 0 + 1.0
        pseudo_T   = np.full(pseudo_n, float(T.mean()))
        pseudo_y   = np.array([0.5] * pseudo_n)  # soft label: pull toward 50/50

        Sc   = np.concatenate([S[mask], pseudo_S])
        Kc   = np.concatenate([K[mask], pseudo_K])
        Tc   = np.concatenate([T[mask], pseudo_T])
        sigc = np.concatenate([sig[mask], pseudo_sig])
        yc   = np.concatenate([y[mask], pseudo_y])

        def _loss(m: float) -> float:
            sigma_seas = sigc * m
            time_scale = np.sqrt(np.maximum(Tc, 1.0) / TOTAL_MINUTES)
            d2 = np.log(Sc / Kc) / np.maximum(sigma_seas * time_scale, 1e-8)
            p  = np.clip(student_t.cdf(d2, df=t_dof), EPS, 1 - EPS)
            return float(-np.mean(yc * np.log(p) + (1 - yc) * np.log(1 - p)))

        res = minimize_scalar(_loss, bounds=(0.3, 3.0), method="bounded",
                              options={"xatol": 1e-3})
        mults.append(float(res.x))

    # Normalise so mean = 1.0 (preserve overall vol level)
    mean_m = float(np.mean(mults))
    if mean_m > 0:
        mults = [m / mean_m for m in mults]
    return mults


def fit_scale(s: pd.DataFrame, hourly_mult: list[float], t_dof: float) -> float:
    sigma_seas = apply_seasonality(
        s["sigma_raw"].values, s["hour_utc"].values.astype(int), hourly_mult)
    S, K, T, y = (s[c].values for c in ("spot", "strike", "t_minutes", "yes"))
    res = minimize_scalar(
        lambda k: log_loss(y, raw_probs(S, K, T, sigma_seas, k, t_dof=t_dof)),
        bounds=SCALE_BOUNDS, method="bounded", options={"xatol": 1e-4},
    )
    return float(res.x)


def fit_platt(s: pd.DataFrame, scale: float, hourly_mult: list[float],
              t_dof: float) -> tuple[float, float, float]:
    """
    3-parameter Platt: [slope, mom_coef, intercept].
    Features: logit(raw_prob), normalised_momentum.
    """
    sigma_seas = apply_seasonality(
        s["sigma_raw"].values, s["hour_utc"].values.astype(int), hourly_mult)
    rp  = raw_probs(s["spot"].values, s["strike"].values, s["t_minutes"].values,
                    sigma_seas, scale, t_dof=t_dof)
    mom = momentum_feature(s["spot"].values, s["window_open"].values,
                           sigma_seas, scale, s["t_minutes"].values)
    x_logit = logit(rp)
    y       = s["yes"].values.astype(float)

    def _loss(params):
        slope, mom_coef, intercept = params
        return log_loss(y, expit(slope * x_logit + mom_coef * mom + intercept))

    res = minimize(
        _loss,
        x0=[1.0, 0.0, 0.0],
        method="L-BFGS-B",
        bounds=[PLATT_SLOPE_BOUNDS, PLATT_MOM_BOUNDS, PLATT_INTER_BOUNDS],
    )
    return float(res.x[0]), float(res.x[1]), float(res.x[2])


def fit_calibration(train: pd.DataFrame) -> dict:
    print("\n  Step 1/4: fitting t_dof ...")
    t_dof = fit_t_dof(train)
    print(f"  FIT t_dof: {t_dof:.3f}")

    print("  Step 2/4: fitting hourly seasonality ...")
    hourly_mult = fit_hourly_mult(train, t_dof)
    print(f"  FIT hourly_mult: {[round(m, 4) for m in hourly_mult]}")

    # sigma_seas for bucket-edge computation
    sigma_seas_all = apply_seasonality(
        train["sigma_raw"].values, train["hour_utc"].values.astype(int), hourly_mult)
    edges = [float(q) for q in np.quantile(sigma_seas_all, BUCKET_QUANTILES)]
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise RuntimeError(f"degenerate vol distribution, bucket edges not increasing: {edges}")

    print("  Step 3/4: fitting vol scales ...")
    # global scale / platt (fallback)
    g_scale = fit_scale(train, hourly_mult, t_dof)
    g_platt = fit_platt(train, g_scale, hourly_mult, t_dof)
    print(f"  FIT global: scale={g_scale:.4f}  "
          f"platt=({g_platt[0]:.4f}, mom={g_platt[1]:+.4f}, {g_platt[2]:+.4f})")

    idx = bucket_index(sigma_seas_all, edges)
    scales, platts, counts, fallbacks = {}, {}, {}, []

    print("  Step 4/4: fitting per-bucket scales + Platt ...")
    for i, label in enumerate(VOL_BUCKET_LABELS):
        sub = train[idx == i]
        counts[label] = int(len(sub))
        if len(sub) < MIN_BUCKET_SAMPLES:
            scales[label] = g_scale
            platts[label] = list(g_platt)
            fallbacks.append(label)
            print(f"  FIT {label:<9}: n={len(sub):>6}  → too few, using global")
            continue
        sc = fit_scale(sub, hourly_mult, t_dof)
        pa = fit_platt(sub, sc, hourly_mult, t_dof)
        scales[label] = sc
        platts[label] = [pa[0], pa[1], pa[2]]
        print(f"  FIT {label:<9}: n={len(sub):>6}  scale={sc:.4f}  "
              f"platt=({pa[0]:.4f}, mom={pa[1]:+.4f}, {pa[2]:+.4f})")

    return {
        "bucket_edges_raw":    edges,
        "vol_scale_by_bucket": scales,
        "platt_by_vol":        platts,
        "platt_global":        list(g_platt),
        "global_vol_scale":    g_scale,
        "hourly_vol_mult":     hourly_mult,
        "t_dof":               t_dof,
        "bucket_counts_train": counts,
        "fallback_buckets":    fallbacks,
    }


# ── Walk-forward validation ────────────────────────────────────────────────────

def walk_forward_score(samples: pd.DataFrame, n_folds: int = 4) -> list[dict]:
    """
    Expanding-window walk-forward: fit on first k/(n_folds) markets,
    test on next 1/n_folds chunk.  Returns per-fold metrics.
    """
    uniq = np.sort(samples["window_start"].unique())
    fold_size = len(uniq) // n_folds
    results   = []

    for fold in range(1, n_folds):
        train_cut = uniq[fold * fold_size]
        test_cut  = uniq[min((fold + 1) * fold_size, len(uniq) - 1)]
        train = samples[samples["window_start"] < train_cut]
        test  = samples[(samples["window_start"] >= train_cut) &
                        (samples["window_start"] < test_cut)]
        if len(train) < MIN_TOTAL_SAMPLES or len(test) < 200:
            continue
        try:
            fitted = fit_calibration(train)
            params = validate_calibration({
                **fitted,
                "version": f"wf-fold{fold}",
                "fitted_at": datetime.now(timezone.utc).isoformat(),
                "labels": "wf",
            })
            s = score(test, params)
            s["fold"] = fold
            s["train_markets"] = int(train["window_start"].nunique())
            s["test_markets"]  = int(test["window_start"].nunique())
            s["train_cut"] = str(train_cut)
            results.append(s)
            print(f"  WF fold {fold}: train={s['train_markets']} markets  "
                  f"test={s['test_markets']} markets  "
                  f"ll={s['log_loss']:.5f}  ece={s['ece']:.5f}")
        except Exception as e:
            print(f"  WF fold {fold}: FAILED ({e})")

    return results


# ── Orchestration ─────────────────────────────────────────────────────────────

def run_calibration(
    start: datetime,
    end: datetime,
    labels: str = "kalshi",
    test_start: datetime | None = None,
    test_frac: float = 0.3,
    bars_csv: str | None = None,
    refresh_cache: bool = False,
    do_walk_forward: bool = False,
) -> dict:
    print(f"\nCALIBRATION  {start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M} UTC  labels={labels}")

    bar_start = start - timedelta(days=1)
    bars = (load_bars_csv(bars_csv) if bars_csv
            else load_coinbase_1m(bar_start, end, refresh=refresh_cache))
    bars = bars[(bars.index >= bar_start) & (bars.index < end)]
    if bars.empty:
        raise RuntimeError("no BTC bars in the requested range")
    print(f"  BARS: {len(bars)} 1-min bars  {bars.index[0]} → {bars.index[-1]}")

    if labels == "kalshi":
        windows = fetch_kalshi_settled(start, end)
        if len(windows) < 200:
            raise RuntimeError(
                f"only {len(windows)} settled Kalshi markets returned. "
                f"Retry with --labels synthetic.")
    elif labels == "synthetic":
        windows = synthetic_windows(bars, start, end)
    else:
        raise ValueError(f"unknown labels mode {labels!r}")

    samples = build_samples(bars, windows)
    if len(samples) < MIN_TOTAL_SAMPLES:
        raise RuntimeError(f"only {len(samples)} samples — need ≥ {MIN_TOTAL_SAMPLES}")

    if test_start is not None:
        cut = pd.Timestamp(test_start)
    else:
        uniq = np.sort(samples["window_start"].unique())
        cut  = pd.Timestamp(uniq[int(len(uniq) * (1 - test_frac))])
    train = samples[samples["window_start"] < cut]
    test  = samples[samples["window_start"] >= cut]
    if len(train) < MIN_TOTAL_SAMPLES or len(test) < 200:
        raise RuntimeError(f"split too small: train={len(train)} test={len(test)}")
    print(f"  SPLIT: train={len(train)} rows / {train['window_start'].nunique()} markets  "
          f"test={len(test)} rows / {test['window_start'].nunique()} markets  (cut {cut})")

    # Optional walk-forward (runs before the final fit to avoid contamination)
    wf_results = []
    if do_walk_forward:
        print("\n── Walk-forward validation ────────────────────────────────")
        wf_results = walk_forward_score(samples)

    fitted    = fit_calibration(train)
    candidate = validate_calibration({
        **fitted,
        "version":      f"fit-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
        "fitted_at":    datetime.now(timezone.utc).isoformat(),
        "labels":       labels,
        "train_range":  [str(train["window_start"].min()), str(train["window_start"].max())],
        "test_range":   [str(test["window_start"].min()),  str(test["window_start"].max())],
        "n_train":      int(len(train)),
        "n_test":       int(len(test)),
    })
    consistency_check(test, candidate)

    current    = edge.load_calibration(force=True)
    cand_score = score(test, candidate)
    curr_score = score(test, current)
    _, rel_table = reliability(test["yes"].values.astype(float), predict_probs(test, candidate))
    candidate["test_metrics"] = {"candidate": cand_score, "current": curr_score,
                                 "current_version": current["version"]}

    return {
        "candidate": candidate, "current": current,
        "candidate_score": cand_score, "current_score": curr_score,
        "reliability": rel_table,
        "walk_forward": wf_results,
        "train": train, "test": test,
    }


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (datetime, pd.Timestamp)):
        return o.isoformat()
    return str(o)


def write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default))
    os.replace(tmp, path)


def deploy_calibration(params: dict) -> Path | None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    backup = None
    if CALIBRATION_FILE.exists():
        backup = HISTORY_DIR / f"calibration_params_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json"
        shutil.copy2(CALIBRATION_FILE, backup)
    write_json_atomic(CALIBRATION_FILE, params)
    return backup


def print_report(result: dict) -> None:
    cs, cu = result["candidate_score"], result["current_score"]
    cand, cur = result["candidate"], result["current"]
    print("\n── Held-out test performance ─────────────────────────────")
    print(f"  {'':<22}{'log_loss':>10}{'brier':>10}{'ece':>10}")
    print(f"  {'current (' + cur['version'][:12] + ')':<22}"
          f"{cu['log_loss']:>10.5f}{cu['brier']:>10.5f}{cu['ece']:>10.5f}")
    print(f"  {'candidate':<22}{cs['log_loss']:>10.5f}{cs['brier']:>10.5f}{cs['ece']:>10.5f}")
    print(f"  improvement (log_loss): {cu['log_loss'] - cs['log_loss']:+.5f}")

    print("\n── New parameters ────────────────────────────────────────")
    print(f"  t_dof: {cand.get('t_dof', 5.0):.3f}  (was fixed at 5.0)")
    print(f"  hourly_vol_mult:")
    mult = cand.get("hourly_vol_mult", [1.0]*24)
    for h in range(0, 24, 4):
        row = "  ".join(f"{h+j:02d}h={mult[h+j]:.3f}" for j in range(4) if h + j < 24)
        print(f"    {row}")

    print("\n── Candidate vs current, per bucket ──────────────────────")
    for b in VOL_BUCKET_LABELS:
        curr_p = cur["platt_by_vol"][b]
        cand_p = cand["platt_by_vol"][b]
        # Handle legacy 2-element current params gracefully
        curr_str = (f"({curr_p[0]:.3f}, mom={curr_p[1]:+.3f}, {curr_p[2]:+.3f})"
                    if len(curr_p) == 3
                    else f"({curr_p[0]:.3f}, {curr_p[1]:+.3f})")
        print(f"  {b:<9}  scale {cur['vol_scale_by_bucket'][b]:.4f} → "
              f"{cand['vol_scale_by_bucket'][b]:.4f}   "
              f"platt {curr_str} → "
              f"({cand_p[0]:.3f}, mom={cand_p[1]:+.3f}, {cand_p[2]:+.3f})")

    print(f"  edges (raw) {[round(e, 6) for e in cur['bucket_edges_raw']]} →\n"
          f"              {[round(e, 6) for e in cand['bucket_edges_raw']]}")

    if result.get("walk_forward"):
        wf = result["walk_forward"]
        print("\n── Walk-forward summary ───────────────────────────────────")
        print(f"  {'fold':<6}{'train_mkts':>12}{'test_mkts':>11}{'log_loss':>10}{'ece':>10}")
        for r in wf:
            print(f"  {r['fold']:<6}{r['train_markets']:>12}{r['test_markets']:>11}"
                  f"{r['log_loss']:>10.5f}{r['ece']:>10.5f}")
        avg_ll  = float(np.mean([r["log_loss"] for r in wf]))
        avg_ece = float(np.mean([r["ece"] for r in wf]))
        print(f"  {'avg':<6}{'':>12}{'':>11}{avg_ll:>10.5f}{avg_ece:>10.5f}")

    print("\n── Candidate reliability on test (pred vs realized) ──────")
    for r in result["reliability"]:
        print(f"  {r['bin']}  n={r['n']:>6}  pred={r['pred']:.3f}  real={r['real']:.3f}")


def _parse_date(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit vol-bucket calibration for edge.py")
    ap.add_argument("--days", type=int, default=90, help="lookback if --start not given")
    ap.add_argument("--start", type=str, help="YYYY-MM-DD (UTC)")
    ap.add_argument("--end", type=str, help="YYYY-MM-DD (UTC), default now")
    ap.add_argument("--labels", choices=["kalshi", "synthetic"], default="kalshi")
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--bars-csv", type=str, help="use your own 1-min BTC bars")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--write", action="store_true",
                    help="deploy to calibration_params.json if it beats current params")
    ap.add_argument("--min-improvement", type=float, default=0.0005,
                    help="required held-out log-loss improvement to deploy")
    ap.add_argument("--force", action="store_true", help="deploy even if not better")
    ap.add_argument("--walk-forward", action="store_true",
                    help="run 4-fold walk-forward validation and include in report")
    args = ap.parse_args()

    end   = _parse_date(args.end) if args.end else datetime.now(timezone.utc)
    start = _parse_date(args.start) if args.start else end - timedelta(days=args.days)

    result = run_calibration(
        start, end,
        labels=args.labels,
        test_frac=args.test_frac,
        bars_csv=args.bars_csv,
        refresh_cache=args.refresh_cache,
        do_walk_forward=args.walk_forward,
    )
    print_report(result)

    write_json_atomic(CANDIDATE_FILE, result["candidate"])
    print(f"\nCandidate written to {CANDIDATE_FILE.name}")

    if args.write:
        gain = result["current_score"]["log_loss"] - result["candidate_score"]["log_loss"]
        if gain >= args.min_improvement or args.force:
            backup = deploy_calibration(result["candidate"])
            print(f"DEPLOYED → {CALIBRATION_FILE.name}"
                  f"{f'  (previous backed up to {backup.name})' if backup else ''}")
        else:
            print(f"NOT deployed: improvement {gain:+.5f} < required {args.min_improvement}. "
                  f"Use --force to override.")


if __name__ == "__main__":
    main()