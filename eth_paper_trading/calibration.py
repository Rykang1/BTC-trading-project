"""
calibration.py  [v2 — direct logistic, momentum-dominant]

Replaces the previous multi-step sequential fit with a single joint logistic
regression per vol bucket. Based on three consecutive refits that all showed the
same degeneracy pattern:

    t_dof         → always hit upper bound  (data is Gaussian, not heavy-tailed)
    hourly_mult   → always returned [1.0]*24 (no intraday seasonality signal)
    vol_scale     → always hit 3.0 ceiling  (degenerate: scale×k ≡ divide all
                    coefficients by k, so optimizer uses scale to shrink logit)
    Platt slope   → always hit lower bound  (vol-logit term being zeroed out;
                    momentum is the actual signal)

New architecture (per vol bucket):

    p = expit(moneyness_coef * d2 + mom_coef * mom + intercept)

    sigma_eff = sigma_seas * sqrt(t_remaining / T_TOTAL)   [vol_scale fixed 1.0]
    d2        = clip( log(spot / strike)      / sigma_eff, −5, 5 )
    mom       = clip( log(spot / window_open) / sigma_eff, −5, 5 )

    d2 replaces logit(student_t.cdf(d2, dof)) from v1.  For the Gaussian limit
    (large dof), logit(Φ(x)) ≈ 1.7·x, so they are proportional — but using d2
    directly breaks the scale degeneracy because the CDF/logit chain no longer
    cancels the vol_scale multiplier.

Why vol bucketing is kept
    mom_coef varied monotonically 2.8 → 4.8 across very_low → very_high in the
    last two refits.  Higher vol regimes show stronger momentum persistence.
    That per-bucket signal is real and worth keeping.

JSON format  (backward-compatible)
    platt_by_vol[bucket]  = [moneyness_coef, mom_coef, intercept]
    vol_scale_by_bucket   = all 1.0
    t_dof                 = 200.0
    hourly_vol_mult       = [1.0]*24
    params_version        = "v2"   ← new; predict_probs dispatches on this

Required edge.py changes
    In bs_binary_prob_15m, replace the raw_prob / logit block with:

        entry = params["platt_by_vol"][bucket]
        mn_coef, mom_coef, intercept = entry[0], entry[1], entry[2]
        ts = math.sqrt(max(t_remaining, 1.0) / TOTAL_MINUTES)
        sigma_eff = sigma_seas * ts          # vol_scale = 1.0 in v2
        d2  = float(np.clip(math.log(spot / strike) / max(sigma_eff, 1e-8),
                            -5.0, 5.0))
        mom = float(np.clip(momentum / max(sigma_eff, 1e-8),   # momentum = log(S/open)
                            -5.0, 5.0))
        prob = float(expit(mn_coef * d2 + mom_coef * mom + intercept))

    Also update validate_calibration slope check:
        0.0  <= slope  <= 10.0   (was 0.01 <= slope <= 5)
        2.0  <= t_dof  <= 200.0  (unchanged)

Usage (identical to v1):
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
from scipy.optimize import minimize
from scipy.special import expit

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

ENTRY_MINUTES      = list(range(2, 13))
DECISION_LAG_MIN   = 0.1
MIN_BUCKET_SAMPLES = 500
MIN_TOTAL_SAMPLES  = 2000
BUCKET_QUANTILES   = [0.2, 0.4, 0.6, 0.8]
EPS                = 1e-6

# ── Fixed constants (no longer fitted) ───────────────────────────────────────

# student_t(200) is indistinguishable from normal for all practical d2 values.
# Three refits all hit the upper bound; fitting it is wasted compute.
T_DOF_FIXED = 200.0

# All three refits returned [1.0]*24 regardless of regularisation strength.
# Intraday BTC vol seasonality is weak relative to the cross-market noise here.
HOURLY_MULT_FIXED = [1.0] * 24

# vol_scale is degenerate with the logistic coefficients: multiplying scale by k
# is equivalent to dividing moneyness_coef and mom_coef by k.  Fixing at 1.0
# lets the optimizer find the true optimum without chasing a boundary.
VOL_SCALE_FIXED = 1.0

# ── Fitting bounds ────────────────────────────────────────────────────────────

# moneyness_coef:  weight on d2 = log(S/K)/sigma_eff.
#   Expected range ~0.05–1.0 (v1 effective weight was slope*1.7/3 ≈ 0.03–0.06).
#   Upper bound 10 is generous; lower bound 0 enforces the sign (above strike
#   should increase the YES probability).
MONEYNESS_COEF_BOUNDS = (0.0, 10.0)

# mom_coef:  weight on log(spot/open)/sigma_eff.
#   v1 showed ~2.8–4.8 with scale=3; with scale=1 expect ~0.9–1.6.
#   Allow negative in case a bucket shows mean-reversion.
MOM_COEF_BOUNDS = (-10.0, 10.0)

# intercept:  global probability bias.
#   With well-normalised features this should be near zero; ±5 is very generous.
INTERCEPT_BOUNDS = (-5.0, 5.0)

FEATURE_CLIP = 5.0   # symmetric clip applied to both d2 and mom

# Warm-start: moneyness ~0.1, momentum ~1.3 (prior from v1 rescaled), intercept 0
X0_BUCKET = [0.1, 1.3, 0.0]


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

    bar15   = pd.Timedelta(minutes=15)
    max_m   = max(entry_minutes)
    records = []
    skipped = 0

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
            records.append((
                W, m, float(row.strike), float(spot),
                TOTAL_MINUTES - m - DECISION_LAG_MIN,
                comps["sigma_raw"], comps["sigma_unc"],
                int(row.yes), int(W.hour),
                window_open if window_open else spot,
            ))

    out = pd.DataFrame(records, columns=[
        "window_start", "minute", "strike", "spot", "t_minutes",
        "sigma_raw", "sigma_unc", "yes", "hour_utc", "window_open",
    ])
    print(f"  SAMPLES: {len(out)} from {out['window_start'].nunique() if len(out) else 0} "
          f"markets ({skipped} markets skipped for missing history)")
    return out


# ── Feature construction ───────────────────────────────────────────────────────

def _sigma_eff(sigma_seas: np.ndarray, t_minutes: np.ndarray) -> np.ndarray:
    """
    Effective vol for feature normalisation.  vol_scale is fixed at 1.0 in v2;
    its former role of amplitude-shifting is now absorbed into the logistic coefs.
    """
    time_scale = np.sqrt(np.maximum(t_minutes, 1.0) / TOTAL_MINUTES)
    return np.maximum(sigma_seas * time_scale, 1e-8)


def build_features(s: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """
    Return (d2, mom) arrays, both clipped to ±FEATURE_CLIP.

    d2  = log(spot/strike)      / sigma_eff   — normalised moneyness
    mom = log(spot/window_open) / sigma_eff   — normalised in-window momentum

    Both use the same sigma_eff so the model compares them on the same scale.
    """
    sigma_seas = s["sigma_raw"].values          # hourly_mult = 1.0 → no change
    se         = _sigma_eff(sigma_seas, s["t_minutes"].values)

    d2 = np.clip(
        np.log(s["spot"].values / s["strike"].values) / se,
        -FEATURE_CLIP, FEATURE_CLIP,
    )
    mom = np.clip(
        np.log(np.where(s["window_open"].values > 0,
                        s["spot"].values / s["window_open"].values, 1.0)) / se,
        -FEATURE_CLIP, FEATURE_CLIP,
    )
    return d2, mom


def bucket_index(sigma_seas: np.ndarray, edges: list[float]) -> np.ndarray:
    return np.searchsorted(np.asarray(edges), sigma_seas, side="right")


# ── Model predict ─────────────────────────────────────────────────────────────

def _predict_v2(s: pd.DataFrame, params: dict) -> np.ndarray:
    """v2 model: direct logistic on (d2, mom) per vol bucket."""
    sigma_seas = s["sigma_raw"].values
    idx        = bucket_index(sigma_seas, params["bucket_edges_raw"])
    d2, mom    = build_features(s)
    out        = np.empty(len(s))

    for i, label in enumerate(VOL_BUCKET_LABELS):
        mask = idx == i
        if not mask.any():
            continue
        entry  = params["platt_by_vol"][label]
        mn_c, mom_c, intercept = entry[0], entry[1], entry[2]
        out[mask] = np.clip(
            expit(mn_c * d2[mask] + mom_c * mom[mask] + intercept),
            EPS, 1 - EPS,
        )
    return out


def _predict_v1(s: pd.DataFrame, params: dict) -> np.ndarray:
    """
    v1 model: student_t CDF → logit → Platt.  Used only to score old deployed
    params in the comparison table; keeps the report honest.
    """
    from scipy.special import logit as _logit
    from scipy.stats import t as student_t

    hourly_mult = params.get("hourly_vol_mult", [1.0] * 24)
    t_dof       = float(params.get("t_dof", 5.0))
    mult        = np.array(hourly_mult, dtype=float)
    sigma_seas  = s["sigma_raw"].values * mult[s["hour_utc"].values.astype(int) % 24]
    idx         = bucket_index(sigma_seas, params["bucket_edges_raw"])
    out         = np.empty(len(s))

    for i, label in enumerate(VOL_BUCKET_LABELS):
        mask = idx == i
        if not mask.any():
            continue
        scale      = params["vol_scale_by_bucket"][label]
        time_scale = np.sqrt(np.maximum(s["t_minutes"].values[mask], 1.0) / TOTAL_MINUTES)
        se         = np.maximum(sigma_seas[mask] * scale * time_scale, 1e-8)
        d2_v1      = np.log(s["spot"].values[mask] / s["strike"].values[mask]) / se
        rp         = np.clip(student_t.cdf(d2_v1, df=t_dof), EPS, 1 - EPS)
        mom        = np.clip(
            np.log(np.where(s["window_open"].values[mask] > 0,
                            s["spot"].values[mask] / s["window_open"].values[mask], 1.0)) / se,
            -5.0, 5.0,
        )
        entry = params["platt_by_vol"][label]
        if len(entry) == 2:
            slope, mom_c, intercept = entry[0], 0.0, entry[1]
        else:
            slope, mom_c, intercept = entry[0], entry[1], entry[2]
        out[mask] = np.clip(
            expit(slope * _logit(rp) + mom_c * mom + intercept),
            EPS, 1 - EPS,
        )
    return out


def predict_probs(s: pd.DataFrame, params: dict) -> np.ndarray:
    """Dispatch on params_version so old and new params are each scored correctly."""
    if params.get("params_version", "v1") == "v2":
        return _predict_v2(s, params)
    return _predict_v1(s, params)


# ── Metrics ───────────────────────────────────────────────────────────────────

def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def reliability(y: np.ndarray, p: np.ndarray,
                n_bins: int = 10) -> tuple[float, list[dict]]:
    bins  = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    table, ece = [], 0.0
    for i in range(n_bins):
        mask = bins == i
        if not mask.any():
            continue
        pred, real = float(p[mask].mean()), float(y[mask].mean())
        ece += mask.mean() * abs(pred - real)
        table.append({"bin":  f"{i / n_bins:.1f}-{(i + 1) / n_bins:.1f}",
                      "n":    int(mask.sum()),
                      "pred": round(pred, 4),
                      "real": round(real, 4)})
    return float(ece), table


def score(s: pd.DataFrame, params: dict) -> dict:
    p = predict_probs(s, params)
    y = s["yes"].values.astype(float)
    ece, _ = reliability(y, p)
    return {"log_loss": round(log_loss(y, p), 6),
            "brier":    round(brier(y, p), 6),
            "ece":      round(ece, 6),
            "n":        int(len(s))}


# ── Fitting ───────────────────────────────────────────────────────────────────

def fit_bucket_params(s: pd.DataFrame) -> tuple[float, float, float]:
    """
    Joint L-BFGS-B fit of [moneyness_coef, mom_coef, intercept].

    Features are pre-normalised by sigma_eff (vol_scale=1.0), so the optimizer
    is working directly on the logistic weight space without any confounding
    amplitude parameter.
    """
    d2, mom = build_features(s)
    y       = s["yes"].values.astype(float)

    def _loss(params: np.ndarray) -> float:
        return log_loss(y, expit(params[0] * d2 + params[1] * mom + params[2]))

    # Multiple starts to avoid local minima (momentum coefficient is sensitive)
    best_loss, best_x = np.inf, np.array(X0_BUCKET)
    for x0 in [X0_BUCKET,
               [0.05, 0.5,  0.0],
               [0.20, 2.0, -0.2],
               [0.01, 1.0,  0.1]]:
        res = minimize(
            _loss,
            x0=x0,
            method="L-BFGS-B",
            bounds=[MONEYNESS_COEF_BOUNDS, MOM_COEF_BOUNDS, INTERCEPT_BOUNDS],
        )
        if res.fun < best_loss:
            best_loss, best_x = res.fun, res.x

    return float(best_x[0]), float(best_x[1]), float(best_x[2])


def fit_calibration(train: pd.DataFrame) -> dict:
    """
    v2 fitting: two steps instead of four.

    Step 1 — bucket edges from sigma_raw quantiles.
    Step 2 — joint logistic fit per bucket (+ global fallback).

    t_dof, hourly_mult, vol_scale are all fixed; see module docstring.
    """
    sigma_seas_all = train["sigma_raw"].values   # hourly_mult = 1.0

    # ── Step 1: bucket edges ─────────────────────────────────────────────────
    edges = [float(q) for q in np.quantile(sigma_seas_all, BUCKET_QUANTILES)]
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise RuntimeError(
            f"degenerate vol distribution; bucket edges not increasing: {edges}")
    print(f"\n  BUCKET EDGES: {[round(e, 6) for e in edges]}")

    # ── Step 2: fit per-bucket logistic ──────────────────────────────────────
    print("  Fitting global (fallback) ...")
    g_mn, g_mom, g_inter = fit_bucket_params(train)
    print(f"  FIT global: moneyness={g_mn:.4f}  mom={g_mom:+.4f}  intercept={g_inter:+.4f}")

    idx      = bucket_index(sigma_seas_all, edges)
    platts   = {}
    counts   = {}
    fallbacks = []

    for i, label in enumerate(VOL_BUCKET_LABELS):
        sub = train[idx == i]
        counts[label] = int(len(sub))
        if len(sub) < MIN_BUCKET_SAMPLES:
            platts[label] = [g_mn, g_mom, g_inter]
            fallbacks.append(label)
            print(f"  FIT {label:<9}: n={len(sub):>6}  → too few, using global")
            continue
        mn, mom_c, inter = fit_bucket_params(sub)
        platts[label] = [mn, mom_c, inter]
        print(f"  FIT {label:<9}: n={len(sub):>6}  "
              f"moneyness={mn:.4f}  mom={mom_c:+.4f}  intercept={inter:+.4f}")

    return {
        "bucket_edges_raw":    edges,
        "vol_scale_by_bucket": {b: VOL_SCALE_FIXED for b in VOL_BUCKET_LABELS},
        "platt_by_vol":        platts,
        "platt_global":        [g_mn, g_mom, g_inter],
        "global_vol_scale":    VOL_SCALE_FIXED,
        "hourly_vol_mult":     HOURLY_MULT_FIXED,
        "t_dof":               T_DOF_FIXED,
        "bucket_counts_train": counts,
        "fallback_buckets":    fallbacks,
        "params_version":      "v2",
    }


# ── Consistency check ─────────────────────────────────────────────────────────

def consistency_check(s: pd.DataFrame, params: dict, n: int = 25) -> None:
    """
    Self-contained numerical check: scalar path vs vectorised predict_probs.
    Does NOT call edge.bs_binary_prob_15m — edge.py must be updated separately
    to use the v2 formula (see module docstring).
    """
    assert params.get("params_version") == "v2", \
        "consistency_check is for v2 params only"

    sub = s.sample(min(n, len(s)), random_state=0)
    vec = _predict_v2(sub, params)

    for (_, r), pv in zip(sub.iterrows(), vec):
        sigma_seas = float(r.sigma_raw)
        label      = edge.assign_vol_bucket(sigma_seas, params)
        ts         = math.sqrt(max(r.t_minutes, 1.0) / TOTAL_MINUTES)
        se         = max(sigma_seas * ts, 1e-8)

        d2_s  = float(np.clip(math.log(r.spot / r.strike) / se,
                               -FEATURE_CLIP, FEATURE_CLIP))
        mom_s = float(np.clip(
            math.log(r.spot / r.window_open) / se if r.window_open > 0 else 0.0,
            -FEATURE_CLIP, FEATURE_CLIP,
        ))

        entry  = params["platt_by_vol"][label]
        mn_c, mom_c, intercept = entry[0], entry[1], entry[2]
        expected = float(np.clip(
            expit(mn_c * d2_s + mom_c * mom_s + intercept), EPS, 1 - EPS,
        ))

        if abs(expected - pv) > 1e-9:
            raise AssertionError(
                f"v2 predict_probs mismatch: vectorised={pv:.8f} "
                f"scalar={expected:.8f}  row={dict(r)}")


# ── Walk-forward validation ────────────────────────────────────────────────────

def walk_forward_score(samples: pd.DataFrame, n_folds: int = 4) -> list[dict]:
    """Expanding-window walk-forward; returns per-fold metrics."""
    uniq      = np.sort(samples["window_start"].unique())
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
                "version":   f"wf-fold{fold}",
                "fitted_at": datetime.now(timezone.utc).isoformat(),
                "labels":    "wf",
            })
            s = score(test, params)
            s["fold"]          = fold
            s["train_markets"] = int(train["window_start"].nunique())
            s["test_markets"]  = int(test["window_start"].nunique())
            s["train_cut"]     = str(train_cut)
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
    print(f"\nCALIBRATION v2  {start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M} UTC  "
          f"labels={labels}")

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
                f"only {len(windows)} settled Kalshi markets — retry with --labels synthetic")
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
          f"test={len(test)} rows / {test['window_start'].nunique()} markets  "
          f"(cut {cut})")

    wf_results = []
    if do_walk_forward:
        print("\n── Walk-forward validation ────────────────────────────────")
        wf_results = walk_forward_score(samples)

    fitted    = fit_calibration(train)
    candidate = validate_calibration({
        **fitted,
        "version":     f"fit-v2-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
        "fitted_at":   datetime.now(timezone.utc).isoformat(),
        "labels":      labels,
        "train_range": [str(train["window_start"].min()), str(train["window_start"].max())],
        "test_range":  [str(test["window_start"].min()),  str(test["window_start"].max())],
        "n_train":     int(len(train)),
        "n_test":      int(len(test)),
    })
    consistency_check(test, candidate)

    current    = edge.load_calibration(force=True)
    cand_score = score(test, candidate)
    curr_score = score(test, current)   # uses v1 path for old params automatically
    _, rel_table = reliability(
        test["yes"].values.astype(float), _predict_v2(test, candidate))
    candidate["test_metrics"] = {
        "candidate":       cand_score,
        "current":         curr_score,
        "current_version": current["version"],
    }

    return {
        "candidate":       candidate,
        "current":         current,
        "candidate_score": cand_score,
        "current_score":   curr_score,
        "reliability":     rel_table,
        "walk_forward":    wf_results,
        "train":           train,
        "test":            test,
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
        backup = HISTORY_DIR / (
            f"calibration_params_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json")
        shutil.copy2(CALIBRATION_FILE, backup)
    write_json_atomic(CALIBRATION_FILE, params)
    return backup


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_report(result: dict) -> None:
    cs, cu   = result["candidate_score"], result["current_score"]
    cand, cur = result["candidate"], result["current"]

    print("\n── Held-out test performance ─────────────────────────────")
    print(f"  {'':<28}{'log_loss':>10}{'brier':>10}{'ece':>10}")
    print(f"  {'current (' + cur['version'][:16] + ')':<28}"
          f"{cu['log_loss']:>10.5f}{cu['brier']:>10.5f}{cu['ece']:>10.5f}")
    print(f"  {'candidate (v2)':<28}"
          f"{cs['log_loss']:>10.5f}{cs['brier']:>10.5f}{cs['ece']:>10.5f}")
    print(f"  improvement (log_loss): {cu['log_loss'] - cs['log_loss']:+.5f}")
    print(f"\n  Fixed: t_dof={T_DOF_FIXED}  vol_scale={VOL_SCALE_FIXED}  "
          f"hourly_mult=all 1.0")

    print("\n── Candidate parameters (v2) — per bucket ────────────────")
    print(f"  {'bucket':<11}  {'n_train':>8}  {'moneyness_coef':>15}  "
          f"{'mom_coef':>10}  {'intercept':>10}")
    for b in VOL_BUCKET_LABELS:
        entry = cand["platt_by_vol"][b]
        n     = cand.get("bucket_counts_train", {}).get(b, "?")
        print(f"  {b:<11}  {n:>8}  {entry[0]:>15.4f}  {entry[1]:>10.4f}  {entry[2]:>10.4f}")

    print(f"\n  bucket edges: {[round(e, 6) for e in cand['bucket_edges_raw']]}")
    if cur.get("bucket_edges_raw"):
        print(f"  (previous:    {[round(e, 6) for e in cur['bucket_edges_raw']]})")

    if result.get("walk_forward"):
        wf = result["walk_forward"]
        print("\n── Walk-forward summary ──────────────────────────────────")
        print(f"  {'fold':<6}{'train_mkts':>12}{'test_mkts':>11}{'log_loss':>10}{'ece':>10}")
        for r in wf:
            print(f"  {r['fold']:<6}{r['train_markets']:>12}{r['test_markets']:>11}"
                  f"{r['log_loss']:>10.5f}{r['ece']:>10.5f}")
        avg_ll  = float(np.mean([r["log_loss"] for r in wf]))
        avg_ece = float(np.mean([r["ece"] for r in wf]))
        print(f"  {'avg':<6}{'':>12}{'':>11}{avg_ll:>10.5f}{avg_ece:>10.5f}")

    print("\n── Candidate reliability on test (pred vs realised) ──────")
    for r in result["reliability"]:
        bar = "▓" * int(abs(r["pred"] - r["real"]) * 200)   # visual drift indicator
        print(f"  {r['bin']}  n={r['n']:>6}  pred={r['pred']:.3f}  "
              f"real={r['real']:.3f}  {bar}")

    print("\n── Required edge.py update ───────────────────────────────")
    print("  In bs_binary_prob_15m, replace the CDF/logit block with:")
    print("    entry = params['platt_by_vol'][bucket]")
    print("    mn_c, mom_c, intercept = entry[0], entry[1], entry[2]")
    print("    ts = math.sqrt(max(t_remaining, 1.0) / TOTAL_MINUTES)")
    print("    se = max(sigma_seas * ts, 1e-8)   # vol_scale = 1.0")
    print("    d2  = float(np.clip(math.log(spot/strike) / se, -5.0, 5.0))")
    print("    mom = float(np.clip(momentum / se, -5.0, 5.0))")
    print("    prob = float(expit(mn_c * d2 + mom_c * mom + intercept))")
    print("  Also update validate_calibration: slope in [0.0, 10.0]")


def _parse_date(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fit v2 vol-bucket calibration for edge.py")
    ap.add_argument("--days",            type=int,   default=90)
    ap.add_argument("--start",           type=str)
    ap.add_argument("--end",             type=str)
    ap.add_argument("--labels",          choices=["kalshi", "synthetic"], default="kalshi")
    ap.add_argument("--test-frac",       type=float, default=0.3)
    ap.add_argument("--bars-csv",        type=str)
    ap.add_argument("--refresh-cache",   action="store_true")
    ap.add_argument("--write",           action="store_true",
                    help="deploy if candidate beats current by --min-improvement")
    ap.add_argument("--min-improvement", type=float, default=0.0005)
    ap.add_argument("--force",           action="store_true",
                    help="deploy regardless of improvement")
    ap.add_argument("--walk-forward",    action="store_true")
    args = ap.parse_args()

    end   = _parse_date(args.end)   if args.end   else datetime.now(timezone.utc)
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
                  f"{f'  (backup: {backup.name})' if backup else ''}")
        else:
            print(f"NOT deployed: improvement {gain:+.5f} < {args.min_improvement}. "
                  f"Use --force to override.")


if __name__ == "__main__":
    main()