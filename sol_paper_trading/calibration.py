"""
calibration.py  —  SOL edition  [v3: seasonal HAR realized vol + settlement-aware logistic]

Fits the edge.py v3 model on Coinbase SOL-USD 1-minute bars and settled
KXSOL15M markets, scores it on a time-ordered holdout and (optionally)
deploys it.

The model (formulas in edge.py)
    Stage 1  seasonal factor s(hour, weekday/weekend) from mean |1-min return|;
             HAR on deseasonalised RV: log RV_next15 ~ log RV_15/60/240/1440,
             Duan smearing for E[RV].  Every 15-minute window of the train
             period is an observation (continuous target, ≈96/day), not just
             windows that had a Kalshi market.
    Stage 2  per-vol-bucket logistic on Kalshi outcomes, [z, mom, intercept]:
             MAP with a Gaussian prior centred on the global fit, so thin
             buckets degrade smoothly to global.  The settlement-horizon
             offset is profiled with a prior at the 60-second-average value.
    Basis    constant ln(Coinbase / SOLUSD_RTI) from expiration_value
             (fallback floor_strike), subtracted before computing z.

Scoring
    Every holdout row is used, each market weighted 1 in total (effective
    n = n_markets, ~13× less variance than one snapshot per market), with a
    breakdown by minutes-to-close.  The candidate-vs-baseline gain gets a
    4-hour block standard error so the gate can require it to be
    distinguishable from 0.

SOL-specific changes vs the ETH calibration
    • v3 only.  No SOL legacy files exist, so the v1/v2/v2.1 scorers and the
      legacy sample columns are gone.
    • Bootstrap.  With no SOL file deployed, the baseline is a random-walk
      reference built from the candidate's own Stage-1 vol forecast
      (z_coef 1.702 ≈ probit, no momentum, no intercept, theory horizon) and
      the candidate must also pass an absolute calibration check (ECE).
    • HAR adds a 15-minute RV term (see edge.py).
    • Bucket-edge EMA α = 0.15 [ETH 0.05]: SOL's vol level moves more, and a
      slow EMA leaves the buckets unbalanced for months after a regime shift.
    • Basis clamp ±15 bp [ETH ±10 bp].
    • --write refuses fits on synthetic labels unless --force (they have no
      settlement averaging and no RTI basis, so tau/basis would be wrong).
    • Sample construction is vectorised.
    • Promotion gates live here (evaluate_gates) and are shared with
      refit_calibration.py, so both entry points apply the same rules.

Usage:
    python calibration.py --days 60                    # fit + report
    python calibration.py --days 60 --write            # deploy if gates pass
    python calibration.py --start 2026-08-01 --end 2026-10-01
    python calibration.py --bars-csv sol_1m.csv --labels synthetic
    python calibration.py --days 90 --walk-forward
"""

from __future__ import annotations

import argparse
import copy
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
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import edge  # noqa: E402
from edge import (  # noqa: E402
    CALIBRATION_FILE, COINBASE_PRODUCT, HORIZON_MINUTES, KALSHI_SERIES,
    PARAMS_VERSION, SETTLEMENT_INDEX, V3_ENTRY_MINUTES, V3_MIN_RV_COVERAGE,
    V3_RV_FLOOR, V3_RV_WINDOWS_MIN, V3_SIGMA_DEFINITION, V3_THEORY_TAU_OFFSET,
    VOL_BUCKET_LABELS, V3Bars, fetch_coinbase_1m, kalshi_get, parse_time,
    v3_bucket_index, v3_inputs, v3_model_from_bars, v3_probability,
    validate_calibration,
)

# ── Config ────────────────────────────────────────────────────────────────────

CACHE_DIR      = ROOT / "data_cache" / "coinbase_1m" / COINBASE_PRODUCT
HISTORY_DIR    = ROOT / "calibration_history"
CANDIDATE_FILE = ROOT / "calibration_candidate.json"
EDGES_FILE     = ROOT / "calibration_edges.json"

ENTRY_MINUTES      = list(V3_ENTRY_MINUTES)   # 1..13 → 14..2 min to close
MIN_TOTAL_SAMPLES  = 2000
MIN_TEST_SAMPLES   = 200
MIN_KALSHI_MARKETS = 200
MIN_BUCKET_MARKETS = 150      # effective markets per vol bucket (gate)
NEAR_THIN_MARKETS  = 2 * MIN_BUCKET_MARKETS   # warning, not a gate
BUCKET_QUANTILES   = [0.2, 0.4, 0.6, 0.8]
EPS                = 1e-6

MARKET_SNAPSHOT_MINUTE = 7    # reported for continuity with older reports
EDGES_EMA_ALPHA        = 0.15 # [ETH 0.05]

BAR_HISTORY_DAYS        = 2       # warm-up before start for the 24h RV window
CACHE_MIN_BARS_PER_DAY  = 1380    # don't cache days with >60 missing minutes
SEASONAL_SHRINK_MINUTES = 200.0
SEASONAL_CLIP           = (0.3, 3.0)
HAR_MIN_TARGET_COUNT    = 12      # of 15 minutes in the target window
TAU_OFFSET_GRID = [-4 / 3, -7 / 6, -1.0, -5 / 6, -2 / 3, -1 / 2, -1 / 3, -1 / 6,
                   0.0, 1 / 3, 2 / 3, 1.0]
# Binary outcomes identify the horizon offset only weakly, so the profile is
# MAP with a Gaussian prior at the documented 60-second-average value.
TAU_PRIOR_SD = 1 / 3
BASIS_MIN_MARKETS = 100
BASIS_MAX_ABS     = 0.0015        # clamp at 15 bp [ETH 10 bp]
BASIS_OUTLIER     = 0.01          # drop per-market |basis| > 1%

# Stage-2 priors, in units of the market-weighted log-likelihood
PROBIT_SCALE    = 1.702                          # sigmoid(1.702 z) ≈ Φ(z)
GLOBAL_PRIOR_MU = np.array([PROBIT_SCALE, 0.0, 0.0])
# z and intercept: essentially flat.  mom: sd 0.25 ≈ 3× its sampling SE on
# ~4k markets — shrinks noise without blocking a real effect.
GLOBAL_PRIOR_SD = np.array([5.0, 0.25, 1.0])
BUCKET_PRIOR_SD = np.array([0.30, 0.30, 0.10])   # shrink buckets toward global
COEF_BOUNDS     = [(0.05, 8.0), (-3.0, 3.0), (-1.0, 1.0)]

PAIRED_BLOCK = "4h"

# Promotion-gate defaults (shared with refit_calibration.py)
DEFAULT_MIN_IMPROVEMENT   = 0.0005
DEFAULT_MIN_Z             = 1.0
DEFAULT_MAX_PARAM_JUMP    = 0.25   # relative change in any bucket's z_coef
DEFAULT_MAX_PRED_SHIFT    = 0.05   # p95 |p_cand − p_cur| on the holdout
DEFAULT_BOOTSTRAP_MAX_ECE = 0.05

_MIN1 = pd.Timedelta(minutes=1)

SAMPLE_COLUMNS = ["window_start", "minute", "strike", "spot", "yes", "window_open",
                  "t_close", "t_elapsed", "t_idx", "w_idx", "fc_cell",
                  "expiration_value"]


# ── Data: SOL 1-minute bars ───────────────────────────────────────────────────

def load_coinbase_1m(start: datetime, end: datetime,
                     refresh: bool = False) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    now    = datetime.now(timezone.utc)
    today  = now.replace(hour=0, minute=0, second=0, microsecond=0)
    day    = start.replace(hour=0, minute=0, second=0, microsecond=0)
    frames = []
    while day < end:
        nxt  = day + timedelta(days=1)
        path = CACHE_DIR / f"{day:%Y-%m-%d}.csv"
        if path.exists() and not refresh and day < today:
            df = pd.read_csv(path, index_col=0)
            df.index = pd.to_datetime(df.index, utc=True)
        else:
            print(f"  COINBASE {COINBASE_PRODUCT}: fetching {day:%Y-%m-%d} ...")
            df = fetch_coinbase_1m(day, min(nxt, now))
            if day < today:
                if len(df) >= CACHE_MIN_BARS_PER_DAY:
                    df.to_csv(path)
                else:
                    print(f"  COINBASE: {day:%Y-%m-%d} has only {len(df)} bars — "
                          f"not caching (will refetch next run)")
        frames.append(df)
        day = nxt

    if not frames:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"],
                            index=pd.DatetimeIndex([], tz="UTC"), dtype=float)
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df[(df.index >= start) & (df.index < end)]


def load_bars_csv(path: str) -> pd.DataFrame:
    df   = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    cols = {c.lower(): c for c in df.columns}
    out  = pd.DataFrame(index=df.index)
    for name in ("Open", "High", "Low", "Close"):
        if name.lower() not in cols:
            raise ValueError(f"{path} is missing a '{name}' column")
        out[name] = df[cols[name.lower()]].astype(float)
    out["Volume"] = (df[cols["volume"]].astype(float)
                     if "volume" in cols else 0.0)
    return out.sort_index()


# ── Data: market windows + labels ─────────────────────────────────────────────

def _float_or_nan(v) -> float:
    try:
        return float(v) if v not in (None, "") else float("nan")
    except (TypeError, ValueError):
        return float("nan")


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
            rows.append({"ticker":           m.get("ticker", ""),
                         "window_start":     ws,
                         "strike":           float(strike),
                         "yes":              int(result == "yes"),
                         "expiration_value": _float_or_nan(m.get("expiration_value"))})
        cursor = data.get("cursor")
        if not cursor or not markets:
            break
        time.sleep(0.1)

    print(f"  KALSHI: {len(rows)} settled {KALSHI_SERIES} markets across {pages} page(s)")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["window_start"] = pd.to_datetime(df["window_start"], utc=True)
    return (df.drop_duplicates("window_start")
              .sort_values("window_start")
              .reset_index(drop=True))


def synthetic_windows(bars: pd.DataFrame,
                      start: datetime, end: datetime) -> pd.DataFrame:
    """Coinbase-only labels (close vs open).  No settlement averaging, basis ≈ 0."""
    first  = pd.Timestamp(start).ceil("15min")
    last   = pd.Timestamp(end) - pd.Timedelta(minutes=15)
    ws     = pd.date_range(first, last, freq="15min", tz="UTC")
    opens  = bars["Open"].reindex(ws).values
    closes = bars["Close"].reindex(ws + pd.Timedelta(minutes=14)).values
    df = pd.DataFrame({"window_start": ws, "strike": opens,
                       "yes": (closes > opens).astype(int),
                       "_close": closes})
    df = df.dropna().drop(columns="_close").reset_index(drop=True)
    df["expiration_value"] = np.nan
    print(f"  SYNTHETIC: {len(df)} windows")
    return df


# ── Sample construction (vectorised) ──────────────────────────────────────────

def build_samples(windows: pd.DataFrame, vb: V3Bars,
                  entry_minutes: list[int] = ENTRY_MINUTES) -> pd.DataFrame:
    """
    One row per (market, entry minute m).  Decision time T = W + m:
      spot      = Coinbase close of bar W+m-1 (price at T)
      t_close   = 15 - m,   t_elapsed = m
      t_idx     = grid index of T (bars [.., t_idx) are known)
    A row needs every bar of the window so far and RV coverage for every
    window in V3_RV_WINDOWS_MIN.
    """
    max_m = max(entry_minutes)
    if windows.empty or vb.n < max_m + 2:
        print("  SAMPLES: 0 rows (no windows or bar grid too short)")
        return pd.DataFrame(columns=SAMPLE_COLUMNS)

    ws  = pd.DatetimeIndex(pd.to_datetime(windows["window_start"], utc=True))
    off = np.asarray((ws - vb.start) / _MIN1, dtype=float)
    i0  = np.rint(off).astype(np.int64)
    if np.any(np.abs(off - i0) > 1e-9):
        raise ValueError("window starts are not minute-aligned with the bar grid")
    in_grid = (i0 >= 1) & (i0 + max_m <= vb.n)
    i0s     = np.where(in_grid, i0, 1)            # safe index for masked rows

    raw_ok  = (np.isfinite(vb.open_raw) & np.isfinite(vb.high_raw)
               & np.isfinite(vb.low_raw) & np.isfinite(vb.close_raw))
    raw_cnt = np.concatenate([[0], np.cumsum(raw_ok)])

    strike = windows["strike"].to_numpy(dtype=float)
    yes    = windows["yes"].to_numpy(dtype=int)
    ev     = (windows["expiration_value"].to_numpy(dtype=float)
              if "expiration_value" in windows.columns
              else np.full(len(windows), np.nan))

    frames = []
    for m in entry_minutes:
        t_idx = i0s + m
        ok = (in_grid
              & (raw_cnt[t_idx] - raw_cnt[i0s] == m)  # all bars of the window so far
              & vb.rv_ok(t_idx))
        k = np.nonzero(ok)[0]
        if len(k) == 0:
            continue
        frames.append(pd.DataFrame({
            "window_start":     ws[k],
            "minute":           m,
            "strike":           strike[k],
            "spot":             vb.close_raw[t_idx[k] - 1],
            "yes":              yes[k],
            "window_open":      vb.open_raw[i0s[k]],
            "t_close":          HORIZON_MINUTES - m,
            "t_elapsed":        float(m),
            "t_idx":            t_idx[k],
            "w_idx":            i0s[k],
            "fc_cell":          vb.cell[i0s[k]],
            "expiration_value": ev[k],
        }))

    if not frames:
        print(f"  SAMPLES: 0 rows ({len(windows)} markets skipped for missing history/bars)")
        return pd.DataFrame(columns=SAMPLE_COLUMNS)

    out = (pd.concat(frames, ignore_index=True)
             .sort_values(["window_start", "minute"], kind="mergesort")
             .reset_index(drop=True))
    n_mk = int(out["window_start"].nunique())
    print(f"  SAMPLES: {len(out)} rows from {n_mk} markets "
          f"({len(windows) - n_mk} markets skipped for missing history/bars)")
    return out


def market_weights(s: pd.DataFrame) -> np.ndarray:
    """1 / rows-in-market: each market contributes total weight 1."""
    n = s.groupby("window_start")["window_start"].transform("size").to_numpy(dtype=float)
    return 1.0 / n


# ── v3 features / prediction ──────────────────────────────────────────────────

def _assert_same_grid(s: pd.DataFrame, vb: V3Bars) -> None:
    """t_idx / w_idx are grid positions — make sure this is the grid they index."""
    w = s["w_idx"].to_numpy(dtype=int)
    if len(w) == 0:
        return
    if w.min() < 0 or w.max() >= vb.n or not bool(
            (vb.grid[w] == pd.DatetimeIndex(s["window_start"])).all()):
        raise ValueError("samples were built on a different V3Bars grid")


def v3_features(s: pd.DataFrame, vb: V3Bars, params: dict,
                P: np.ndarray | None = None) -> dict:
    _assert_same_grid(s, vb)
    st = vb.vol_state(s["t_idx"].to_numpy(dtype=int),
                      s["fc_cell"].to_numpy(dtype=int), params, P=P)
    spot   = s["spot"].to_numpy(dtype=float)
    strike = s["strike"].to_numpy(dtype=float)
    wo     = s["window_open"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_mom = np.where(wo > 0, np.log(spot / wo), np.nan)
    sigma_min = st["sigma_min"]
    return {
        "ok":        st["ok"],
        "sigma_min": sigma_min,
        "sigma15":   sigma_min * math.sqrt(HORIZON_MINUTES),
        "clamped":   st["var_clamped_hi"],
        "log_m":     np.log(spot / strike),
        "log_mom":   log_mom,
        "t_close":   s["t_close"].to_numpy(dtype=float),
        "t_elapsed": s["t_elapsed"].to_numpy(dtype=float),
    }


def predict_probs(s: pd.DataFrame, params: dict, vb: V3Bars) -> np.ndarray:
    f = v3_features(s, vb, params)
    if not f["ok"].all():
        raise RuntimeError(f"{(~f['ok']).sum()} rows lack v3 RV coverage")
    b_idx = v3_bucket_index(f["sigma15"], params["bucket_edges_raw"])
    p, _, _ = v3_probability(f["log_m"], f["log_mom"], f["t_close"],
                             f["t_elapsed"], f["sigma_min"], b_idx, params)
    return p


# ── Metrics ───────────────────────────────────────────────────────────────────

def row_log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def log_loss(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    return float(np.average(row_log_loss(y, p), weights=w))


def brier(y: np.ndarray, p: np.ndarray, w: np.ndarray | None = None) -> float:
    return float(np.average((p - y) ** 2, weights=w))


def reliability(y: np.ndarray, p: np.ndarray, n_bins: int = 10,
                w: np.ndarray | None = None) -> tuple[float, list[dict]]:
    w     = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    bins  = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    total = w.sum()
    table, ece = [], 0.0
    for i in range(n_bins):
        mask = bins == i
        if not mask.any():
            continue
        wb   = w[mask].sum()
        pred = float(np.dot(w[mask], p[mask]) / wb)
        real = float(np.dot(w[mask], y[mask]) / wb)
        ece += (wb / total) * abs(pred - real)
        table.append({"bin":  f"{i / n_bins:.1f}-{(i + 1) / n_bins:.1f}",
                      "n":    round(float(wb), 1),
                      "pred": round(pred, 4),
                      "real": round(real, 4)})
    return float(ece), table


def market_snapshot(s: pd.DataFrame,
                    minute: int = MARKET_SNAPSHOT_MINUTE) -> pd.DataFrame:
    """One row per market: the row whose minute is closest to `minute`."""
    d   = (s["minute"] - minute).abs()
    idx = d.groupby(s["window_start"]).idxmin()
    return s.loc[idx.values]


def score(s: pd.DataFrame, p: np.ndarray) -> dict:
    """
    Market-weighted metrics on ALL rows (each market weight 1 in total), plus
    a breakdown by minutes-to-close and the minute-7 snapshot score.
    """
    y = s["yes"].to_numpy(dtype=float)
    w = market_weights(s)
    ece, _ = reliability(y, p, w=w)
    out = {
        "log_loss": round(log_loss(y, p, w), 6),
        "brier":    round(brier(y, p, w), 6),
        "ece":      round(ece, 6),
        "n":        int(s["window_start"].nunique()),
        "n_rows":   int(len(s)),
    }
    tc = s["t_close"].to_numpy(dtype=float)
    groups = {"early (t>10m)": tc > 10, "mid (5-10m)": (tc > 5) & (tc <= 10),
              "late (t<=5m)": tc <= 5}
    out["by_t_close"] = {
        g: {"log_loss": round(log_loss(y[m], p[m], w[m]), 6),
            "brier":    round(brier(y[m], p[m], w[m]), 6),
            "rows":     int(m.sum())}
        for g, m in groups.items() if m.any()
    }
    snap_pos = s.index.get_indexer(market_snapshot(s).index)
    out["snapshot_m7"] = {"log_loss": round(log_loss(y[snap_pos], p[snap_pos]), 6),
                          "n": int(len(snap_pos))}
    return out


def paired_comparison(s: pd.DataFrame, p_cur: np.ndarray, p_cand: np.ndarray,
                      block: str = PAIRED_BLOCK) -> dict:
    """
    gain = mean over markets of (market loss baseline − market loss candidate),
    with a ratio-estimator standard error over time blocks so that vol-regime
    persistence across neighbouring markets doesn't overstate significance.
    """
    y = s["yes"].to_numpy(dtype=float)
    d_rows = row_log_loss(y, p_cur) - row_log_loss(y, p_cand)
    d = pd.Series(d_rows, index=s.index).groupby(s["window_start"]).mean()
    blocks = pd.DatetimeIndex(d.index).floor(block)
    g = d.groupby(blocks).agg(["sum", "count"])
    n = float(g["count"].sum())
    gain = float(g["sum"].sum() / n)
    B = len(g)
    if B > 1:
        resid = g["sum"] - gain * g["count"]
        se = float(math.sqrt(B / (B - 1) * float((resid ** 2).sum()) / n ** 2))
    else:
        se = float("nan")
    z = gain / se if se and se > 0 else float("nan")
    return {"gain": round(gain, 6), "se": round(se, 6), "z": round(z, 3),
            "n_markets": int(n), "n_blocks": int(B),
            "frac_markets_improved": round(float((d > 0).mean()), 4)}


def prediction_shift(p_cur: np.ndarray, p_cand: np.ndarray) -> dict:
    a = np.abs(np.asarray(p_cand) - np.asarray(p_cur))
    return {"mean": round(float(a.mean()), 5),
            "p95":  round(float(np.quantile(a, 0.95)), 5),
            "max":  round(float(a.max()), 5)}


# ── Stage 1: seasonality + HAR ────────────────────────────────────────────────

def fit_seasonal(vb: V3Bars, end_idx: int) -> dict:
    """s(cell) = mean|r| in cell / overall mean|r|, shrunk toward 1."""
    ok   = vb.valid[:end_idx]
    a    = np.abs(vb.r[:end_idx][ok])
    cell = vb.cell[:end_idx][ok]
    if len(a) < 10_000:
        raise RuntimeError(f"only {len(a)} valid 1-min returns for seasonality")
    overall = float(a.mean())
    sums    = np.bincount(cell, weights=a, minlength=48)
    counts  = np.bincount(cell, minlength=48).astype(float)
    raw     = np.where(counts > 0, sums / np.maximum(counts, 1.0) / overall, 1.0)
    k       = SEASONAL_SHRINK_MINUTES
    shrunk  = np.clip((counts * raw + k) / (counts + k), *SEASONAL_CLIP)
    return {
        "weekday": [round(float(x), 6) for x in shrunk[0::2]],
        "weekend": [round(float(x), 6) for x in shrunk[1::2]],
        "counts":  {"weekday": counts[0::2].astype(int).tolist(),
                    "weekend": counts[1::2].astype(int).tolist()},
    }


def fit_har(vb: V3Bars, P: np.ndarray, end_idx: int) -> dict:
    """OLS of log RV over the next 15 min on log RV_15/60/240/1440 (deseasonalised)."""
    minute_of = vb.grid.minute.to_numpy()
    j = np.nonzero(minute_of % 15 == 0)[0]
    j = j[j + 15 <= end_idx]

    feats, ok = [], np.ones(len(j), dtype=bool)
    for L in V3_RV_WINDOWS_MIN:
        rv, okL = vb.window_rv(P, j, L, math.ceil(V3_MIN_RV_COVERAGE * L))
        feats.append(rv)
        ok &= okL
    tgt, okT = vb.window_rv(P, j + 15, 15, HAR_MIN_TARGET_COUNT)
    ok &= okT
    if ok.sum() < 500:
        raise RuntimeError(f"only {ok.sum()} valid HAR origins")

    X = np.log(np.maximum(np.column_stack(feats)[ok], V3_RV_FLOOR))
    y = np.log(np.maximum(tgt[ok], V3_RV_FLOOR))
    A = np.column_stack([np.ones(len(y)), X])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    smear = float(np.mean(np.exp(resid)))
    return {
        "har_coef":  [round(float(c), 6) for c in coef],
        "har_smear": round(smear, 6),
        "diag": {"n": int(ok.sum()),
                 "r2": round(float(1 - resid.var() / y.var()), 4),
                 "resid_sd": round(float(resid.std()), 4)},
    }


def estimate_basis(train: pd.DataFrame, vb: V3Bars) -> dict:
    """
    Constant ln(Coinbase / CF SOLUSD_RTI).  Preferred: expiration_value (60-s
    RTI average over the final minute) vs the Coinbase typical price of bar
    W+14.  Fallback: floor_strike (60-s RTI average over the minute before
    the window) vs the Coinbase typical price of bar W-1.
    """
    typ = (vb.open_raw + vb.high_raw + vb.low_raw + vb.close_raw) / 4.0
    mk  = train.drop_duplicates("window_start")
    w   = mk["w_idx"].to_numpy(dtype=int)

    def _median(ref_idx, ref_val):
        ok = (ref_idx >= 0) & (ref_idx < vb.n)
        ri = np.clip(ref_idx, 0, vb.n - 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = np.log(typ[ri] / ref_val)
        b = b[ok & np.isfinite(b) & (np.abs(b) < BASIS_OUTLIER)]
        if len(b) == 0:
            return float("nan"), 0, float("nan")
        q1, q3 = np.quantile(b, [0.25, 0.75])
        return float(np.median(b)), int(len(b)), float(q3 - q1)

    ev_med, ev_n, ev_iqr = _median(w + 14, mk["expiration_value"].to_numpy(dtype=float))
    k_med,  k_n,  k_iqr  = _median(w - 1,  mk["strike"].to_numpy(dtype=float))

    if ev_n >= BASIS_MIN_MARKETS:
        basis, src = ev_med, "expiration_value"
    elif k_n >= BASIS_MIN_MARKETS:
        basis, src = k_med, "floor_strike"
    else:
        basis, src = 0.0, "none"
    basis = float(np.clip(basis, -BASIS_MAX_ABS, BASIS_MAX_ABS))
    return {"basis_log": round(basis, 8), "source": src,
            "expiration_value": {"median_bp": round(ev_med * 1e4, 3) if ev_n else None,
                                 "iqr_bp": round(ev_iqr * 1e4, 3) if ev_n else None,
                                 "n": ev_n},
            "floor_strike": {"median_bp": round(k_med * 1e4, 3) if k_n else None,
                             "iqr_bp": round(k_iqr * 1e4, 3) if k_n else None,
                             "n": k_n}}


# ── Stage 2: penalised weighted logistic ──────────────────────────────────────

def _fit_logit(X: np.ndarray, y: np.ndarray, w: np.ndarray,
               mu: np.ndarray, sd: np.ndarray,
               x0: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """
    MAP fit of P = sigmoid(X·θ):
        Σ w_i·[log(1+e^η) − y·η] + ½·Σ((θ−μ)/sd)²
    Convex, exact gradient → one L-BFGS-B run is enough.
    Returns (θ, weighted NLL without the prior term).
    """
    def f(theta):
        eta  = X @ theta
        nll  = float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta)))
        grad = X.T @ (w * (expit(eta) - y))
        dev  = (theta - mu) / sd
        return nll + 0.5 * float(dev @ dev), grad + dev / sd

    x0  = mu.copy() if x0 is None else np.asarray(x0, dtype=float)
    res = minimize(f, x0=x0, jac=True, method="L-BFGS-B", bounds=COEF_BOUNDS)
    theta = res.x
    eta   = X @ theta
    return theta, float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta)))


def _design(f: dict, basis: float, tau_off: float) -> np.ndarray:
    z, mom = v3_inputs(f["log_m"], f["log_mom"], f["t_close"], f["t_elapsed"],
                       f["sigma_min"], basis, tau_off)
    return np.column_stack([z, mom, np.ones(len(z))])


def load_stored_edges() -> list[float] | None:
    """Persisted edges, only if made for this product with the current sigma definition."""
    if not EDGES_FILE.exists():
        return None
    try:
        data = json.loads(EDGES_FILE.read_text())
        if data.get("product", COINBASE_PRODUCT) != COINBASE_PRODUCT:
            print(f"  EDGES: {EDGES_FILE.name} belongs to {data.get('product')!r} — ignoring")
            return None
        if data.get("sigma_definition") != V3_SIGMA_DEFINITION:
            print(f"  EDGES: {EDGES_FILE.name} was built for "
                  f"{data.get('sigma_definition', 'legacy sigma_raw')!r} — ignoring")
            return None
        edges = data.get("bucket_edges_raw", [])
        if len(edges) == len(BUCKET_QUANTILES):
            return [float(e) for e in edges]
    except Exception:
        pass
    return None


def ema_update_edges(stored: list[float], fresh: list[float],
                     alpha: float = EDGES_EMA_ALPHA) -> list[float]:
    return [round((1.0 - alpha) * s + alpha * f, 8) for s, f in zip(stored, fresh)]


def save_edges(edges: list[float], definition: str = V3_SIGMA_DEFINITION) -> None:
    tmp = EDGES_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(
        {"bucket_edges_raw": [float(e) for e in edges],
         "sigma_definition": definition,
         "product":          COINBASE_PRODUCT,
         "updated_at":       datetime.now(timezone.utc).isoformat()},
        indent=2,
    ))
    os.replace(tmp, EDGES_FILE)


def fit_calibration(train: pd.DataFrame, vb: V3Bars, end_idx: int,
                    stored_edges: list[float] | None = None,
                    verbose: bool = True) -> dict:
    """
    Fit all v3 parameters using only bars with grid index < end_idx and the
    markets in `train`.
    """
    log = print if verbose else (lambda *a, **k: None)

    # Stage 1a — seasonality
    seasonal = fit_seasonal(vb, end_idx)
    base = {"seasonal_vol": {"weekday": seasonal["weekday"],
                             "weekend": seasonal["weekend"]},
            "rv_windows_min": list(V3_RV_WINDOWS_MIN)}
    P = vb.prefix(base)

    # Stage 1b — HAR vol forecaster
    har = fit_har(vb, P, end_idx)
    base.update(har_coef=har["har_coef"], har_smear=har["har_smear"])
    log(f"\n  STAGE 1  seasonal: weekday {min(seasonal['weekday']):.2f}–"
        f"{max(seasonal['weekday']):.2f}  weekend {min(seasonal['weekend']):.2f}–"
        f"{max(seasonal['weekend']):.2f}")
    log(f"  STAGE 1  HAR coef={har['har_coef']}  smear={har['har_smear']:.3f}  "
        f"R²={har['diag']['r2']:.3f}  n={har['diag']['n']}")

    f = v3_features(train, vb, base, P=P)
    if not f["ok"].all():
        raise RuntimeError("training rows without RV coverage")
    y = train["yes"].to_numpy(dtype=float)
    w = market_weights(train)
    clamp_frac = float(np.average(f["clamped"], weights=w))
    if clamp_frac > 0:
        log(f"  STAGE 1  forecast hit the upper variance clamp on "
            f"{clamp_frac:.2%} of training weight (live bot PASSes there)")

    # Basis
    basis_info = estimate_basis(train, vb)
    basis = basis_info["basis_log"]
    log(f"  BASIS    ln(Coinbase/RTI) = {basis * 1e4:+.2f} bp  "
        f"(source={basis_info['source']}; EV median "
        f"{basis_info['expiration_value']['median_bp']} bp n="
        f"{basis_info['expiration_value']['n']}, strike median "
        f"{basis_info['floor_strike']['median_bp']} bp n="
        f"{basis_info['floor_strike']['n']})")

    # Stage 2a — profile the settlement horizon offset with the global model
    profile = []
    for off in TAU_OFFSET_GRID:
        theta, nll = _fit_logit(_design(f, basis, off), y, w,
                                GLOBAL_PRIOR_MU, GLOBAL_PRIOR_SD)
        pen = 0.5 * ((off - V3_THEORY_TAU_OFFSET) / TAU_PRIOR_SD) ** 2
        profile.append((off, nll, nll + pen))
    raw_off = min(profile, key=lambda r: r[1])[0]
    best_off, best_nll, _ = min(profile, key=lambda r: r[2])
    log("  TAU      profile NLL:  " + "  ".join(
        f"{o:+.2f}:{n:.2f}" for o, n, _ in profile))
    log(f"  TAU      data-only optimum {raw_off:+.3f}; with prior "
        f"N({V3_THEORY_TAU_OFFSET:+.3f}, {TAU_PRIOR_SD:.2f}²) → "
        f"tau_offset_min = {best_off:+.3f}")
    if best_off in (TAU_OFFSET_GRID[0], TAU_OFFSET_GRID[-1]):
        log("  TAU      WARNING: optimum at the edge of the grid even with the "
            "prior — check the settlement rules / bar timestamps")

    # Buckets
    sigma15 = f["sigma15"]
    fresh = [float(q) for q in np.quantile(sigma15, BUCKET_QUANTILES)]
    if stored_edges is not None:
        edges = ema_update_edges(stored_edges, fresh)
        log(f"  EDGES    EMA α={EDGES_EMA_ALPHA}: stored={[round(e, 6) for e in stored_edges]} "
            f"fresh={[round(e, 6) for e in fresh]}")
    else:
        edges = [round(e, 8) for e in fresh]
        log(f"  EDGES    fresh quantiles: {edges}")
    if any(b <= a for a, b in zip(edges, edges[1:])) or edges[0] <= 0:
        raise RuntimeError(f"degenerate sigma distribution; edges {edges}")

    # Stage 2b — global + shrunk per-bucket fits at the chosen offset
    X = _design(f, basis, best_off)
    g_theta, g_nll = _fit_logit(X, y, w, GLOBAL_PRIOR_MU, GLOBAL_PRIOR_SD)
    log(f"  FIT      global: z={g_theta[0]:.4f}  mom={g_theta[1]:+.4f}  "
        f"intercept={g_theta[2]:+.4f}")

    idx = v3_bucket_index(sigma15, edges)
    platts, counts, rows, thin = {}, {}, {}, []
    for i, label in enumerate(VOL_BUCKET_LABELS):
        mask = idx == i
        counts[label] = int(round(float(w[mask].sum())))
        rows[label]   = int(mask.sum())
        if mask.sum() == 0:
            theta = g_theta
        else:
            theta, _ = _fit_logit(X[mask], y[mask], w[mask],
                                  g_theta, BUCKET_PRIOR_SD, x0=g_theta)
        platts[label] = [round(float(v), 6) for v in theta]
        if counts[label] < MIN_BUCKET_MARKETS:
            thin.append(label)
        log(f"  FIT      {label:<9}: markets≈{counts[label]:>5}  "
            f"z={theta[0]:.4f}  mom={theta[1]:+.4f}  intercept={theta[2]:+.4f}"
            f"{'  [thin]' if counts[label] < MIN_BUCKET_MARKETS else ''}")

    return {
        "params_version":      PARAMS_VERSION,
        "product":             COINBASE_PRODUCT,
        "series":              KALSHI_SERIES,
        "sigma_definition":    V3_SIGMA_DEFINITION,
        "rv_windows_min":      list(V3_RV_WINDOWS_MIN),
        "seasonal_vol":        base["seasonal_vol"],
        "har_coef":            har["har_coef"],
        "har_smear":           har["har_smear"],
        "basis_log":           basis,
        "tau_offset_min":      round(float(best_off), 6),
        "bucket_edges_raw":    edges,
        "fresh_edges_raw":     [round(e, 8) for e in fresh],
        "platt_by_vol":        platts,
        "platt_global":        [round(float(v), 6) for v in g_theta],
        "bucket_counts_train": counts,
        "bucket_rows_train":   rows,
        "thin_buckets":        thin,
        "diagnostics": {
            "har": har["diag"],
            "seasonal_counts": seasonal["counts"],
            "basis": basis_info,
            "tau_profile": [[round(o, 4), round(n, 4), round(pn, 4)]
                            for o, n, pn in profile],
            "tau_offset_data_only": round(float(raw_off), 6),
            "global_nll": round(g_nll, 4),
            "var_clamp_frac_train": round(clamp_frac, 6),
        },
    }


def reference_params(candidate: dict) -> dict:
    """
    Random-walk benchmark on the candidate's own Stage-1 vol forecast and
    basis: P = sigmoid(1.702·z) ≈ Φ(z), no momentum, no intercept, theory
    settlement horizon.  It is the baseline when nothing is deployed yet —
    the Stage-2 fit has to be at least as good as "the vol model + a normal
    distribution" before it may trade.
    """
    ref = copy.deepcopy(candidate)
    ref.pop("test_metrics", None)
    theta = [PROBIT_SCALE, 0.0, 0.0]
    ref.update(version="reference-random-walk",
               tau_offset_min=V3_THEORY_TAU_OFFSET,
               platt_global=list(theta),
               platt_by_vol={b: list(theta) for b in VOL_BUCKET_LABELS},
               thin_buckets=[])
    return validate_calibration(ref)


# ── Consistency check: vectorised training features == live code path ───────

def consistency_check_v3(test: pd.DataFrame, bars: pd.DataFrame, vb: V3Bars,
                         params: dict, n: int = 25) -> None:
    sub = test.sample(min(n, len(test)), random_state=0)
    vec = predict_probs(sub, params, vb)
    for r, pv in zip(sub.itertuples(index=False), vec):
        T   = pd.Timestamp(r.window_start) + pd.Timedelta(minutes=int(r.minute))
        res = v3_model_from_bars(bars, T, r.window_start, float(r.spot),
                                 float(r.strike), float(r.t_close),
                                 float(r.t_elapsed), params)
        if abs(res["prob"] - pv) > 1e-8:
            raise AssertionError(
                f"v3 train/live mismatch: vectorised={pv:.10f} "
                f"live={res['prob']:.10f}  window={r.window_start} m={r.minute}")
    print(f"  CONSISTENCY: {len(sub)} rows — live path matches training features")


# ── Walk-forward validation ────────────────────────────────────────────────────

def walk_forward_score(samples: pd.DataFrame, vb: V3Bars,
                       n_folds: int = 4) -> list[dict]:
    uniq      = np.sort(samples["window_start"].unique())
    fold_size = len(uniq) // n_folds
    results   = []
    for fold in range(1, n_folds):
        train_cut = pd.Timestamp(uniq[fold * fold_size])
        test_cut  = pd.Timestamp(uniq[min((fold + 1) * fold_size, len(uniq) - 1)])
        train = samples[samples["window_start"] < train_cut]
        test  = samples[(samples["window_start"] >= train_cut)
                        & (samples["window_start"] < test_cut)]
        if len(train) < MIN_TOTAL_SAMPLES or len(test) < MIN_TEST_SAMPLES:
            continue
        try:
            fitted = fit_calibration(train, vb, vb.index_of(train_cut),
                                     stored_edges=None, verbose=False)
            params = validate_calibration({**fitted, "version": f"wf-fold{fold}"})
            sc = score(test, predict_probs(test, params, vb))
            sc.update(fold=fold,
                      train_markets=int(train["window_start"].nunique()),
                      test_markets=int(test["window_start"].nunique()),
                      tau_offset=params["tau_offset_min"],
                      z_coef=params["platt_global"][0])
            results.append(sc)
            print(f"  WF fold {fold}: train={sc['train_markets']}  "
                  f"test={sc['test_markets']}  ll={sc['log_loss']:.5f}  "
                  f"ece={sc['ece']:.5f}  tau_off={sc['tau_offset']:+.2f}  "
                  f"z={sc['z_coef']:.3f}")
        except Exception as e:
            print(f"  WF fold {fold}: FAILED ({e})")
    return results


# ── Orchestration ─────────────────────────────────────────────────────────────

def run_calibration(
    start: datetime,
    end: datetime,
    labels: str = "kalshi",
    test_start: datetime | None = None,
    test_frac: float = 0.2,
    bars_csv: str | None = None,
    refresh_cache: bool = False,
    do_walk_forward: bool = False,
    update_edges: bool = False,
) -> dict:
    """
    update_edges: write the EMA-updated edges to EDGES_FILE after fitting.
    Normally False — the deploy paths save edges only on actual deployment.
    """
    print(f"\nCALIBRATION v3  {COINBASE_PRODUCT} / {KALSHI_SERIES}  "
          f"{start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M} UTC  labels={labels}")

    bar_start = start - timedelta(days=BAR_HISTORY_DAYS)
    bars = (load_bars_csv(bars_csv) if bars_csv
            else load_coinbase_1m(bar_start, end, refresh=refresh_cache))
    bars = bars[(bars.index >= bar_start) & (bars.index < end)]
    if bars.empty:
        raise RuntimeError(f"no {COINBASE_PRODUCT} bars in the requested range")
    med = float(bars["Close"].median())
    print(f"  BARS: {len(bars)} 1-min bars  {bars.index[0]} → {bars.index[-1]}  "
          f"median close={med:.4f}")
    vb = V3Bars(bars)

    if labels == "kalshi":
        windows = fetch_kalshi_settled(start, end)
        if len(windows) < MIN_KALSHI_MARKETS:
            raise RuntimeError(f"only {len(windows)} settled Kalshi markets — "
                               f"retry with --labels synthetic")
        ratio = float(windows["strike"].median()) / med
        if not (0.8 < ratio < 1.25):
            raise RuntimeError(
                f"strike/bar price ratio {ratio:.3f}: bars are not the underlying "
                f"of {KALSHI_SERIES} (wrong product?)")
    elif labels == "synthetic":
        windows = synthetic_windows(bars, start, end)
    else:
        raise ValueError(f"unknown labels mode {labels!r}")

    current   = edge.load_calibration(force=True)
    bootstrap = current is None
    if bootstrap:
        print(f"  CURRENT: no valid {COINBASE_PRODUCT}/{KALSHI_SERIES} calibration "
              f"deployed — BOOTSTRAP (baseline = random-walk reference)")
    else:
        print(f"  CURRENT: '{current['version']}'")

    samples = build_samples(windows, vb)
    if len(samples) < MIN_TOTAL_SAMPLES:
        raise RuntimeError(f"only {len(samples)} samples — need ≥ {MIN_TOTAL_SAMPLES}")

    if test_start is not None:
        cut = pd.Timestamp(test_start).ceil("15min")
    else:
        uniq = np.sort(samples["window_start"].unique())
        cut  = pd.Timestamp(uniq[int(len(uniq) * (1 - test_frac))])
    train = samples[samples["window_start"] < cut]
    test  = samples[samples["window_start"] >= cut]
    if len(train) < MIN_TOTAL_SAMPLES or len(test) < MIN_TEST_SAMPLES:
        raise RuntimeError(f"split too small: train={len(train)} test={len(test)}")
    print(f"  SPLIT: train={len(train)} rows / {train['window_start'].nunique()} markets  "
          f"test={len(test)} rows / {test['window_start'].nunique()} markets  (cut {cut})")
    cut_idx = vb.index_of(cut)

    stored_edges = load_stored_edges()
    print(f"  EDGES: {'loaded from ' + EDGES_FILE.name if stored_edges else 'no usable stored file — fresh quantiles'}")

    wf_results = []
    if do_walk_forward:
        print("\n── Walk-forward validation ────────────────────────────────")
        wf_results = walk_forward_score(train, vb)

    fitted    = fit_calibration(train, vb, cut_idx, stored_edges=stored_edges)
    candidate = validate_calibration({
        **fitted,
        "version":          f"fit-v3-sol-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}",
        "fitted_at":        datetime.now(timezone.utc).isoformat(),
        "labels":           labels,
        "settlement_index": SETTLEMENT_INDEX,
        "train_range":      [str(train["window_start"].min()), str(train["window_start"].max())],
        "test_range":       [str(test["window_start"].min()), str(test["window_start"].max())],
        "n_train":          int(len(train)),
        "n_test":           int(len(test)),
    })
    consistency_check_v3(test, bars, vb, candidate)

    baseline = reference_params(candidate) if bootstrap else current
    p_cand = predict_probs(test, candidate, vb)
    p_base = predict_probs(test, baseline, vb)
    cand_score = score(test, p_cand)
    base_score = score(test, p_base)
    paired     = paired_comparison(test, p_base, p_cand)
    shift      = prediction_shift(p_base, p_cand)
    _, rel_table = reliability(test["yes"].to_numpy(dtype=float), p_cand,
                               w=market_weights(test))
    candidate["test_metrics"] = {
        "candidate":        cand_score,
        "current":          base_score,
        "current_version":  baseline["version"],
        "bootstrap":        bootstrap,
        "paired":           paired,
        "prediction_shift": shift,
    }

    if update_edges:
        save_edges(candidate["bucket_edges_raw"])
        print(f"  EDGES: written to {EDGES_FILE.name}")

    return {
        "candidate":        candidate,
        "current":          baseline,
        "bootstrap":        bootstrap,
        "candidate_score":  cand_score,
        "current_score":    base_score,
        "paired":           paired,
        "prediction_shift": shift,
        "reliability":      rel_table,
        "walk_forward":     wf_results,
        "labels":           labels,
        "train":            train,
        "test":             test,
        "stored_edges":     stored_edges,
        "bars":             bars,
        "vb":               vb,
    }


# ── Promotion gates (shared with refit_calibration.py) ────────────────────────

def evaluate_gates(result: dict,
                   min_improvement: float = DEFAULT_MIN_IMPROVEMENT,
                   min_z: float = DEFAULT_MIN_Z,
                   max_param_jump: float = DEFAULT_MAX_PARAM_JUMP,
                   max_pred_shift: float = DEFAULT_MAX_PRED_SHIFT,
                   bootstrap_max_ece: float = DEFAULT_BOOTSTRAP_MAX_ECE) -> dict:
    """
    Normal (a SOL v3 file is deployed):
      improvement     paired gain ≥ min_improvement AND block z ≥ min_z
      stability       every bucket's z_coef within ±max_param_jump of the
                      deployed value, and p95 |Δp| on the holdout ≤ max_pred_shift
      bucket_support  no thin bucket (< MIN_BUCKET_MARKETS effective markets)
    Bootstrap (nothing deployed; baseline = random-walk reference):
      improvement     gain ≥ −min_improvement (not worse than the reference)
      calibration     holdout ECE ≤ bootstrap_max_ece
      bucket_support  as above
    """
    cand, base = result["candidate"], result["current"]
    pr, sh     = result["paired"], result["prediction_shift"]
    cs         = result["candidate_score"]
    bootstrap  = bool(result.get("bootstrap"))
    gates: dict = {}
    jumps: dict = {}

    if bootstrap:
        gates["improvement"] = {
            "pass": pr["gain"] >= -min_improvement,
            "detail": (f"gain vs random-walk reference {pr['gain']:+.5f} ± {pr['se']:.5f} "
                       f"(need ≥ {-min_improvement:+.5f})"),
        }
        gates["calibration"] = {
            "pass": cs["ece"] <= bootstrap_max_ece,
            "detail": f"holdout ECE {cs['ece']:.4f} (need ≤ {bootstrap_max_ece})",
        }
    else:
        z = pr["z"]
        z_ok = isinstance(z, (int, float)) and math.isfinite(z) and z >= min_z
        gates["improvement"] = {
            "pass": pr["gain"] >= min_improvement and z_ok,
            "detail": (f"paired gain {pr['gain']:+.5f} ± {pr['se']:.5f}, z={z:+.2f} "
                       f"(need ≥ {min_improvement} and z ≥ {min_z})"),
        }
        for b in VOL_BUCKET_LABELS:
            cur_z  = float(base["platt_by_vol"][b][0])
            cand_z = float(cand["platt_by_vol"][b][0])
            jumps[b] = cand_z / cur_z - 1.0 if cur_z > 1e-6 else 0.0
        worst     = max(jumps, key=lambda b: abs(jumps[b]))
        jump_ok   = abs(jumps[worst]) <= max_param_jump
        shift_ok  = sh["p95"] <= max_pred_shift
        gates["stability"] = {
            "pass": jump_ok and shift_ok,
            "detail": (f"largest z_coef change {jumps[worst]:+.1%} in '{worst}' "
                       f"(limit ±{max_param_jump:.0%}); p95 |Δp| {sh['p95']:.4f} "
                       f"(limit {max_pred_shift})"),
        }

    thin = cand.get("thin_buckets", [])
    gates["bucket_support"] = {
        "pass": not thin,
        "detail": (f"all buckets ≥ {MIN_BUCKET_MARKETS} markets" if not thin
                   else f"thin buckets (< {MIN_BUCKET_MARKETS} markets): {thin}"),
    }

    counts = cand.get("bucket_counts_train", {})
    near_thin = [b for b in VOL_BUCKET_LABELS
                 if b not in thin and counts.get(b, 0) < NEAR_THIN_MARKETS]
    return {
        "gates":         gates,
        "all_pass":      all(g["pass"] for g in gates.values()),
        "bootstrap":     bootstrap,
        "log_loss_gain": pr["gain"],
        "param_jumps":   jumps,
        "near_thin":     near_thin,
    }


def print_gates(decision: dict) -> None:
    tag = " (BOOTSTRAP — no SOL calibration deployed yet)" if decision["bootstrap"] else ""
    print(f"\n── Promotion gates{tag} ──────────────────────────")
    for name, g in decision["gates"].items():
        print(f"  [{'PASS' if g['pass'] else 'FAIL'}] {name:<15} {g['detail']}")
    if decision["near_thin"]:
        print(f"  ⚠  near-thin buckets (< {NEAR_THIN_MARKETS} markets): "
              f"{decision['near_thin']}")


# ── Persistence ───────────────────────────────────────────────────────────────

def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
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
            f"calibration_params_"
            f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json")
        shutil.copy2(CALIBRATION_FILE, backup)
    write_json_atomic(CALIBRATION_FILE, params)
    return backup


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_report(result: dict) -> None:
    cs, cu    = result["candidate_score"], result["current_score"]
    cand, cur = result["candidate"], result["current"]
    pr, sh    = result["paired"], result["prediction_shift"]
    base_name = ("reference (random walk)" if result.get("bootstrap")
                 else f"current ({cur['version'][:18]})")

    print("\n── Held-out performance (all rows, each market weight 1) ─────")
    print(f"  {'':30}{'log_loss':>10}{'brier':>10}{'ece':>9}{'mkts':>7}{'m7 ll':>10}")
    for name, sc in ((base_name, cu), ("candidate (v3)", cs)):
        print(f"  {name:<30}{sc['log_loss']:>10.5f}{sc['brier']:>10.5f}"
              f"{sc['ece']:>9.4f}{sc['n']:>7}{sc['snapshot_m7']['log_loss']:>10.5f}")
    print(f"  paired gain (baseline − candidate): {pr['gain']:+.5f} ± {pr['se']:.5f}  "
          f"z={pr['z']:+.2f}  ({pr['n_blocks']} × {PAIRED_BLOCK} blocks, "
          f"{pr['frac_markets_improved']:.0%} of markets improved)")
    print(f"  prediction shift |p_cand − p_base|: mean={sh['mean']:.4f}  "
          f"p95={sh['p95']:.4f}  max={sh['max']:.4f}")

    print("\n  by minutes-to-close (log_loss):")
    for g in cs["by_t_close"]:
        c_ll = cu["by_t_close"].get(g, {}).get("log_loss", float("nan"))
        print(f"    {g:<15} baseline={c_ll:.5f}  candidate="
              f"{cs['by_t_close'][g]['log_loss']:.5f}  "
              f"rows={cs['by_t_close'][g]['rows']}")

    d = cand["diagnostics"]
    har_names = ["b0"] + [f"RV{L}" for L in cand["rv_windows_min"]]
    print("\n── Candidate parameters (v3, SOL) ────────────────────────────")
    print("  HAR " + "  ".join(f"{n}={c:+.4f}" for n, c in zip(har_names, cand["har_coef"]))
          + f"  smear={cand['har_smear']:.3f}  R²={d['har']['r2']}"
          + f"  persistence Σb={sum(cand['har_coef'][1:]):.3f}")
    print(f"  seasonal weekday: {' '.join(f'{x:.2f}' for x in cand['seasonal_vol']['weekday'])}")
    print(f"  seasonal weekend: {' '.join(f'{x:.2f}' for x in cand['seasonal_vol']['weekend'])}")
    print(f"  basis = {cand['basis_log'] * 1e4:+.2f} bp ({d['basis']['source']})   "
          f"tau_offset = {cand['tau_offset_min']:+.3f} min   "
          f"var-clamp share = {d.get('var_clamp_frac_train', 0):.2%}")
    print(f"  {'bucket':<11}{'markets':>8}{'z_coef':>9}{'mom':>9}{'intercept':>11}")
    for b in VOL_BUCKET_LABELS:
        e = cand["platt_by_vol"][b]
        tag = "  [thin]" if b in cand.get("thin_buckets", []) else ""
        print(f"  {b:<11}{cand['bucket_counts_train'][b]:>8}{e[0]:>9.4f}"
              f"{e[1]:>9.4f}{e[2]:>11.4f}{tag}")
    g = cand["platt_global"]
    print(f"  {'global':<11}{'':>8}{g[0]:>9.4f}{g[1]:>9.4f}{g[2]:>11.4f}")
    print(f"  bucket edges (σ per 15 min): {[round(e, 6) for e in cand['bucket_edges_raw']]}")

    if result.get("walk_forward"):
        print("\n── Walk-forward (inside the training window) ────────────────")
        for r in result["walk_forward"]:
            print(f"  fold {r['fold']}: train={r['train_markets']} test={r['test_markets']} "
                  f"ll={r['log_loss']:.5f} ece={r['ece']:.4f} "
                  f"tau_off={r['tau_offset']:+.2f} z={r['z_coef']:.3f}")

    print("\n── Candidate reliability on holdout (market-weighted) ───────")
    for r in result["reliability"]:
        bar = "▓" * int(abs(r["pred"] - r["real"]) * 200)
        print(f"  {r['bin']}  n={r['n']:>7.1f}  pred={r['pred']:.3f}  "
              f"real={r['real']:.3f}  {bar}")


def _parse_date(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=f"Fit v3 calibration for edge.py ({COINBASE_PRODUCT} / {KALSHI_SERIES})")
    ap.add_argument("--days",              type=int,   default=60)
    ap.add_argument("--start",             type=str)
    ap.add_argument("--end",               type=str)
    ap.add_argument("--labels",            choices=["kalshi", "synthetic"], default="kalshi")
    ap.add_argument("--test-frac",         type=float, default=0.2)
    ap.add_argument("--bars-csv",          type=str)
    ap.add_argument("--refresh-cache",     action="store_true")
    ap.add_argument("--write",             action="store_true",
                    help="deploy if the promotion gates pass (also updates the edges file)")
    ap.add_argument("--min-improvement",   type=float, default=DEFAULT_MIN_IMPROVEMENT)
    ap.add_argument("--min-z",             type=float, default=DEFAULT_MIN_Z)
    ap.add_argument("--max-param-jump",    type=float, default=DEFAULT_MAX_PARAM_JUMP)
    ap.add_argument("--max-pred-shift",    type=float, default=DEFAULT_MAX_PRED_SHIFT)
    ap.add_argument("--bootstrap-max-ece", type=float, default=DEFAULT_BOOTSTRAP_MAX_ECE)
    ap.add_argument("--force",             action="store_true",
                    help="with --write: deploy regardless of gates (also allows "
                         "synthetic-label fits)")
    ap.add_argument("--walk-forward",      action="store_true")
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
        update_edges=False,
    )
    print_report(result)
    decision = evaluate_gates(result, args.min_improvement, args.min_z,
                              args.max_param_jump, args.max_pred_shift,
                              args.bootstrap_max_ece)
    print_gates(decision)

    write_json_atomic(CANDIDATE_FILE, result["candidate"])
    print(f"\nCandidate written to {CANDIDATE_FILE.name}")

    if args.write:
        if args.labels != "kalshi" and not args.force:
            print("NOT deployed: fitted on synthetic labels (no settlement averaging, "
                  "no RTI basis).  Use --force to deploy anyway.")
        elif decision["all_pass"] or args.force:
            backup = deploy_calibration(result["candidate"])
            save_edges(result["candidate"]["bucket_edges_raw"])
            print(f"DEPLOYED → {CALIBRATION_FILE.name}"
                  f"{f'  (backup: {backup.name})' if backup else ''}"
                  f"{'  [forced]' if args.force and not decision['all_pass'] else ''}")
            print(f"EDGES updated → {EDGES_FILE.name}")
        else:
            failed = [n for n, g in decision["gates"].items() if not g["pass"]]
            print(f"NOT deployed: gate(s) failed: {failed}.  Use --force to override.")


if __name__ == "__main__":
    main()