"""
calibration.py

Fits the model's calibration constants from history and writes them to
calibration_params.json, which edge.py hot-loads (a running live_trading.py
picks up the new file on its next signal — no restart).

What it fits (on a temporal TRAIN split, scored on a later TEST split):
    bucket_edges_raw     20/40/60/80th percentiles of sigma_raw → 5 vol regimes
    vol_scale_by_bucket  per-regime multiplier on sigma_raw minimising log-loss
    platt_by_vol         per-regime Platt (slope, intercept) on top of that
    platt_global         same fit on all regimes (fallback)

Fitting order matters: vol scale and Platt slope both stretch probabilities,
so they're fitted sequentially (scale first, then Platt corrects what's left)
rather than jointly, which would be poorly identified.

Data:
    Features : Coinbase BTC-USD 1-minute candles (public API, cached per day
               under data_cache/coinbase_1m/), or your own file via --bars-csv.
    Labels   : --labels kalshi     real settled KXBTC15M markets: true strike
                                   (floor_strike) and true result. Default.
               --labels synthetic  strike = BTC open at window start,
                                   YES = BTC close at window end > strike.
                                   Use when Kalshi history is unavailable.

    Every market produces one sample per live entry minute (2..12), built the
    way edge.py sees it at that moment in live: 48 completed 15-min bars plus
    the partial current bar, spot = last complete 1-min close, remaining time
    = 16 - minute. A consistency check asserts the vectorised predictions here
    match edge.py's own functions exactly.

Usage:
    python calibration.py --days 90                      # fit + report, writes candidate only
    python calibration.py --days 90 --write              # also deploy if it beats current params
    python calibration.py --start 2026-06-01 --end 2026-09-01
    python calibration.py --bars-csv btc_1m.csv --labels synthetic --write

Caveats:
    • Coinbase is not the CF Benchmarks index Kalshi settles on. With
      --labels kalshi the outcomes are exact; only the features use Coinbase.
    • The 11 samples per market are strongly correlated, so effective sample
      size is roughly the number of markets, not the number of rows.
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
    CALIBRATION_FILE, KALSHI_SERIES, T_DOF, TOTAL_MINUTES, VOL_BUCKET_LABELS,
    VOL_LONG_BARS, compute_vol_components, kalshi_get, parse_time,
    resample_to_15m, validate_calibration,
)

# ── Config ────────────────────────────────────────────────────────────────────

CACHE_DIR      = ROOT / "data_cache" / "coinbase_1m"
HISTORY_DIR    = ROOT / "calibration_history"
CANDIDATE_FILE = ROOT / "calibration_candidate.json"

COINBASE_CANDLES_URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"

ENTRY_MINUTES       = list(range(2, 13))  # live trades at W+2:02 … W+12:02
DECISION_LAG_MIN    = 0.1                 # download + compute time after the minute mark
MIN_BUCKET_SAMPLES  = 500                 # below this, a bucket falls back to global params
MIN_TOTAL_SAMPLES   = 2000
BUCKET_QUANTILES    = [0.2, 0.4, 0.6, 0.8]
SCALE_BOUNDS        = (0.3, 3.0)
PLATT_SLOPE_BOUNDS  = (0.1, 5.0)
PLATT_INTER_BOUNDS  = (-2.0, 2.0)
EPS                 = 1e-6


# ── Data: BTC 1-minute bars ───────────────────────────────────────────────────

def _fetch_coinbase_range(start: datetime, end: datetime) -> pd.DataFrame:
    """Coinbase returns ≤300 candles per call, newest first."""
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
        time.sleep(0.12)   # stay well under the public rate limit

    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame(rows, columns=["time", "Low", "High", "Open", "Close", "Volume"])
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    df = df.drop_duplicates("time").set_index("time").sort_index()
    df = df[(df.index >= start) & (df.index < end)]
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def load_coinbase_1m(start: datetime, end: datetime, refresh: bool = False) -> pd.DataFrame:
    """Fetch BTC 1-min bars with a per-day disk cache (today is never cached)."""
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
    """Load user-supplied 1-min bars. First column = timestamp; needs OHLC columns."""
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
    """Settled KXBTC15M markets with their true strike and result."""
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
    """Approximate labels from BTC bars alone."""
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


# ── Sample construction (mirrors live exactly) ────────────────────────────────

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
        k = int(t15.searchsorted(W))          # completed bars strictly before W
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
            records.append((W, m, float(row.strike), float(spot),
                            TOTAL_MINUTES - m - DECISION_LAG_MIN,
                            comps["sigma_raw"], comps["sigma_unc"], int(row.yes)))

    out = pd.DataFrame(records, columns=["window_start", "minute", "strike", "spot",
                                         "t_minutes", "sigma_raw", "sigma_unc", "yes"])
    print(f"  SAMPLES: {len(out)} from {out['window_start'].nunique() if len(out) else 0} "
          f"markets ({skipped} markets skipped for missing history)")
    return out


# ── Vectorised model (must match edge.py) ─────────────────────────────────────

def raw_probs(S, K, T, sigma_raw, scale) -> np.ndarray:
    time_scale = np.sqrt(np.maximum(T, 1.0) / TOTAL_MINUTES)
    d2 = np.log(S / K) / (sigma_raw * scale * time_scale)
    return np.clip(student_t.cdf(d2, df=T_DOF), EPS, 1 - EPS)


def bucket_index(sigma_raw, edges) -> np.ndarray:
    # Same rule as edge.assign_vol_bucket: first edge where sigma < edge.
    return np.searchsorted(np.asarray(edges), sigma_raw, side="right")


def predict_probs(s: pd.DataFrame, params: dict) -> np.ndarray:
    idx = bucket_index(s["sigma_raw"].values, params["bucket_edges_raw"])
    out = np.empty(len(s))
    for i, label in enumerate(VOL_BUCKET_LABELS):
        mask = idx == i
        if not mask.any():
            continue
        rp = raw_probs(s["spot"].values[mask], s["strike"].values[mask],
                       s["t_minutes"].values[mask], s["sigma_raw"].values[mask],
                       params["vol_scale_by_bucket"][label])
        a, b = params["platt_by_vol"][label]
        out[mask] = np.clip(expit(a * logit(rp) + b), EPS, 1 - EPS)
    return out


def consistency_check(s: pd.DataFrame, params: dict, n: int = 25) -> None:
    """Assert the vectorised path above equals edge.py's live functions."""
    sub  = s.sample(min(n, len(s)), random_state=0)
    vec  = predict_probs(sub, params)
    for (_, r), pv in zip(sub.iterrows(), vec):
        bucket = edge.assign_vol_bucket(r.sigma_raw, params)
        ts     = math.sqrt(max(r.t_minutes, 1.0) / TOTAL_MINUTES)
        sig    = r.sigma_raw * edge.get_vol_scale(bucket, params) * ts
        live, _ = edge.bs_binary_prob_15m(r.spot, r.strike, sig, bucket, params)
        if abs(live - pv) > 1e-9:
            raise AssertionError(f"calibration/live mismatch: {pv} vs {live} on {dict(r)}")


# ── Metrics ───────────────────────────────────────────────────────────────────

def log_loss(y, p) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    return float(np.mean((p - y) ** 2))


def reliability(y, p, n_bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error and a per-bin table."""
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

def fit_scale(s: pd.DataFrame) -> float:
    S, K, T, sig, y = (s[c].values for c in ("spot", "strike", "t_minutes", "sigma_raw", "yes"))
    res = minimize_scalar(lambda k: log_loss(y, raw_probs(S, K, T, sig, k)),
                          bounds=SCALE_BOUNDS, method="bounded", options={"xatol": 1e-4})
    return float(res.x)


def fit_platt(s: pd.DataFrame, scale: float) -> tuple[float, float]:
    rp = raw_probs(s["spot"].values, s["strike"].values, s["t_minutes"].values,
                   s["sigma_raw"].values, scale)
    x, y = logit(rp), s["yes"].values.astype(float)
    res = minimize(lambda ab: log_loss(y, expit(ab[0] * x + ab[1])), x0=[1.0, 0.0],
                   method="L-BFGS-B", bounds=[PLATT_SLOPE_BOUNDS, PLATT_INTER_BOUNDS])
    return float(res.x[0]), float(res.x[1])


def fit_calibration(train: pd.DataFrame) -> dict:
    edges = [float(q) for q in np.quantile(train["sigma_raw"].values, BUCKET_QUANTILES)]
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise RuntimeError(f"degenerate vol distribution, bucket edges not increasing: {edges}")

    g_scale = fit_scale(train)
    g_platt = fit_platt(train, g_scale)
    print(f"  FIT global: scale={g_scale:.4f}  platt=({g_platt[0]:.4f}, {g_platt[1]:+.4f})")

    idx = bucket_index(train["sigma_raw"].values, edges)
    scales, platts, counts, fallbacks = {}, {}, {}, []
    for i, label in enumerate(VOL_BUCKET_LABELS):
        sub = train[idx == i]
        counts[label] = int(len(sub))
        if len(sub) < MIN_BUCKET_SAMPLES:
            scales[label], platts[label] = g_scale, list(g_platt)
            fallbacks.append(label)
            print(f"  FIT {label:<9}: n={len(sub):>6}  → too few, using global")
            continue
        sc = fit_scale(sub)
        pa = fit_platt(sub, sc)
        scales[label], platts[label] = sc, [pa[0], pa[1]]
        print(f"  FIT {label:<9}: n={len(sub):>6}  scale={sc:.4f}  "
              f"platt=({pa[0]:.4f}, {pa[1]:+.4f})")

    return {
        "bucket_edges_raw":    edges,
        "vol_scale_by_bucket": scales,
        "platt_by_vol":        platts,
        "platt_global":        list(g_platt),
        "global_vol_scale":    g_scale,
        "bucket_counts_train": counts,
        "fallback_buckets":    fallbacks,
    }


# ── Orchestration ─────────────────────────────────────────────────────────────

def run_calibration(
    start: datetime,
    end: datetime,
    labels: str = "kalshi",
    test_start: datetime | None = None,
    test_frac: float = 0.3,
    bars_csv: str | None = None,
    refresh_cache: bool = False,
) -> dict:
    """
    Fit a candidate on [start, test_start) and score it — and the currently
    deployed params — on [test_start, end). If test_start is None, the last
    `test_frac` of markets (by time) is the test set.
    """
    print(f"\nCALIBRATION  {start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M} UTC  labels={labels}")

    # One extra day of bars before `start` so the first window has 48 bars of history.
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
                f"only {len(windows)} settled Kalshi markets returned — history may not be "
                f"available that far back. Retry with --labels synthetic.")
    elif labels == "synthetic":
        windows = synthetic_windows(bars, start, end)
    else:
        raise ValueError(f"unknown labels mode {labels!r}")

    samples = build_samples(bars, windows)
    if len(samples) < MIN_TOTAL_SAMPLES:
        raise RuntimeError(f"only {len(samples)} samples — need ≥ {MIN_TOTAL_SAMPLES}")

    # Temporal split by market, never by row, so a market is never on both sides.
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

    current = edge.load_calibration(force=True)
    cand_score = score(test, candidate)
    curr_score = score(test, current)
    _, rel_table = reliability(test["yes"].values.astype(float), predict_probs(test, candidate))
    candidate["test_metrics"] = {"candidate": cand_score, "current": curr_score,
                                 "current_version": current["version"]}

    return {"candidate": candidate, "current": current,
            "candidate_score": cand_score, "current_score": curr_score,
            "reliability": rel_table, "train": train, "test": test}


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (datetime, pd.Timestamp)):
        return o.isoformat()
    return str(o)


def write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default))
    os.replace(tmp, path)   # readers never see a half-written file


def deploy_calibration(params: dict) -> Path | None:
    """Back up the current file, then atomically replace it. Returns backup path."""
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

    print("\n── Candidate vs current, per bucket ──────────────────────")
    for b in VOL_BUCKET_LABELS:
        print(f"  {b:<9}  scale {cur['vol_scale_by_bucket'][b]:.4f} → "
              f"{cand['vol_scale_by_bucket'][b]:.4f}   "
              f"platt ({cur['platt_by_vol'][b][0]:.3f},{cur['platt_by_vol'][b][1]:+.3f}) → "
              f"({cand['platt_by_vol'][b][0]:.3f},{cand['platt_by_vol'][b][1]:+.3f})")
    print(f"  edges (raw) {[round(e, 6) for e in cur['bucket_edges_raw']]} →\n"
          f"              {[round(e, 6) for e in cand['bucket_edges_raw']]}")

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
    args = ap.parse_args()

    end   = _parse_date(args.end) if args.end else datetime.now(timezone.utc)
    start = _parse_date(args.start) if args.start else end - timedelta(days=args.days)

    result = run_calibration(start, end, labels=args.labels, test_frac=args.test_frac,
                             bars_csv=args.bars_csv, refresh_cache=args.refresh_cache)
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