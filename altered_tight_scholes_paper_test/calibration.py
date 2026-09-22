"""
backtest_v4.py

Extends v3 with per-volatility-bucket Platt calibration.

Problem solved:
    A single global Platt slope is sensitive to which vol regime dominates
    the train set. Low-vol periods compress raw_prob toward 50%, requiring
    a high slope. High-vol periods spread raw_prob out, requiring a lower
    slope. One number can't be right for both, so small data updates that
    shift the regime mix cause large slope swings.

Solution:
    Fit separate (slope, intercept) pairs for 5 vol buckets defined by
    sigma_scaled quintiles on the TRAIN set. The bucket edges are fixed
    on train and applied consistently to validate/test — no leakage.
    In live trading, edge.py looks up the current sigma_scaled, finds
    which bucket it falls into, and uses that bucket's constants.

Output:
    Prints a paste-ready PLATT_BY_VOL dict for edge.py, plus the
    VOL_BUCKET_EDGES list needed to assign buckets at runtime.

Temporal split (unchanged from v3):
    Train    : first 60%  — fit VOL_SCALE + per-bucket Platt
    Validate : next  20%  — confirm, no fitting
    Test     : final 20%  — honest out-of-sample estimate

Usage:
    python backtest_v4.py
    python backtest_v4.py --data data/raw/btc_1m.parquet --out results/bt_v4.csv
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import t as student_t
from sklearn.linear_model import LogisticRegression

# ── Parameters ────────────────────────────────────────────────────────────────

T_DOF               = 5
VOL_SHORT_BARS      = 4
VOL_MEDIUM_BARS     = 16
VOL_LONG_BARS       = 48
VOL_SHORT_WEIGHT    = 0.50
VOL_MEDIUM_WEIGHT   = 0.30
VOL_LONG_WEIGHT     = 0.20
GK_WEIGHT           = 0.40
BAND_WIDTH_VOL_FRAC = 0.05
MIN_BAND_WIDTH      = 0.05
MIN_NET_EDGE_BUY    = 0.05
MIN_NET_EDGE_SELL   = 0.13
CONTRACT_VALUE      = 1.00

HORIZON_MINUTES           = 15.0
SETTLEMENT_BUFFER_MINUTES = 1.0
TOTAL_MINUTES             = HORIZON_MINUTES + SETTLEMENT_BUFFER_MINUTES

TRAIN_FRAC    = 0.60
VALIDATE_FRAC = 0.20

SAMPLE_OFFSETS = [3, 5, 8, 10, 12]

# Number of vol buckets. 5 gives ~10k train samples per bucket — enough
# for stable logistic regression. Increase to 7 only if you have >200k samples.
N_VOL_BUCKETS = 5
VOL_BUCKET_LABELS = ["very_low", "low", "medium", "high", "very_high"]

# Minimum samples per bucket to fit Platt; fall back to global if below this.
MIN_BUCKET_SAMPLES = 200

DEFAULT_DATA = Path("data/raw/btc_1m.parquet")
DEFAULT_OUT  = Path("results/backtest_v4_results.csv")


# ── Fees ──────────────────────────────────────────────────────────────────────

def fee_per_contract(price: float) -> float:
    price = max(0.0001, min(0.9999, price))
    raw   = 0.07 * CONTRACT_VALUE * price * (1 - price)
    return math.ceil(raw * 100) / 100


# ── Vol estimation ────────────────────────────────────────────────────────────

def resample_to_15m(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("15min").agg({
        "Open":   "first",
        "High":   "max",
        "Low":    "min",
        "Close":  "last",
        "Volume": "sum",
    }).dropna()


def estimate_vol_15m_raw(df15: pd.DataFrame) -> tuple[float, float]:
    close = df15["Close"].astype(float)
    high  = df15["High"].astype(float)
    low   = df15["Low"].astype(float)
    open_ = df15["Open"].astype(float)

    log_ret = np.log(close / close.shift(1)).dropna()

    vol_short  = float(log_ret.iloc[-VOL_SHORT_BARS:].std())
    vol_medium = float(log_ret.iloc[-VOL_MEDIUM_BARS:].std())
    vol_long   = float(log_ret.iloc[-VOL_LONG_BARS:].std())

    cc_vol = (VOL_SHORT_WEIGHT  * vol_short
            + VOL_MEDIUM_WEIGHT * vol_medium
            + VOL_LONG_WEIGHT   * vol_long)

    h = np.log(high  / open_).iloc[-VOL_SHORT_BARS:]
    l = np.log(low   / open_).iloc[-VOL_SHORT_BARS:]
    c = np.log(close / open_).iloc[-VOL_SHORT_BARS:]
    gk_sq  = 0.5 * (h - l) ** 2 - (2 * math.log(2) - 1) * c ** 2
    gk_vol = float(np.sqrt(gk_sq.clip(lower=0.0)).mean())

    sigma_raw = (1.0 - GK_WEIGHT) * cc_vol + GK_WEIGHT * gk_vol
    sigma_raw = max(sigma_raw, 1e-8)

    components        = np.array([vol_short, vol_medium, vol_long, gk_vol])
    sigma_uncertainty = float((components.max() - components.min()) / 2.0)

    return sigma_raw, sigma_uncertainty


# ── Time scaling ──────────────────────────────────────────────────────────────

def sigma_eff_and_scales(
    sigma_scaled: float, offset_min: int
) -> tuple[float, float, float]:
    remaining   = (HORIZON_MINUTES - offset_min) + SETTLEMENT_BUFFER_MINUTES
    remaining   = max(remaining, 1.0)
    time_scale  = math.sqrt(remaining / TOTAL_MINUTES)
    time_weight = remaining / TOTAL_MINUTES
    sigma_eff   = sigma_scaled * time_scale
    return sigma_eff, time_scale, time_weight


# ── Raw pricing ───────────────────────────────────────────────────────────────

def bs_prob_raw(S: float, K: float, sigma_eff: float) -> tuple[float, float]:
    if sigma_eff <= 0 or S <= 0 or K <= 0:
        return float("nan"), float("nan")
    d2       = math.log(S / K) / sigma_eff
    raw_prob = float(np.clip(student_t.cdf(d2, df=T_DOF), 1e-6, 1.0 - 1e-6))
    return raw_prob, d2


# ── Vol bucket assignment ─────────────────────────────────────────────────────

def assign_vol_bucket(sigma_scaled: float, bucket_edges: list[float]) -> int:
    """
    Returns bucket index 0..N_VOL_BUCKETS-1.
    bucket_edges has N_VOL_BUCKETS-1 interior cut points (from train quintiles).
    Values below edge[0] → bucket 0; above edge[-1] → bucket N-1.
    """
    for i, edge in enumerate(bucket_edges):
        if sigma_scaled < edge:
            return i
    return len(bucket_edges)  # highest bucket


def fit_bucket_edges(sigma_scaled_train: np.ndarray) -> list[float]:
    """
    Fit N_VOL_BUCKETS-1 interior quantile edges on the train sigma_scaled.
    Returns a list of floats to paste into edge.py as VOL_BUCKET_EDGES.
    """
    quantiles = np.linspace(0, 1, N_VOL_BUCKETS + 1)[1:-1]  # interior only
    edges = [float(np.quantile(sigma_scaled_train, q)) for q in quantiles]
    return edges


# ── Platt fitting — global and per-bucket ────────────────────────────────────

def _fit_single_platt(
    raw_probs: np.ndarray, y: np.ndarray
) -> tuple[float, float]:
    """Fit one Platt logistic regression. Returns (slope, intercept)."""
    log_odds = logit(np.clip(raw_probs, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    lr = LogisticRegression(solver="lbfgs", max_iter=500)
    lr.fit(log_odds, y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def compute_scaled_probs(subset: pd.DataFrame, vol_scale: float) -> np.ndarray:
    """Recompute raw_prob for every row at the fitted vol_scale + time_scale."""
    probs = []
    for _, row in subset.iterrows():
        sigma_scaled = row["sigma_raw"] * vol_scale
        sigma_eff    = sigma_scaled * row["time_scale"]
        if sigma_eff <= 0:
            probs.append(0.5)
            continue
        d2 = math.log(row["S"] / row["K"]) / sigma_eff
        p  = float(np.clip(student_t.cdf(d2, df=T_DOF), 1e-6, 1 - 1e-6))
        probs.append(p)
    return np.array(probs)


def fit_vol_scale(train: pd.DataFrame) -> float:
    realized  = train["log_SK"].std()
    modelled  = train["sigma_raw"].mean()
    vol_scale = realized / modelled
    print(f"\nFitting VOL_SCALE on train set:")
    print(f"  Realized sigma : {realized:.6f}")
    print(f"  Model sigma    : {modelled:.6f}")
    print(f"  VOL_SCALE      : {vol_scale:.4f}")
    return float(vol_scale)


def fit_platt_per_bucket(
    train: pd.DataFrame,
    vol_scale: float,
    bucket_edges: list[float],
) -> tuple[dict[str, tuple[float, float]], tuple[float, float]]:
    """
    Fits one Platt (slope, intercept) per vol bucket on the train set.

    Returns:
        bucket_platt : dict  label → (slope, intercept)
        global_platt : tuple (slope, intercept) — fallback for thin buckets
    """
    # Recompute raw_probs at fitted vol_scale
    scaled_probs = compute_scaled_probs(train, vol_scale)
    y            = train["yes_won"].values.astype(float)

    # Assign buckets using train-derived edges (self-consistent)
    sigma_scaled_arr = train["sigma_raw"].values * vol_scale
    bucket_idx       = np.array([
        assign_vol_bucket(s, bucket_edges) for s in sigma_scaled_arr
    ])

    # Global fallback first
    global_slope, global_intercept = _fit_single_platt(scaled_probs, y)
    print(f"\nGlobal Platt (fallback):  slope={global_slope:.4f}  "
          f"intercept={global_intercept:.4f}")

    bucket_platt: dict[str, tuple[float, float]] = {}
    print(f"\nPer-bucket Platt (fitted on train):")
    print(f"{'Bucket':<12}  {'N':>7}  {'Slope':>8}  {'Intercept':>10}  "
          f"{'σ range':>20}")
    print("-" * 65)

    for b_idx, label in enumerate(VOL_BUCKET_LABELS):
        mask = bucket_idx == b_idx
        n    = mask.sum()

        # sigma range for this bucket
        sigs = sigma_scaled_arr[mask]
        sig_lo = sigs.min() if n > 0 else float("nan")
        sig_hi = sigs.max() if n > 0 else float("nan")

        if n < MIN_BUCKET_SAMPLES:
            slope, intercept = global_slope, global_intercept
            note = "  ← fallback (thin)"
        else:
            slope, intercept = _fit_single_platt(scaled_probs[mask], y[mask])
            note = ""

        bucket_platt[label] = (slope, intercept)
        print(f"{label:<12}  {n:>7,}  {slope:>8.4f}  {intercept:>10.4f}  "
              f"  [{sig_lo:.5f}, {sig_hi:.5f}]{note}")

    return bucket_platt, (global_slope, global_intercept)


# ── Calibration application ───────────────────────────────────────────────────

def calibrate_prob(
    raw_prob: float, slope: float, intercept: float
) -> float:
    lo  = float(logit(np.clip(raw_prob, 1e-6, 1.0 - 1e-6)))
    cal = float(expit(slope * lo + intercept))
    return float(np.clip(cal, 1e-6, 1.0 - 1e-6))


def predict_calibrated_bucketed(
    S: float,
    K: float,
    sigma_raw: float,
    sigma_unc: float,
    vol_scale: float,
    offset_min: int,
    bucket_edges: list[float],
    bucket_platt: dict[str, tuple[float, float]],
    global_platt: tuple[float, float],
) -> tuple[float, float, float, str]:
    """
    Returns (prob, prob_low, prob_high, bucket_label).
    Picks the Platt constants for the current sigma_scaled bucket.
    """
    sigma_scaled              = sigma_raw * vol_scale
    sigma_eff, ts, tw         = sigma_eff_and_scales(sigma_scaled, offset_min)

    # Assign bucket
    b_idx        = assign_vol_bucket(sigma_scaled, bucket_edges)
    bucket_label = VOL_BUCKET_LABELS[b_idx]
    slope, intercept = bucket_platt.get(bucket_label, global_platt)

    # Centre prob
    prob_raw, _ = bs_prob_raw(S, K, sigma_eff)
    if math.isnan(prob_raw):
        return float("nan"), float("nan"), float("nan"), bucket_label

    # Band
    delta    = BAND_WIDTH_VOL_FRAC * sigma_eff + sigma_unc * ts * tw
    sigma_lo = max(sigma_eff - delta, 1e-8)
    sigma_hi = sigma_eff + delta

    prob_lo_raw, _ = bs_prob_raw(S, K, sigma_lo)
    prob_hi_raw, _ = bs_prob_raw(S, K, sigma_hi)

    raw_low  = min(prob_lo_raw, prob_hi_raw)
    raw_high = max(prob_lo_raw, prob_hi_raw)

    prob      = calibrate_prob(prob_raw,  slope, intercept)
    prob_low  = calibrate_prob(raw_low,   slope, intercept)
    prob_high = calibrate_prob(raw_high,  slope, intercept)

    half      = MIN_BAND_WIDTH / 2.0
    prob_low  = float(np.clip(min(prob_low,  prob - half), 0.0, 1.0))
    prob_high = float(np.clip(max(prob_high, prob + half), 0.0, 1.0))

    return prob, prob_low, prob_high, bucket_label


def apply_calibration(
    subset: pd.DataFrame,
    vol_scale: float,
    bucket_edges: list[float],
    bucket_platt: dict[str, tuple[float, float]],
    global_platt: tuple[float, float],
) -> pd.DataFrame:
    rows = []
    for _, row in subset.iterrows():
        prob, prob_low, prob_high, blabel = predict_calibrated_bucketed(
            row["S"], row["K"], row["sigma_raw"], row["sigma_unc"],
            vol_scale, int(row["offset_min"]),
            bucket_edges, bucket_platt, global_platt,
        )

        r = row.to_dict()
        r["vol_bucket"] = blabel
        r["prob"]       = round(prob,      4) if not math.isnan(prob) else None
        r["prob_low"]   = round(prob_low,  4) if not math.isnan(prob) else None
        r["prob_high"]  = round(prob_high, 4) if not math.isnan(prob) else None
        if not math.isnan(prob):
            r["band_width"]     = round(prob_high - prob_low, 4)
            fee_atm             = fee_per_contract(0.50)
            r["net_buy_atm"]    = round(prob_low  - 0.50 - fee_atm, 4)
            r["net_sell_atm"]   = round(0.50 - prob_high - fee_atm, 4)
            r["be_buy"]         = round(prob_low  - fee_per_contract(prob_low)  - MIN_NET_EDGE_BUY,  4)
            r["be_sell"]        = round(prob_high + fee_per_contract(prob_high) + MIN_NET_EDGE_SELL, 4)
            r["buy_fires_atm"]  = int(r["net_buy_atm"]  >= MIN_NET_EDGE_BUY)
            r["sell_fires_atm"] = int(r["net_sell_atm"] >= MIN_NET_EDGE_SELL)
        rows.append(r)

    return pd.DataFrame(rows).dropna(subset=["prob"])


# ── Backtest loop (unchanged from v3) ────────────────────────────────────────

def run_raw_samples(data_path: str) -> pd.DataFrame:
    print(f"Loading {data_path} ...")
    df1m = pd.read_parquet(data_path)

    if df1m.index.tz is None:
        df1m.index = df1m.index.tz_localize("UTC")
    else:
        df1m.index = df1m.index.tz_convert("UTC")

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col not in df1m.columns:
            matches = [c for c in df1m.columns if c.lower() == col.lower()]
            if matches:
                df1m = df1m.rename(columns={matches[0]: col})

    df1m = df1m[["Open", "High", "Low", "Close", "Volume"]].copy()
    df1m = df1m[df1m["Close"] > 0].sort_index()

    print(f"1-min bars : {len(df1m):,}  ({df1m.index[0]} → {df1m.index[-1]})")

    df15      = resample_to_15m(df1m)
    df15      = df15[df15["Close"] > 0]
    warmup    = VOL_LONG_BARS + 2
    n_windows = len(df15) - warmup

    print(f"15-min bars: {len(df15):,}  (warmup={warmup}, "
          f"usable windows={n_windows:,})")

    train_end    = warmup + int(n_windows * TRAIN_FRAC)
    validate_end = warmup + int(n_windows * (TRAIN_FRAC + VALIDATE_FRAC))

    print(f"Split:")
    print(f"  Train    : {train_end - warmup:,} windows  "
          f"{df15.index[warmup].date()} → {df15.index[train_end-1].date()}")
    print(f"  Validate : {validate_end - train_end:,} windows  "
          f"{df15.index[train_end].date()} → {df15.index[validate_end-1].date()}")
    print(f"  Test     : {len(df15) - validate_end:,} windows  "
          f"{df15.index[validate_end].date()} → {df15.index[-1].date()}")
    print("Running raw model...")

    results = []
    for i in range(warmup, len(df15)):
        split   = ("train" if i < train_end
                   else "validate" if i < validate_end
                   else "test")
        history = df15.iloc[:i]
        bar     = df15.iloc[i]
        K       = float(bar["Open"])
        if K <= 0:
            continue

        final_close = float(bar["Close"])
        yes_won     = int(final_close >= K)

        try:
            sigma_raw, sigma_unc = estimate_vol_15m_raw(history)
        except Exception:
            continue

        bar_start = bar.name

        for offset in SAMPLE_OFFSETS:
            sample_time = bar_start + pd.Timedelta(minutes=int(offset))
            if sample_time not in df1m.index:
                continue
            S = float(df1m.loc[sample_time, "Close"])
            if S <= 0:
                continue

            sigma_eff, time_scale, time_weight = sigma_eff_and_scales(
                sigma_raw, offset
            )
            raw_prob, d2 = bs_prob_raw(S, K, sigma_eff)
            if math.isnan(raw_prob):
                continue

            results.append({
                "split":        split,
                "window_idx":   i,
                "window_start": bar_start,
                "offset_min":   offset,
                "S":            round(S, 2),
                "K":            round(K, 2),
                "final_close":  round(final_close, 2),
                "log_SK":       round(math.log(S / K), 6),
                "d2":           round(d2, 4),
                "sigma_raw":    round(sigma_raw, 6),
                "sigma_unc":    round(sigma_unc, 6),
                "time_scale":   round(time_scale, 6),
                "time_weight":  round(time_weight, 6),
                "sigma_eff":    round(sigma_eff, 6),
                "raw_prob":     round(raw_prob, 6),
                "yes_won":      yes_won,
            })

    res = pd.DataFrame(results)
    print(f"Total samples : {len(res):,}")
    for s in ["train", "validate", "test"]:
        print(f"  {s:<10}: {(res['split']==s).sum():,}")
    return res


# ── Evaluation helpers ────────────────────────────────────────────────────────

def cal_error(subset: pd.DataFrame) -> float:
    edges  = [0, .10, .20, .30, .40, .50, .60, .70, .80, .90, 1.01]
    errors = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = subset[(subset["prob"] >= lo) & (subset["prob"] < hi)]
        if len(m) >= 20:
            errors.append(abs(m["yes_won"].mean() - m["prob"].mean()))
    return float(np.mean(errors)) if errors else float("nan")


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_split_report(
    label: str,
    subset: pd.DataFrame,
    bucket_platt: dict[str, tuple[float, float]],
) -> None:
    sep    = "=" * 70
    edges  = [0, .10, .20, .30, .40, .50, .60, .70, .80, .90, 1.01]
    labels = ["0–10%","10–20%","20–30%","30–40%","40–50%",
              "50–60%","60–70%","70–80%","80–90%","90–100%"]

    prob_arr   = subset["prob"].values
    actual_arr = subset["yes_won"].values.astype(float)

    brier   = float(((prob_arr - actual_arr) ** 2).mean())
    eps     = 1e-7
    ll      = -float((actual_arr * np.log(prob_arr + eps) +
                      (1 - actual_arr) * np.log(1 - prob_arr + eps)).mean())
    dir_acc = float(((prob_arr >= 0.5) == actual_arr.astype(bool)).mean())
    mce     = cal_error(subset)

    print(f"\n{sep}")
    print(f"CALIBRATION  [{label}]")
    print(sep)
    print(f"{'Bucket':<12} {'N':>7} {'Model avg':>10} {'Actual':>8} "
          f"{'Error':>8}  Status")
    print("-" * 65)
    for lo, hi, lbl in zip(edges[:-1], edges[1:], labels):
        mask = (subset["prob"] >= lo) & (subset["prob"] < hi)
        sub  = subset[mask]
        if len(sub) < 20:
            continue
        avg_m  = sub["prob"].mean()
        actual = sub["yes_won"].mean()
        error  = actual - avg_m
        status = "✓" if abs(error) < 0.05 else "⚠ off"
        print(f"{lbl:<12} {len(sub):>7,}  {avg_m:>8.1%}  {actual:>7.1%}  "
              f"{error:>+7.1%}   {status}")
    print("-" * 65)
    print(f"Mean calibration error: {mce:.2%}")

    print(f"\nAccuracy: Brier={brier:.4f}  LogLoss={ll:.4f}  "
          f"DirAcc={dir_acc:.2%}  CalErr={mce:.2%}")

    # Platt residual check — should be slope≈1 if bucketing worked
    log_odds        = logit(np.clip(prob_arr, 1e-6, 1-1e-6)).reshape(-1, 1)
    lr              = LogisticRegression(solver="lbfgs", max_iter=500)
    lr.fit(log_odds, actual_arr)
    check_slope     = float(lr.coef_[0][0])
    check_intercept = float(lr.intercept_[0])
    flag = "✓" if abs(check_slope - 1.0) < 0.10 else "⚠"
    print(f"Residual Platt check: slope={check_slope:.4f}  "
          f"intercept={check_intercept:.4f}  {flag}")

    # Per-vol-bucket breakdown
    print(f"\n{sep}")
    print(f"CALIBRATION BY VOL BUCKET  [{label}]")
    print(sep)
    print(f"{'Bucket':<12}  {'N':>7}  {'Slope':>8}  {'Brier':>7}  "
          f"{'DirAcc':>8}  {'CalErr':>8}  {'Residual slope':>15}")
    print("-" * 72)
    for blabel in VOL_BUCKET_LABELS:
        sub = subset[subset["vol_bucket"] == blabel]
        if len(sub) < 20:
            continue
        pa = sub["prob"].values
        ya = sub["yes_won"].values.astype(float)
        b  = float(((pa - ya) ** 2).mean())
        da = float(((pa >= 0.5) == ya.astype(bool)).mean())
        ce = cal_error(sub)
        # residual Platt slope on this bucket alone
        try:
            lo_arr = logit(np.clip(pa, 1e-6, 1-1e-6)).reshape(-1, 1)
            lr2    = LogisticRegression(solver="lbfgs", max_iter=500)
            lr2.fit(lo_arr, ya)
            rs = f"{float(lr2.coef_[0][0]):.4f}"
        except Exception:
            rs = "n/a"
        fitted_slope = bucket_platt.get(blabel, (float("nan"), 0))[0]
        print(f"{blabel:<12}  {len(sub):>7,}  {fitted_slope:>8.4f}  "
              f"{b:>7.4f}  {da:>7.2%}  {ce:>8.2%}  {rs:>15}")

    # By offset
    print(f"\n{sep}")
    print(f"CALIBRATION BY OFFSET  [{label}]")
    print(sep)
    print(f"{'Offset':>8}  {'Remaining':>10}  {'N':>7}  "
          f"{'Brier':>7}  {'DirAcc':>8}  {'CalErr':>8}")
    print("-" * 60)
    subset2 = subset.copy()
    subset2["pred_yes"] = (subset2["prob"] >= 0.5).astype(int)
    for offset in sorted(subset2["offset_min"].unique()):
        remaining = (HORIZON_MINUTES - offset) + SETTLEMENT_BUFFER_MINUTES
        sub = subset2[subset2["offset_min"] == offset]
        b   = float(((sub["prob"] - sub["yes_won"]) ** 2).mean())
        da  = float((sub["pred_yes"] == sub["yes_won"]).mean())
        ce_list = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = sub[(sub["prob"] >= lo) & (sub["prob"] < hi)]
            if len(m) >= 10:
                ce_list.append(abs(m["yes_won"].mean() - m["prob"].mean()))
        ce = float(np.mean(ce_list)) if ce_list else float("nan")
        print(f"{offset:>5} min  {remaining:>7.0f} min rem  "
              f"{len(sub):>7,}  {b:>7.4f}  {da:>7.2%}  {ce:>8.2%}")

    # Band coverage
    print(f"\n{sep}")
    print(f"BAND COVERAGE  [{label}]")
    print(sep)
    all_in = True
    print(f"{'Bucket':<12}  {'N':>7}  {'Width':>7}  {'True rate':>10}  "
          f"{'Band':>20}  In band?")
    print("-" * 70)
    for lo, hi, lbl in zip(edges[:-1], edges[1:], labels):
        mask = (subset["prob"] >= lo) & (subset["prob"] < hi)
        sub  = subset[mask]
        if len(sub) < 20:
            continue
        avg_lo    = sub["prob_low"].mean()
        avg_hi    = sub["prob_high"].mean()
        true_rate = sub["yes_won"].mean()
        in_band   = "✓ YES" if avg_lo <= true_rate <= avg_hi else "✗ NO"
        if "✗" in in_band:
            all_in = False
        print(f"{lbl:<12}  {len(sub):>7,}  {avg_hi-avg_lo:>6.1%}  "
              f"{true_rate:>9.1%}    [{avg_lo:.1%}, {avg_hi:.1%}]  {in_band}")
    print(f"\n  Overall: {'✓ 10/10' if all_in else '⚠ NOT ALL IN BAND'}")

    # Edge simulation
    print(f"\n{sep}")
    print(f"EDGE SIMULATION  [{label}]  —  ATM market (mid=0.50)")
    print(sep)
    buy_fire  = subset2["buy_fires_atm"]  == 1
    sell_fire = subset2["sell_fires_atm"] == 1
    print(f"BUY YES  would fire: {buy_fire.sum():,} / {len(subset2):,} "
          f"({buy_fire.mean():.1%})")
    if buy_fire.sum() > 0:
        sub = subset2[buy_fire]
        print(f"  Win rate : {sub['yes_won'].mean():.1%}  "
              f"Avg edge : {sub['net_buy_atm'].mean():+.2%}")
    print(f"SELL YES would fire: {sell_fire.sum():,} / {len(subset2):,} "
          f"({sell_fire.mean():.1%})")
    if sell_fire.sum() > 0:
        sub = subset2[sell_fire]
        print(f"  Win rate : {(1-sub['yes_won']).mean():.1%}  "
              f"Avg edge : {sub['net_sell_atm'].mean():+.2%}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--out",  default=str(DEFAULT_OUT))
    args = parser.parse_args()

    # 1. Raw samples
    raw          = run_raw_samples(args.data)
    train_raw    = raw[raw["split"] == "train"].copy()
    validate_raw = raw[raw["split"] == "validate"].copy()
    test_raw     = raw[raw["split"] == "test"].copy()

    # 2. Fit VOL_SCALE on train
    vol_scale = fit_vol_scale(train_raw)

    # 3. Fit vol bucket edges on train sigma_scaled
    sigma_scaled_train = train_raw["sigma_raw"].values * vol_scale
    bucket_edges       = fit_bucket_edges(sigma_scaled_train)

    print(f"\nVol bucket edges (from train quintiles):")
    for i, (lo, hi) in enumerate(zip(
        [0] + bucket_edges,
        bucket_edges + [float("inf")]
    )):
        lo_str = f"{lo:.5f}" if lo > 0 else "0"
        hi_str = f"{hi:.5f}" if hi < float("inf") else "∞"
        print(f"  {VOL_BUCKET_LABELS[i]:<12}: [{lo_str}, {hi_str})")

    # 4. Fit per-bucket Platt on train
    bucket_platt, global_platt = fit_platt_per_bucket(
        train_raw, vol_scale, bucket_edges
    )

    # 5. Print paste-ready constants
    sep = "=" * 70
    print(f"\n{sep}")
    print("FITTED CONSTANTS  —  paste into paper_test_edge.py")
    print(sep)
    print(f"VOL_SCALE = {vol_scale:.4f}")
    print(f"\nVOL_BUCKET_EDGES = {[round(e, 6) for e in bucket_edges]}")
    print(f"\nPLATT_BY_VOL = {{")
    for label, (slope, intercept) in bucket_platt.items():
        print(f'    "{label}": ({slope:.4f}, {intercept:.4f}),')
    print(f"}}")
    print(f"\n# Global fallback (used if bucket lookup fails):")
    print(f"PLATT_SLOPE_GLOBAL     = {global_platt[0]:.4f}")
    print(f"PLATT_INTERCEPT_GLOBAL = {global_platt[1]:.4f}")

    # 6. Apply calibration
    print(f"\nApplying per-bucket calibration to all splits...")
    train_cal    = apply_calibration(train_raw,    vol_scale, bucket_edges, bucket_platt, global_platt)
    validate_cal = apply_calibration(validate_raw, vol_scale, bucket_edges, bucket_platt, global_platt)
    test_cal     = apply_calibration(test_raw,     vol_scale, bucket_edges, bucket_platt, global_platt)

    # 7. Reports
    print_split_report("TRAIN — in-sample",        train_cal,    bucket_platt)
    print_split_report("VALIDATE — out-of-sample", validate_cal, bucket_platt)
    print_split_report("TEST — out-of-sample",     test_cal,     bucket_platt)

    # 8. Vol calibration on test
    print(f"\n{sep}")
    print("VOL CALIBRATION  —  test set (post VOL_SCALE, pre time-scale)")
    print(sep)
    test_cal["sigma_scaled"] = test_cal["sigma_raw"] * vol_scale
    vg = test_cal.groupby("vol_bucket", observed=True).agg(
        n         = ("sigma_scaled", "count"),
        model_sig = ("sigma_scaled", "mean"),
        real_sig  = ("log_SK",       "std"),
    ).dropna()
    vg["ratio"] = vg["real_sig"] / vg["model_sig"]
    print(f"{'Bucket':<14}  {'N':>6}  {'Model σ':>8}  {'Realized σ':>10}  {'Ratio':>7}")
    print("-" * 50)
    for idx, row in vg.iterrows():
        flag = " ✓" if 0.8 <= row["ratio"] <= 1.2 else " ⚠"
        print(f"{str(idx):<14}  {int(row['n']):>6,}  {row['model_sig']:>8.5f}  "
              f"{row['real_sig']:>10.5f}  {row['ratio']:>7.3f}{flag}")
    overall = test_cal["log_SK"].std() / test_cal["sigma_scaled"].mean()
    print("-" * 50)
    print(f"{'Overall':<14}  {len(test_cal):>6,}  "
          f"{test_cal['sigma_scaled'].mean():>8.5f}  "
          f"{test_cal['log_SK'].std():>10.5f}  {overall:>7.3f}")

    # 9. Summary
    print(f"\n{sep}")
    print("SUMMARY")
    print(sep)
    for lbl, subset in [("Train", train_cal), ("Validate", validate_cal), ("Test", test_cal)]:
        p   = subset["prob"].values
        a   = subset["yes_won"].values.astype(float)
        b   = float(((p - a) ** 2).mean())
        da  = float(((p >= 0.5) == a.astype(bool)).mean())
        mce = cal_error(subset)
        print(f"  {lbl:<10}: N={len(subset):>6,}  "
              f"Brier={b:.4f}  DirAcc={da:.2%}  CalErr={mce:.2%}")

    print(f"\n  VOL_SCALE = {vol_scale:.4f}")
    print(f"  VOL_BUCKET_EDGES = {[round(e, 6) for e in bucket_edges]}")
    for label, (s, ic) in bucket_platt.items():
        print(f"  {label:<12}: slope={s:.4f}  intercept={ic:.4f}")
    print(f"\n  ⚠  Use TEST numbers as your honest performance estimate.")

    # 10. Save
    full = pd.concat([train_cal, validate_cal, test_cal], ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(out_path, index=False)
    print(f"\nResults saved → {out_path}")


if __name__ == "__main__":
    main()