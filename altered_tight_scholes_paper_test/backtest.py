"""
backtest_v3.py

Proper temporal train/validate/test split to avoid data leakage in
VOL_SCALE and Platt calibration fitting.

Split (by 15-min window index, chronological):
    Train      : first 60% of windows — fit VOL_SCALE and Platt constants
    Validate   : next  20% of windows — confirm convergence, tune if needed
    Test       : final 20% of windows — report final numbers, never touched
                                        during fitting

Why temporal not random:
    BTC volatility regimes shift over time. A random split would leak
    future regime information into the training set, overstating
    out-of-sample performance. Temporal split is strictly honest.

The raw model (no VOL_SCALE, no Platt) is run on all windows first,
then fitting happens only on train rows. Test calibration numbers are
the honest estimate of live performance.

Usage:
    python backtest_v3.py
    python backtest_v3.py --data data/raw/btc_1m.parquet --out results/bt_v3.csv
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
MIN_NET_EDGE_SELL   = 0.13 ## experimentally determiend this number
CONTRACT_VALUE      = 1.00

# Temporal split fractions
TRAIN_FRAC    = 0.60
VALIDATE_FRAC = 0.20
# TEST_FRAC   = 0.20  (implicit: remainder)

SAMPLE_OFFSETS = [3, 5, 8, 10, 12]

DEFAULT_DATA = Path("data/raw/btc_1m.parquet")
DEFAULT_OUT  = Path("results/backtest_v3_results.csv")


# ── Fees ──────────────────────────────────────────────────────────────────────

def fee_per_contract(price: float) -> float:
    price = max(0.0001, min(0.9999, price))
    raw   = 0.07 * CONTRACT_VALUE * price * (1 - price)
    return math.ceil(raw * 100) / 100


# ── Vol estimation — RAW, no VOL_SCALE applied here ──────────────────────────

def resample_to_15m(df: pd.DataFrame) -> pd.DataFrame:
    return df.resample("15min").agg({
        "Open":   "first",
        "High":   "max",
        "Low":    "min",
        "Close":  "last",
        "Volume": "sum",
    }).dropna()


def estimate_vol_15m_raw(df15: pd.DataFrame) -> tuple[float, float]:
    """
    Returns (sigma_raw, sigma_uncertainty) with NO VOL_SCALE applied.
    VOL_SCALE is fitted on the train set and applied later.
    """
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


# ── Raw pricing — no Platt, accepts explicit vol_scale ───────────────────────

def bs_prob_raw(
    S: float, K: float, sigma: float, vol_scale: float
) -> tuple[float, float]:
    """
    Returns (raw_prob, d2) — no Platt calibration.
    vol_scale applied here so we can sweep it during fitting.
    """
    sigma_scaled = sigma * vol_scale
    if sigma_scaled <= 0 or S <= 0 or K <= 0:
        return float("nan"), float("nan")
    d2       = math.log(S / K) / sigma_scaled
    raw_prob = float(np.clip(student_t.cdf(d2, df=T_DOF), 1e-6, 1.0 - 1e-6))
    return raw_prob, d2


def predict_raw(
    S: float, K: float, sigma: float, sigma_unc: float, vol_scale: float
) -> tuple[float, float, float, float]:
    """
    Returns (prob, prob_low, prob_high, d2) — no Platt calibration.
    Band uses the same sigma_unc logic as paper_test_edge.py.
    """
    sigma_scaled = sigma * vol_scale
    prob, d2 = bs_prob_raw(S, K, sigma, vol_scale)
    if math.isnan(prob):
        return float("nan"), float("nan"), float("nan"), float("nan")

    delta     = BAND_WIDTH_VOL_FRAC * sigma_scaled + sigma_unc
    lo_scale  = max(sigma_scaled - delta, 1e-8) / sigma if sigma > 0 else 1e-8
    hi_scale  = (sigma_scaled + delta) / sigma if sigma > 0 else vol_scale

    prob_lo, _ = bs_prob_raw(S, K, sigma, lo_scale)
    prob_hi, _ = bs_prob_raw(S, K, sigma, hi_scale)

    raw_low  = min(prob_lo, prob_hi)
    raw_high = max(prob_lo, prob_hi)
    half     = MIN_BAND_WIDTH / 2.0
    prob_low  = float(np.clip(min(raw_low,  prob - half), 0.0, 1.0))
    prob_high = float(np.clip(max(raw_high, prob + half), 0.0, 1.0))

    return prob, prob_low, prob_high, d2


# ── Calibrated pricing — applies fitted vol_scale + Platt ────────────────────

def calibrate_prob(
    raw_prob: float, platt_slope: float, platt_intercept: float
) -> float:
    lo  = float(logit(np.clip(raw_prob, 1e-6, 1.0 - 1e-6)))
    cal = float(expit(platt_slope * lo + platt_intercept))
    return float(np.clip(cal, 1e-6, 1.0 - 1e-6))


def predict_calibrated(
    S: float,
    K: float,
    sigma: float,
    sigma_unc: float,
    vol_scale: float,
    platt_slope: float,
    platt_intercept: float,
) -> tuple[float, float, float]:
    """
    Returns (prob, prob_low, prob_high) — all calibrated.
    Used for validate and test evaluation.
    """
    prob_raw, prob_low_raw, prob_high_raw, _ = predict_raw(
        S, K, sigma, sigma_unc, vol_scale
    )
    if math.isnan(prob_raw):
        return float("nan"), float("nan"), float("nan")

    prob      = calibrate_prob(prob_raw,      platt_slope, platt_intercept)
    prob_low  = calibrate_prob(prob_low_raw,  platt_slope, platt_intercept)
    prob_high = calibrate_prob(prob_high_raw, platt_slope, platt_intercept)

    # Re-enforce band ordering after calibration (monotone transform preserves
    # order but clipping can cause edge cases)
    half      = MIN_BAND_WIDTH / 2.0
    prob_low  = float(np.clip(min(prob_low,  prob - half), 0.0, 1.0))
    prob_high = float(np.clip(max(prob_high, prob + half), 0.0, 1.0))

    return prob, prob_low, prob_high


# ── Backtest loop — returns raw samples with no calibration applied ───────────

def run_raw_samples(data_path: str) -> pd.DataFrame:
    """
    Runs the model with vol_scale=1.0 (no correction) and no Platt.
    Returns one row per (window, offset) with raw_prob and d2 stored,
    so fitting can be applied post-hoc without re-running the loop.
    """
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

    df15   = resample_to_15m(df1m)
    df15   = df15[df15["Close"] > 0]
    warmup = VOL_LONG_BARS + 2
    n_windows = len(df15) - warmup

    print(f"15-min bars: {len(df15):,}  (warmup={warmup}, "
          f"usable windows={n_windows:,})")

    # Compute split indices
    train_end    = warmup + int(n_windows * TRAIN_FRAC)
    validate_end = warmup + int(n_windows * (TRAIN_FRAC + VALIDATE_FRAC))

    print(f"Split:")
    print(f"  Train    : windows {warmup} – {train_end-1}  "
          f"({train_end - warmup:,} windows)  "
          f"{df15.index[warmup].date()} → {df15.index[train_end-1].date()}")
    print(f"  Validate : windows {train_end} – {validate_end-1}  "
          f"({validate_end - train_end:,} windows)  "
          f"{df15.index[train_end].date()} → {df15.index[validate_end-1].date()}")
    print(f"  Test     : windows {validate_end} – {len(df15)-1}  "
          f"({len(df15) - validate_end:,} windows)  "
          f"{df15.index[validate_end].date()} → {df15.index[-1].date()}")
    print(f"Running raw model (no VOL_SCALE, no Platt)...")

    results = []

    for i in range(warmup, len(df15)):
        if i < train_end:
            split = "train"
        elif i < validate_end:
            split = "validate"
        else:
            split = "test"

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

            # Raw model: vol_scale=1.0, no Platt
            raw_prob, d2 = bs_prob_raw(S, K, sigma_raw, vol_scale=1.0)
            if math.isnan(raw_prob):
                continue

            log_SK = math.log(S / K)

            results.append({
                "split":       split,
                "window_idx":  i,
                "window_start": bar_start,
                "offset_min":  offset,
                "S":           round(S, 2),
                "K":           round(K, 2),
                "final_close": round(final_close, 2),
                "log_SK":      round(log_SK, 6),
                "d2":          round(d2, 4),
                "sigma_raw":   round(sigma_raw, 6),
                "sigma_unc":   round(sigma_unc, 6),
                "raw_prob":    round(raw_prob, 6),
                "yes_won":     yes_won,
            })

    res = pd.DataFrame(results)
    print(f"Total samples : {len(res):,}")
    for s in ["train", "validate", "test"]:
        n = (res["split"] == s).sum()
        print(f"  {s:<10}: {n:,}")
    return res


# ── Fitting — only on train set ───────────────────────────────────────────────

def fit_vol_scale(train: pd.DataFrame) -> float:
    """
    Fit VOL_SCALE as realized_sigma / model_sigma on train set.
    realized_sigma = std of log_SK (one 15-min log-return).
    model_sigma    = mean of sigma_raw.
    """
    realized = train["log_SK"].std()
    modelled = train["sigma_raw"].mean()
    vol_scale = realized / modelled
    print(f"\nFitting VOL_SCALE on train set:")
    print(f"  Realized sigma : {realized:.6f}")
    print(f"  Model sigma    : {modelled:.6f}")
    print(f"  VOL_SCALE      : {vol_scale:.4f}")
    return float(vol_scale)


def fit_platt(train: pd.DataFrame, vol_scale: float) -> tuple[float, float]:
    """
    Fit Platt scaling on train set raw_probs after applying vol_scale.
    vol_scale changes d2, which changes raw_prob, so we recompute
    raw_prob at the fitted vol_scale before fitting logistic regression.
    """
    # Recompute raw_prob with fitted vol_scale
    scaled_probs = []
    for _, row in train.iterrows():
        d2_scaled = row["d2"] / vol_scale   # d2 = log_SK/sigma_raw,
                                             # applying vol_scale divides d2
        p = float(np.clip(student_t.cdf(d2_scaled, df=T_DOF), 1e-6, 1-1e-6))
        scaled_probs.append(p)

    scaled_probs = np.array(scaled_probs)
    log_odds     = logit(scaled_probs).reshape(-1, 1)
    y            = train["yes_won"].values.astype(float)

    lr = LogisticRegression(solver="lbfgs")
    lr.fit(log_odds, y)

    slope     = float(lr.coef_[0][0])
    intercept = float(lr.intercept_[0])

    print(f"\nFitting Platt scaling on train set (after VOL_SCALE={vol_scale:.4f}):")
    print(f"  Slope     : {slope:.4f}  (perfect=1.00)")
    print(f"  Intercept : {intercept:.4f}  (perfect=0.00)")

    return slope, intercept


# ── Evaluation helpers ────────────────────────────────────────────────────────

def apply_calibration(
    subset: pd.DataFrame,
    vol_scale: float,
    platt_slope: float,
    platt_intercept: float,
) -> pd.DataFrame:
    """
    Takes a subset of raw samples and returns it with calibrated
    prob, prob_low, prob_high columns added.
    """
    rows = []
    for _, row in subset.iterrows():
        S         = row["S"]
        K         = row["K"]
        sigma_raw = row["sigma_raw"]
        sigma_unc = row["sigma_unc"]

        prob, prob_low, prob_high = predict_calibrated(
            S, K, sigma_raw, sigma_unc,
            vol_scale, platt_slope, platt_intercept
        )

        r = row.to_dict()
        r["prob"]      = round(prob,      4) if not math.isnan(prob) else None
        r["prob_low"]  = round(prob_low,  4) if not math.isnan(prob) else None
        r["prob_high"] = round(prob_high, 4) if not math.isnan(prob) else None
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
    vol_scale: float,
    platt_slope: float,
    platt_intercept: float,
) -> None:
    sep    = "=" * 65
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
    print(f"CALIBRATION  [{label}]  —  prob bucket vs actual YES win rate")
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

    print(f"\n{sep}")
    print(f"ACCURACY METRICS  [{label}]")
    print(sep)
    print(f"Brier score        : {brier:.4f}  (random=0.2500, perfect=0.0000)")
    print(f"Log loss           : {ll:.4f}  (random=0.6931, perfect=0.0000)")
    print(f"Direction accuracy : {dir_acc:.2%}  (random=50.00%)")
    print(f"Mean cal. error    : {mce:.2%}")

    # Platt check on this split
    log_odds = logit(np.clip(prob_arr, 1e-6, 1-1e-6)).reshape(-1, 1)
    lr = LogisticRegression(solver="lbfgs")
    lr.fit(log_odds, actual_arr)
    check_slope     = float(lr.coef_[0][0])
    check_intercept = float(lr.intercept_[0])
    print(f"\nPlatt check on {label}:")
    print(f"  Slope     : {check_slope:.4f}  (1.00 = perfect, "
          f"fitted on train was {platt_slope:.4f})")
    print(f"  Intercept : {check_intercept:.4f}")
    if abs(check_slope - 1.0) < 0.15:
        print(f"  ✓  Calibration holds on {label}.")
    else:
        direction = "OVERCONFIDENT" if check_slope < 1.0 else "UNDERCONFIDENT"
        print(f"  ⚠  {direction} on {label} — "
              f"constants may need refitting on more recent data.")

    # Band coverage
    print(f"\n{sep}")
    print(f"BAND COVERAGE  [{label}]")
    print(sep)
    print(f"{'Bucket':<12}  {'N':>7}  {'Width':>7}  {'True rate':>10}  "
          f"{'Band':>20}  In band?")
    print("-" * 70)
    all_in = True
    for lo, hi, lbl in zip(edges[:-1], edges[1:], labels):
        mask = (subset["prob"] >= lo) & (subset["prob"] < hi)
        sub  = subset[mask]
        if len(sub) < 20:
            continue
        avg_lo    = sub["prob_low"].mean()
        avg_hi    = sub["prob_high"].mean()
        true_rate = sub["yes_won"].mean()
        width     = avg_hi - avg_lo
        in_band   = "✓ YES" if avg_lo <= true_rate <= avg_hi else "✗ NO"
        if "✗" in in_band:
            all_in = False
        print(f"{lbl:<12}  {len(sub):>7,}  {width:>6.1%}  {true_rate:>9.1%}  "
              f"  [{avg_lo:.1%}, {avg_hi:.1%}]  {in_band}")
    print(f"\n  Overall band coverage: {'✓ 10/10' if all_in else '⚠ NOT ALL IN BAND'}")

    # Calibration by offset
    print(f"\n{sep}")
    print(f"CALIBRATION BY MINUTES INTO WINDOW  [{label}]")
    print(sep)
    print(f"{'Offset':>8} {'N':>7}  {'Brier':>7}  {'Dir acc':>8}  {'Cal err':>8}")
    print("-" * 48)
    subset = subset.copy()
    subset["pred_yes"] = (subset["prob"] >= 0.5).astype(int)
    for offset in sorted(subset["offset_min"].unique()):
        sub = subset[subset["offset_min"] == offset]
        b   = float(((sub["prob"] - sub["yes_won"]) ** 2).mean())
        da  = float((sub["pred_yes"] == sub["yes_won"]).mean())
        ce_list = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = sub[(sub["prob"] >= lo) & (sub["prob"] < hi)]
            if len(m) >= 10:
                ce_list.append(abs(m["yes_won"].mean() - m["prob"].mean()))
        ce = float(np.mean(ce_list)) if ce_list else float("nan")
        print(f"{offset:>5} min  {len(sub):>7,}  {b:>7.4f}  {da:>7.2%}  {ce:>8.2%}")

    # Edge simulation
    print(f"\n{sep}")
    print(f"EDGE SIMULATION  [{label}]  —  ATM market (mid=0.50)")
    print(sep)
    buy_fire  = subset["buy_fires_atm"]  == 1
    sell_fire = subset["sell_fires_atm"] == 1
    print(f"BUY YES  would fire: {buy_fire.sum():,} / {len(subset):,} "
          f"({buy_fire.mean():.1%})")
    if buy_fire.sum() > 0:
        sub = subset[buy_fire]
        print(f"  Win rate  : {sub['yes_won'].mean():.1%}")
        print(f"  Avg edge  : {sub['net_buy_atm'].mean():+.2%}")
    print(f"SELL YES would fire: {sell_fire.sum():,} / {len(subset):,} "
          f"({sell_fire.mean():.1%})")
    if sell_fire.sum() > 0:
        sub = subset[sell_fire]
        print(f"  Win rate  : {(1 - sub['yes_won']).mean():.1%}")
        print(f"  Avg edge  : {sub['net_sell_atm'].mean():+.2%}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Proper temporal train/validate/test backtest"
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--out",  default=str(DEFAULT_OUT))
    args = parser.parse_args()

    # 1. Run raw model on all windows
    raw = run_raw_samples(args.data)

    train_raw    = raw[raw["split"] == "train"].copy()
    validate_raw = raw[raw["split"] == "validate"].copy()
    test_raw     = raw[raw["split"] == "test"].copy()

    # 2. Fit VOL_SCALE on train only
    vol_scale = fit_vol_scale(train_raw)

    # 3. Fit Platt on train only (using fitted vol_scale)
    platt_slope, platt_intercept = fit_platt(train_raw, vol_scale)

    print(f"\n{'='*65}")
    print("FITTED CONSTANTS  —  paste into paper_test_edge.py")
    print(f"{'='*65}")
    print(f"  VOL_SCALE       = {vol_scale:.4f}")
    print(f"  PLATT_SLOPE     = {platt_slope:.4f}")
    print(f"  PLATT_INTERCEPT = {platt_intercept:.4f}")

    # 4. Apply calibration to all three splits
    print(f"\nApplying calibration to all splits...")
    train_cal    = apply_calibration(train_raw,    vol_scale, platt_slope, platt_intercept)
    validate_cal = apply_calibration(validate_raw, vol_scale, platt_slope, platt_intercept)
    test_cal     = apply_calibration(test_raw,     vol_scale, platt_slope, platt_intercept)

    # 5. Report on all three — train shows in-sample, validate and test are honest
    print_split_report("TRAIN — in-sample, expect good",
                       train_cal, vol_scale, platt_slope, platt_intercept)
    print_split_report("VALIDATE — out-of-sample, fitting target",
                       validate_cal, vol_scale, platt_slope, platt_intercept)
    print_split_report("TEST — out-of-sample, never touched during fitting",
                       test_cal, vol_scale, platt_slope, platt_intercept)

    # 6. Vol calibration on test only
    sep = "=" * 65
    print(f"\n{sep}")
    print("VOL CALIBRATION  —  test set only (post VOL_SCALE)")
    print(sep)
    print(f"  (sigma shown is post-VOL_SCALE={vol_scale:.4f})")
    test_cal["sigma_scaled"] = test_cal["sigma_raw"] * vol_scale
    test_cal["vol_bucket"]   = pd.qcut(
        test_cal["sigma_scaled"], q=5,
        labels=["very low","low","medium","high","very high"]
    )
    vg = test_cal.groupby("vol_bucket", observed=True).agg(
        n         = ("sigma_scaled", "count"),
        model_sig = ("sigma_scaled", "mean"),
        real_sig  = ("log_SK",       "std"),
    ).dropna()
    vg["ratio"] = vg["real_sig"] / vg["model_sig"]
    print(f"{'Vol bucket':<22}  {'N':>6}  {'Model σ':>8}  "
          f"{'Realized σ':>10}  {'Ratio':>7}")
    print("-" * 60)
    for idx, row in vg.iterrows():
        flag = " ✓" if 0.8 <= row["ratio"] <= 1.2 else " ⚠"
        print(f"{str(idx):<22}  {int(row['n']):>6,}  {row['model_sig']:>8.5f}  "
              f"{row['real_sig']:>10.5f}  {row['ratio']:>7.3f}{flag}")
    overall = test_cal["log_SK"].std() / test_cal["sigma_scaled"].mean()
    print("-" * 60)
    print(f"{'Overall':<22}  {len(test_cal):>6,}  "
          f"{test_cal['sigma_scaled'].mean():>8.5f}  "
          f"{test_cal['log_SK'].std():>10.5f}  {overall:>7.3f}")
    if abs(overall - 1.0) <= 0.1:
        print(f"\n✓  Vol calibration holds on test set.")
    else:
        print(f"\n⚠  Vol ratio on test = {overall:.3f}. "
              f"Suggested VOL_SCALE = {vol_scale * overall:.4f}")

    # 7. Summary
    print(f"\n{sep}")
    print("SUMMARY")
    print(sep)
    for label, subset in [("Train", train_cal),
                           ("Validate", validate_cal),
                           ("Test", test_cal)]:
        p   = subset["prob"].values
        a   = subset["yes_won"].values.astype(float)
        b   = float(((p - a) ** 2).mean())
        da  = float(((p >= 0.5) == a.astype(bool)).mean())
        mce = cal_error(subset)
        print(f"  {label:<10}: N={len(subset):>6,}  "
              f"Brier={b:.4f}  DirAcc={da:.2%}  CalErr={mce:.2%}")

    print(f"\n  VOL_SCALE       = {vol_scale:.4f}")
    print(f"  PLATT_SLOPE     = {platt_slope:.4f}")
    print(f"  PLATT_INTERCEPT = {platt_intercept:.4f}")
    print(f"\n  ⚠  Use TEST numbers as your honest performance estimate.")
    print(f"     Train numbers are in-sample and will be optimistic.")

    # 8. Save full results
    full = pd.concat([train_cal, validate_cal, test_cal], ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(out_path, index=False)
    print(f"\nResults saved → {out_path}")


if __name__ == "__main__":
    main()