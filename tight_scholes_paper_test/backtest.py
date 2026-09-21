"""
backtest_v2.py

Backtests the updated paper_test_edge.py against historical BTC 1-min data.
Mirrors the new live signal logic exactly:
  - VOL_SCALE = 0.884  (corrects systematic vol overestimate)
  - Platt calibration (slope=1.9068, intercept=-0.0024)
  - Same band logic, fees, edge thresholds as paper_test_edge.py

Usage:
    python backtest_v2.py
    python backtest_v2.py --data data/raw/btc_1m.parquet --out results/bt_v2.csv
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

# ── Parameters — must exactly match paper_test_edge.py ───────────────────────

T_DOF                 = 5
VOL_SCALE             = 0.884
PLATT_SLOPE           = 1.6887
PLATT_INTERCEPT       = -0.0028
VOL_SHORT_BARS        = 4
VOL_MEDIUM_BARS       = 16
VOL_LONG_BARS         = 48
VOL_SHORT_WEIGHT      = 0.50
VOL_MEDIUM_WEIGHT     = 0.30
VOL_LONG_WEIGHT       = 0.20
GK_WEIGHT             = 0.40
BAND_WIDTH_VOL_FRAC   = 0.05
MIN_BAND_WIDTH        = 0.05
MIN_NET_EDGE_BUY      = 0.05
MIN_NET_EDGE_SELL     = 0.08
CONTRACT_VALUE        = 1.00

SAMPLE_OFFSETS = [3, 5, 8, 10, 12]

DEFAULT_DATA = Path("data/raw/btc_1m.parquet")
DEFAULT_OUT  = Path("results/backtest_v2_results.csv")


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


def estimate_vol_15m(df15: pd.DataFrame) -> tuple[float, float]:
    """
    Returns (sigma_15m, sigma_uncertainty).
    sigma_15m includes VOL_SCALE correction — matches paper_test_edge.py.
    Accepts pre-resampled df15 to avoid re-resampling on every sample.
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

    # VOL_SCALE correction — same as paper_test_edge.py
    sigma = sigma_raw * VOL_SCALE

    components        = np.array([vol_short, vol_medium, vol_long, gk_vol])
    sigma_uncertainty = float((components.max() - components.min()) / 2.0)

    return sigma, sigma_uncertainty


# ── Calibration ───────────────────────────────────────────────────────────────

def calibrate_prob(raw_prob: float) -> float:
    """Platt scaling — exact copy of paper_test_edge.py."""
    lo  = float(logit(np.clip(raw_prob, 1e-6, 1.0 - 1e-6)))
    cal = float(expit(PLATT_SLOPE * lo + PLATT_INTERCEPT))
    return float(np.clip(cal, 1e-6, 1.0 - 1e-6))


# ── Pricing ───────────────────────────────────────────────────────────────────

def bs_binary_prob_15m(S: float, K: float, sigma_15m: float) -> tuple[float, float]:
    """
    P(S_T > K) = Student-t CDF(d2), Platt-calibrated.
    sigma_15m is already VOL_SCALE adjusted.
    Returns (calibrated_prob, d2).
    """
    if sigma_15m <= 0 or S <= 0 or K <= 0:
        return float("nan"), float("nan")
    d2       = math.log(S / K) / sigma_15m
    raw_prob = float(np.clip(student_t.cdf(d2, df=T_DOF), 1e-6, 1.0 - 1e-6))
    return calibrate_prob(raw_prob), d2


def predict_prob_above(
    S: float,
    K: float,
    sigma: float,
    sigma_unc: float,
) -> tuple[float, float, float]:
    """
    Returns (prob_above, prob_low, prob_high) — all Platt-calibrated.
    Exact copy of paper_test_edge.py predict_prob_above.
    T_minutes not used — matches live code.
    """
    prob_above, d2 = bs_binary_prob_15m(S, K, sigma)
    if math.isnan(prob_above):
        return float("nan"), float("nan"), float("nan")

    delta_sigma = BAND_WIDTH_VOL_FRAC * sigma + sigma_unc
    sigma_lo    = max(sigma - delta_sigma, 1e-8)
    sigma_hi    = sigma + delta_sigma

    prob_lo, _ = bs_binary_prob_15m(S, K, sigma_lo)
    prob_hi, _ = bs_binary_prob_15m(S, K, sigma_hi)

    raw_low  = min(prob_lo, prob_hi)
    raw_high = max(prob_lo, prob_hi)

    half_min  = MIN_BAND_WIDTH / 2.0
    prob_low  = float(np.clip(min(raw_low,  prob_above - half_min), 0.0, 1.0))
    prob_high = float(np.clip(max(raw_high, prob_above + half_min), 0.0, 1.0))

    return prob_above, prob_low, prob_high


# ── Backtest loop ─────────────────────────────────────────────────────────────

def run_backtest(data_path: str) -> pd.DataFrame:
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

    print(f"15-min bars: {len(df15):,}  (warmup={warmup})")
    print(f"Running backtest...")

    results = []

    for i in range(warmup, len(df15)):
        history = df15.iloc[:i]
        bar     = df15.iloc[i]
        K       = float(bar["Open"])
        if K <= 0:
            continue

        final_close = float(bar["Close"])
        yes_won     = int(final_close >= K)

        try:
            sigma, sigma_unc = estimate_vol_15m(history)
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

            prob, prob_low, prob_high = predict_prob_above(S, K, sigma, sigma_unc)
            if math.isnan(prob):
                continue

            log_SK = math.log(S / K)
            d2     = log_SK / sigma if sigma > 0 else float("nan")

            fee_atm      = fee_per_contract(0.50)
            net_buy_atm  = prob_low  - 0.50 - fee_atm
            net_sell_atm = 0.50 - prob_high - fee_atm

            be_buy  = prob_low  - fee_per_contract(prob_low)  - MIN_NET_EDGE_BUY
            be_sell = prob_high + fee_per_contract(prob_high) + MIN_NET_EDGE_SELL

            results.append({
                "window_start":   bar_start,
                "offset_min":     offset,
                "S":              round(S, 2),
                "K":              round(K, 2),
                "final_close":    round(final_close, 2),
                "log_SK":         round(log_SK, 6),
                "d2":             round(d2, 4) if not math.isnan(d2) else None,
                "sigma":          round(sigma, 6),
                "sigma_unc":      round(sigma_unc, 6),
                "prob":           round(prob, 4),
                "prob_low":       round(prob_low, 4),
                "prob_high":      round(prob_high, 4),
                "band_width":     round(prob_high - prob_low, 4),
                "yes_won":        yes_won,
                "net_buy_atm":    round(net_buy_atm, 4),
                "net_sell_atm":   round(net_sell_atm, 4),
                "be_buy":         round(be_buy, 4),
                "be_sell":        round(be_sell, 4),
                "buy_fires_atm":  int(net_buy_atm  >= MIN_NET_EDGE_BUY),
                "sell_fires_atm": int(net_sell_atm >= MIN_NET_EDGE_SELL),
            })

    res = pd.DataFrame(results)
    print(f"Samples    : {len(res):,}")
    return res


# ── Reporting ─────────────────────────────────────────────────────────────────

def print_report(res: pd.DataFrame) -> None:
    sep    = "=" * 65
    edges  = [0, 0.10, 0.20, 0.30, 0.40, 0.50,
              0.60, 0.70, 0.80, 0.90, 1.01]
    labels = ["0–10%","10–20%","20–30%","30–40%","40–50%",
              "50–60%","60–70%","70–80%","80–90%","90–100%"]

    prob_arr   = res["prob"].values
    actual_arr = res["yes_won"].values.astype(float)

    # ── Calibration ───────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("CALIBRATION  —  prob bucket vs actual YES win rate")
    print(sep)
    print(f"{'Bucket':<12} {'N':>7} {'Model avg':>10} {'Actual':>8} "
          f"{'Error':>8}  Status")
    print("-" * 65)

    cal_errors = []
    for lo, hi, label in zip(edges[:-1], edges[1:], labels):
        mask = (res["prob"] >= lo) & (res["prob"] < hi)
        sub  = res[mask]
        if len(sub) < 20:
            continue
        avg_m  = sub["prob"].mean()
        actual = sub["yes_won"].mean()
        error  = actual - avg_m
        cal_errors.append(abs(error))
        status = "✓" if abs(error) < 0.05 else "⚠ off"
        print(f"{label:<12} {len(sub):>7,}  {avg_m:>8.1%}  {actual:>7.1%}  "
              f"{error:>+7.1%}   {status}")
    print("-" * 65)
    mce = float(np.mean(cal_errors)) if cal_errors else float("nan")
    print(f"Mean calibration error: {mce:.2%}")

    # ── Accuracy metrics ──────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("ACCURACY METRICS")
    print(sep)
    brier   = float(((prob_arr - actual_arr) ** 2).mean())
    eps     = 1e-7
    ll      = -float((actual_arr * np.log(prob_arr + eps) +
                      (1 - actual_arr) * np.log(1 - prob_arr + eps)).mean())
    dir_acc = float(((prob_arr >= 0.5) == actual_arr.astype(bool)).mean())
    print(f"Brier score        : {brier:.4f}  (random=0.2500, perfect=0.0000)")
    print(f"Log loss           : {ll:.4f}  (random=0.6931, perfect=0.0000)")
    print(f"Direction accuracy : {dir_acc:.2%}  (random=50.00%)")
    print(f"Mean cal. error    : {mce:.2%}")

    # ── Platt scaling ─────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("PLATT SCALING  —  overconfidence diagnosis (should be near 1.0 now)")
    print(sep)
    log_odds = logit(np.clip(prob_arr, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    lr = LogisticRegression(solver="lbfgs")
    lr.fit(log_odds, actual_arr)
    platt_slope     = float(lr.coef_[0][0])
    platt_intercept = float(lr.intercept_[0])
    print(f"Slope      : {platt_slope:.4f}  (perfect=1.00)")
    print(f"Intercept  : {platt_intercept:.4f}  (perfect=0.00)")
    if abs(platt_slope - 1.0) < 0.15:
        print(f"✓  Calibration is good.")
    elif platt_slope < 0.85:
        print(f"⚠  Still OVERCONFIDENT. Update PLATT_SLOPE to "
              f"{PLATT_SLOPE * platt_slope:.4f}.")
    else:
        print(f"⚠  Still UNDERCONFIDENT. Update PLATT_SLOPE to "
              f"{PLATT_SLOPE * platt_slope:.4f}.")
    print(f"\n  Suggested updated constants for paper_test_edge.py:")
    print(f"    PLATT_SLOPE     = {PLATT_SLOPE * platt_slope:.4f}")
    print(f"    PLATT_INTERCEPT = {PLATT_INTERCEPT + platt_intercept:.4f}")

    # ── Calibration by offset ─────────────────────────────────────────────────
    print(f"\n{sep}")
    print("CALIBRATION BY MINUTES INTO WINDOW")
    print(sep)
    print(f"{'Offset':>8} {'N':>7}  {'Brier':>7}  {'Dir acc':>8}  {'Cal err':>8}")
    print("-" * 48)
    res["pred_yes"] = (res["prob"] >= 0.5).astype(int)
    for offset in sorted(res["offset_min"].unique()):
        sub = res[res["offset_min"] == offset]
        b   = float(((sub["prob"] - sub["yes_won"]) ** 2).mean())
        da  = float((sub["pred_yes"] == sub["yes_won"]).mean())
        ce_list = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = sub[(sub["prob"] >= lo) & (sub["prob"] < hi)]
            if len(m) >= 10:
                ce_list.append(abs(m["yes_won"].mean() - m["prob"].mean()))
        ce = float(np.mean(ce_list)) if ce_list else float("nan")
        print(f"{offset:>5} min  {len(sub):>7,}  {b:>7.4f}  {da:>7.2%}  {ce:>8.2%}")

    # ── Edge simulation ───────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("EDGE SIMULATION  —  ATM market (mid=0.50)")
    print(sep)
    print("How often would a trade fire if the market priced YES at 50¢?\n")

    buy_fire  = res["buy_fires_atm"]  == 1
    sell_fire = res["sell_fires_atm"] == 1

    print(f"BUY YES  would fire: {buy_fire.sum():,} / {len(res):,} "
          f"({buy_fire.mean():.1%})")
    if buy_fire.sum() > 0:
        sub = res[buy_fire]
        print(f"  Win rate     : {sub['yes_won'].mean():.1%}  (need >50%)")
        print(f"  Avg edge     : {sub['net_buy_atm'].mean():+.2%}")
        print(f"  Avg prob     : {sub['prob'].mean():.1%}")
        print(f"  Avg prob_low : {sub['prob_low'].mean():.1%}")

    print()
    print(f"SELL YES would fire: {sell_fire.sum():,} / {len(res):,} "
          f"({sell_fire.mean():.1%})")
    if sell_fire.sum() > 0:
        sub = res[sell_fire]
        print(f"  Win rate      : {(1 - sub['yes_won']).mean():.1%}  (need >50% NO)")
        print(f"  Avg edge      : {sub['net_sell_atm'].mean():+.2%}")
        print(f"  Avg prob      : {sub['prob'].mean():.1%}")
        print(f"  Avg prob_high : {sub['prob_high'].mean():.1%}")

    # ── Break-even table ──────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("BREAK-EVEN MARKET PRICES  —  what Kalshi price triggers a trade?")
    print(sep)
    print(f"{'Bucket':<12}  {'BUY if ask ≤':>14}  {'SELL if bid ≥':>14}  "
          f"{'Spread':>8}")
    print("-" * 58)
    for lo, hi, label in zip(edges[:-1], edges[1:], labels):
        mask = (res["prob"] >= lo) & (res["prob"] < hi)
        sub  = res[mask]
        if len(sub) < 20:
            continue
        bb = sub["be_buy"].mean()
        bs = sub["be_sell"].mean()
        print(f"{label:<12}  {bb:>13.2%}  {bs:>13.2%}  {bs - bb:>7.2%}")

    # ── Vol calibration ───────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("VOL CALIBRATION  —  scaled sigma vs realized log-return std")
    print(sep)
    print(f"  (sigma shown is post-VOL_SCALE={VOL_SCALE})")
    print(f"{'Vol bucket':<22}  {'N':>6}  {'Model σ':>8}  "
          f"{'Realized σ':>10}  {'Ratio':>7}")
    print("-" * 60)

    res["vol_bucket"] = pd.qcut(
        res["sigma"], q=5,
        labels=["very low","low","medium","high","very high"]
    )
    vg = res.groupby("vol_bucket", observed=True).agg(
        n         = ("sigma",  "count"),
        model_sig = ("sigma",  "mean"),
        real_sig  = ("log_SK", "std"),
    ).dropna()
    vg["ratio"] = vg["real_sig"] / vg["model_sig"]

    for idx, row in vg.iterrows():
        flag = " ✓" if 0.8 <= row["ratio"] <= 1.2 else " ⚠"
        print(f"{str(idx):<22}  {int(row['n']):>6,}  {row['model_sig']:>8.5f}  "
              f"{row['real_sig']:>10.5f}  {row['ratio']:>7.3f}{flag}")

    overall_ratio = res["log_SK"].std() / res["sigma"].mean()
    print("-" * 60)
    print(f"{'Overall':<22}  {len(res):>6,}  {res['sigma'].mean():>8.5f}  "
          f"{res['log_SK'].std():>10.5f}  {overall_ratio:>7.3f}")
    if overall_ratio > 1.2:
        print(f"\n⚠  Still underestimates vol. "
              f"Suggested VOL_SCALE = {VOL_SCALE * overall_ratio:.4f}")
    elif overall_ratio < 0.8:
        print(f"\n⚠  Now overestimates vol. "
              f"Suggested VOL_SCALE = {VOL_SCALE * overall_ratio:.4f}")
    else:
        print(f"\n✓  Vol estimate is well-calibrated after scaling.")

    # ── Band coverage ─────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("BAND COVERAGE  —  does [prob_low, prob_high] bracket true rate?")
    print(sep)
    print(f"{'Bucket':<12}  {'N':>7}  {'Width':>7}  {'True rate':>10}  "
          f"{'Band':>20}  In band?")
    print("-" * 70)
    for lo, hi, label in zip(edges[:-1], edges[1:], labels):
        mask = (res["prob"] >= lo) & (res["prob"] < hi)
        sub  = res[mask]
        if len(sub) < 20:
            continue
        avg_lo    = sub["prob_low"].mean()
        avg_hi    = sub["prob_high"].mean()
        true_rate = sub["yes_won"].mean()
        width     = avg_hi - avg_lo
        in_band   = "✓ YES" if avg_lo <= true_rate <= avg_hi else "✗ NO"
        print(f"{label:<12}  {len(sub):>7,}  {width:>6.1%}  {true_rate:>9.1%}  "
              f"  [{avg_lo:.1%}, {avg_hi:.1%}]  {in_band}")

    # ── Band width distribution ───────────────────────────────────────────────
    print(f"\n{sep}")
    print("BAND WIDTH DISTRIBUTION")
    print(sep)
    print(f"  Mean  : {res['band_width'].mean():.3f}")
    print(f"  Median: {res['band_width'].median():.3f}")
    print(f"  p10   : {res['band_width'].quantile(0.10):.3f}")
    print(f"  p90   : {res['band_width'].quantile(0.90):.3f}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("SUMMARY  —  key findings")
    print(sep)
    print(f"  Samples         : {len(res):,}")
    print(f"  Windows covered : {res['window_start'].nunique():,}")
    print(f"  Brier score     : {brier:.4f}  (vs random 0.2500)")
    print(f"  Direction acc   : {dir_acc:.2%}  (vs random 50.00%)")
    print(f"  Mean cal error  : {mce:.2%}")
    print(f"  Platt slope     : {platt_slope:.4f}  (1.00 = perfect)")
    print(f"  Vol ratio       : {overall_ratio:.3f}  (1.00 = perfect)")
    print(f"  VOL_SCALE used  : {VOL_SCALE}")
    print(f"  ATM BUY  fire % : {buy_fire.mean():.1%}")
    print(f"  ATM SELL fire % : {sell_fire.mean():.1%}")
    print()
    print("  ── Update paper_test_edge.py with these if Platt slope is off ──")
    print(f"    PLATT_SLOPE     = {PLATT_SLOPE * platt_slope:.4f}")
    print(f"    PLATT_INTERCEPT = {PLATT_INTERCEPT + platt_intercept:.4f}")
    if abs(overall_ratio - 1.0) > 0.1:
        print(f"    VOL_SCALE       = {VOL_SCALE * overall_ratio:.4f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest updated paper_test_edge.py (v2 with VOL_SCALE + Platt)"
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA),
                        help="Path to btc_1m.parquet")
    parser.add_argument("--out",  default=str(DEFAULT_OUT),
                        help="Output CSV path")
    args = parser.parse_args()

    res = run_backtest(args.data)
    print_report(res)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_path, index=False)
    print(f"\nResults saved → {out_path}")


if __name__ == "__main__":
    main()