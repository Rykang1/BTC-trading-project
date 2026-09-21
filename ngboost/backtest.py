"""
ng_boost/ml_paper_test_uncalibrated.py

Backtests the raw uncalibrated NGBoost model directly — no isotonic
regression, no Platt scaling. Useful for diagnosing whether the base
model has any signal before calibration is applied.

Evaluates two probability definitions side by side:
    1. P_dist : 1 - laplace.cdf(0, mean, std)
               The model's raw predicted probability that return > 0.
               This is what the original paper_test_edge.py computed.

    2. P_snr  : sigmoid(snr * scale)
               A simple logistic transformation of signal-to-noise ratio
               (mean / std). SNR is the strongest single predictor found
               in the Platt scaling experiment. This is a zero-parameter
               baseline to check whether the model has latent directional
               signal that calibration was suppressing.

Usage:
    python ng_boost/ml_paper_test_uncalibrated.py
    python ng_boost/ml_paper_test_uncalibrated.py --horizon 15
    python ng_boost/ml_paper_test_uncalibrated.py --horizon 15 --all-horizons
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import laplace


# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULT_MODEL_DIR = Path("ngboost/models/uncalibrated_ngboost")
DEFAULT_FEATURES  = Path("data/features/btc_1m_features.parquet")
DEFAULT_LABELS    = Path("data/labels/btc_1m_labels.parquet")
DEFAULT_OUT_DIR   = Path("ng_boost/results")

TARGET_SCALE        = 10_000.0
TRAIN_FRACTION      = 0.70
VALIDATION_FRACTION = 0.15
MIN_BUCKET_SAMPLES  = 50
HORIZONS            = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 60]


# ── Data ──────────────────────────────────────────────────────────────────────

def horizon_label(n: int) -> str:
    return "1h" if n == 60 else f"{n}m"


def load_test_split(
    features_path: str,
    labels_path: str,
    horizon_minutes: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    features = pd.read_parquet(features_path)
    labels   = pd.read_parquet(labels_path)
    tag      = horizon_label(horizon_minutes)
    target   = f"future_log_return_{tag}"

    if target not in labels.columns:
        available = [c for c in labels.columns if "future" in c]
        raise ValueError(
            f"'{target}' not in labels. Available: {available[:8]}"
        )

    data = features.join(labels[[target]], how="inner").sort_index()
    data = data.replace([np.inf, -np.inf], np.nan).dropna()

    n       = len(data)
    val_end = int(n * (TRAIN_FRACTION + VALIDATION_FRACTION))
    test    = data.iloc[val_end:]

    feature_cols = [c for c in features.columns if c in test.columns]
    X_test       = test[feature_cols].astype(float)
    y_test_bps   = test[target].to_numpy() * TARGET_SCALE

    print(f"  Test rows : {len(X_test):,}  "
          f"({X_test.index[0].date()} → {X_test.index[-1].date()})")
    return X_test, y_test_bps


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(
    model,
    feature_cols: list[str],
    X_test: pd.DataFrame,
    y_test_bps: np.ndarray,
) -> pd.DataFrame:
    """
    Run pred_dist and compute both probability definitions.
    """
    missing = [c for c in feature_cols if c not in X_test.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} features: {missing[:5]}...")

    X = X_test[feature_cols]
    print(f"  Running pred_dist on {len(X):,} rows...")
    dist     = model.pred_dist(X)
    mean_bps = dist.params["loc"]
    std_bps  = np.maximum(dist.params["scale"], 1e-6)

    # Definition 1: raw laplace P(return > 0)
    p_dist = 1.0 - laplace.cdf(0.0, loc=mean_bps, scale=std_bps)
    p_dist = np.clip(p_dist, 1e-6, 1 - 1e-6)

    # Definition 2: sigmoid of SNR — zero-parameter directional baseline
    snr    = mean_bps / std_bps
    # Scale chosen so SNR of ±2 maps to roughly ±70% probability
    p_snr  = expit(snr * 0.8)
    p_snr  = np.clip(p_snr, 1e-6, 1 - 1e-6)

    yes_won = (y_test_bps > 0).astype(int)

    return pd.DataFrame({
        "mean_bps":  mean_bps,
        "std_bps":   std_bps,
        "snr":       snr,
        "p_dist":    p_dist,
        "p_snr":     p_snr,
        "yes_won":   yes_won,
        "actual_bps": y_test_bps,
    }, index=X_test.index)


# ── Reporting ─────────────────────────────────────────────────────────────────

def calibration_table(
    prob: np.ndarray,
    actual: np.ndarray,
    label: str,
) -> float:
    """Print reliability diagram, return mean calibration error."""
    edges  = [0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.01]
    labels = ["0–10%","10–20%","20–30%","30–40%","40–50%",
              "50–60%","60–70%","70–80%","80–90%","90–100%"]

    print(f"\n  Reliability diagram — {label}:")
    print(f"  {'Bucket':<12} {'N':>7} {'Model avg':>10} {'Actual':>8} {'Error':>8}")
    print(f"  {'-' * 52}")

    cal_errors = []
    for lo, hi, lbl in zip(edges[:-1], edges[1:], labels):
        mask = (prob >= lo) & (prob < hi)
        n    = mask.sum()
        if n < MIN_BUCKET_SAMPLES:
            print(f"  {lbl:<12} {n:>7}  (too few samples)")
            continue
        avg_m  = float(prob[mask].mean())
        actual_r = float(actual[mask].mean())
        error  = actual_r - avg_m
        cal_errors.append(abs(error))
        status = "✓" if abs(error) < 0.05 else "⚠"
        print(f"  {lbl:<12} {n:>7,} {avg_m:>9.1%} {actual_r:>7.1%} "
              f"{error:>+7.1%}  {status}")

    mce = float(np.mean(cal_errors)) if cal_errors else float("nan")
    print(f"  {'Mean error':<12} {'':>7} {'':>10} {'':>8} {mce:>+7.1%}")
    return mce


def accuracy_metrics(
    prob: np.ndarray,
    actual: np.ndarray,
    label: str,
) -> dict:
    brier   = float(((prob - actual) ** 2).mean())
    eps     = 1e-7
    ll      = -float((
        actual * np.log(prob + eps) + (1 - actual) * np.log(1 - prob + eps)
    ).mean())
    dir_acc = float(((prob >= 0.5).astype(int) == actual.astype(int)).mean())

    outside = int(((prob < 0.40) | (prob > 0.60)).sum())
    n       = len(prob)

    print(f"\n  Accuracy — {label}:")
    print(f"    Brier score        : {brier:.4f}  (random=0.2500, perfect=0.0000)")
    print(f"    Log loss           : {ll:.4f}  (random=0.6931, perfect=0.0000)")
    print(f"    Direction accuracy : {dir_acc:.2%}  (random=50.00%)")
    print(f"    Outside 40–60%     : {outside:,} / {n:,} ({outside/n:.1%})")

    return {"brier": brier, "log_loss": ll, "dir_acc": dir_acc,
            "pct_outside": outside / n}


def distribution_stats(res: pd.DataFrame, tag: str) -> None:
    """Print model distribution quality — independent of direction."""
    mean_bps = res["mean_bps"].values
    std_bps  = res["std_bps"].values
    y        = res["actual_bps"].values

    # NLL of actual returns under predicted distribution
    nll = -float(np.mean(laplace.logpdf(y, loc=mean_bps,
                                         scale=np.maximum(std_bps, 1e-6))))

    # Coverage at standard levels
    print(f"\n  Distribution quality — {tag}:")
    print(f"    NLL (actual returns under predicted dist): {nll:.4f}")
    print(f"    Mean predicted std : {std_bps.mean():.2f} bps")
    print(f"    Mean |actual|      : {np.abs(y).mean():.2f} bps")
    print(f"    Std of actual      : {y.std():.2f} bps")

    for level in [0.50, 0.70, 0.90]:
        tail  = (1 - level) / 2
        lo    = laplace.ppf(tail,       loc=mean_bps, scale=std_bps)
        hi    = laplace.ppf(1 - tail,   loc=mean_bps, scale=std_bps)
        cov   = float(np.mean((y >= lo) & (y <= hi)))
        print(f"    {int(level*100)}% interval coverage: {cov:.3f}  (target={level:.3f})")

    # SNR distribution
    snr = res["snr"].values
    print(f"\n    SNR distribution:")
    pcts = np.percentile(np.abs(snr), [50, 75, 90, 95, 99])
    print(f"    |SNR| p50={pcts[0]:.3f}  p75={pcts[1]:.3f}  "
          f"p90={pcts[2]:.3f}  p95={pcts[3]:.3f}  p99={pcts[4]:.3f}")
    n_high_snr = int((np.abs(snr) > 1.0).sum())
    print(f"    |SNR| > 1.0: {n_high_snr:,} / {len(snr):,} ({n_high_snr/len(snr):.1%})")


def print_report(res: pd.DataFrame, tag: str) -> dict:
    sep = "=" * 65
    print(f"\n{sep}")
    print(f"UNCALIBRATED MODEL BACKTEST  —  horizon {tag}")
    print(sep)

    actual = res["yes_won"].values.astype(float)

    # ── P_dist: raw laplace P(return > 0) ─────────────────────────────────────
    mce_dist = calibration_table(res["p_dist"].values, actual, "P_dist = 1 - laplace.cdf(0)")
    m_dist   = accuracy_metrics(res["p_dist"].values,  actual, "P_dist")

    # ── P_snr: sigmoid(snr * 0.8) ─────────────────────────────────────────────
    mce_snr = calibration_table(res["p_snr"].values, actual, "P_snr = sigmoid(snr × 0.8)")
    m_snr   = accuracy_metrics(res["p_snr"].values,  actual, "P_snr")

    # ── Distribution quality (model-independent of direction) ─────────────────
    distribution_stats(res, tag)

    # ── Side-by-side comparison ────────────────────────────────────────────────
    print(f"\n{'-' * 65}")
    print(f"  COMPARISON SUMMARY  —  {tag}")
    print(f"  {'Metric':<22} {'P_dist':>12} {'P_snr':>12} {'Random':>10}")
    print(f"  {'-' * 58}")
    print(f"  {'Brier score':<22} {m_dist['brier']:>12.4f} {m_snr['brier']:>12.4f} {'0.2500':>10}")
    print(f"  {'Log loss':<22} {m_dist['log_loss']:>12.4f} {m_snr['log_loss']:>12.4f} {'0.6931':>10}")
    print(f"  {'Direction accuracy':<22} {m_dist['dir_acc']:>11.2%} {m_snr['dir_acc']:>11.2%} {'50.00%':>10}")
    print(f"  {'Mean cal. error':<22} {mce_dist:>11.2%} {mce_snr:>11.2%} {'N/A':>10}")
    print(f"  {'% outside 40-60%':<22} {m_dist['pct_outside']:>11.1%} {m_snr['pct_outside']:>11.1%} {'100%':>10}")

    return {
        "tag":          tag,
        "p_dist_brier": m_dist["brier"],
        "p_dist_acc":   m_dist["dir_acc"],
        "p_snr_brier":  m_snr["brier"],
        "p_snr_acc":    m_snr["dir_acc"],
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest uncalibrated NGBoost models"
    )
    parser.add_argument(
        "--horizon", type=int, default=15,
        help="Single horizon to test (default: 15)"
    )
    parser.add_argument(
        "--all-horizons", action="store_true",
        help="Run all horizons and print a summary table"
    )
    parser.add_argument(
        "--model-dir", default=str(DEFAULT_MODEL_DIR),
        help="Directory containing ngboost_Xm.joblib files"
    )
    parser.add_argument(
        "--features", default=str(DEFAULT_FEATURES),
    )
    parser.add_argument(
        "--labels", default=str(DEFAULT_LABELS),
    )
    parser.add_argument(
        "--out-dir", default=str(DEFAULT_OUT_DIR),
    )
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    out_dir   = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    horizons = HORIZONS if args.all_horizons else [args.horizon]
    summary  = []

    for horizon in horizons:
        tag        = horizon_label(horizon)
        model_path = model_dir / f"ngboost_{tag}.joblib"

        print(f"\n{'=' * 65}")
        print(f"Loading model: {model_path}")

        if not model_path.exists():
            print(f"  SKIP — file not found: {model_path}")
            continue

        bundle       = joblib.load(model_path)
        model        = bundle["model"]
        feature_cols = bundle["feature_columns"]
        print(f"  Features: {len(feature_cols)}")

        X_test, y_test_bps = load_test_split(
            args.features, args.labels, horizon
        )

        res = run_inference(model, feature_cols, X_test, y_test_bps)

        metrics = print_report(res, tag)
        summary.append(metrics)

        out_path = out_dir / f"uncalibrated_backtest_{tag}.csv"
        res.to_csv(out_path)
        print(f"\n  Results saved → {out_path}")

    # ── Cross-horizon summary ─────────────────────────────────────────────────
    if len(summary) > 1:
        print(f"\n{'=' * 65}")
        print("CROSS-HORIZON SUMMARY")
        print(f"{'=' * 65}")
        print(f"  {'Horizon':<10} {'P_dist acc':>12} {'P_snr acc':>12} "
              f"{'P_dist Brier':>14} {'P_snr Brier':>13}")
        print(f"  {'-' * 63}")
        for m in summary:
            print(f"  {m['tag']:<10} {m['p_dist_acc']:>11.2%} {m['p_snr_acc']:>11.2%} "
                  f"  {m['p_dist_brier']:>12.4f}   {m['p_snr_brier']:>11.4f}")

        best_snr  = max(summary, key=lambda x: x["p_snr_acc"])
        best_dist = max(summary, key=lambda x: x["p_dist_acc"])
        print(f"\n  Best P_snr  direction accuracy: {best_snr['tag']} "
              f"({best_snr['p_snr_acc']:.2%})")
        print(f"  Best P_dist direction accuracy: {best_dist['tag']} "
              f"({best_dist['p_dist_acc']:.2%})")


if __name__ == "__main__":
    main()