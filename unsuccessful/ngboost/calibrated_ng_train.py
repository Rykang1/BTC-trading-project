"""
big_ngboost_calibrated_v2.py

Alternative calibration using Platt scaling (logistic regression) on
distribution features rather than isotonic regression on CDF quantiles.

Why isotonic regression fails here:
    The NGBoost model's predicted CDF is well-calibrated for the continuous
    return distribution but has almost no directional signal — 85–90% of
    predictions cluster in the 40–60% probability range. Isotonic regression
    on quantiles can only remap existing predictions; it cannot extract
    directional signal that isn't there.

This approach instead:
    1. Extracts interpretable features from the predicted distribution
       (mean, std, signal-to-noise ratio, skew proxy, etc.)
    2. Trains a logistic regression directly on P(return > 0) using those
       features — optimized for binary cross-entropy, not quantile mapping
    3. Adds a temperature scaling pass to ensure the output probabilities
       are well-calibrated (not just accurate)
    4. Uses the same evaluation framework as the original script

Feature engineering from the distribution:
    - mean_bps          : predicted mean return (the main signal)
    - std_bps           : predicted uncertainty
    - snr               : mean / std  (signal-to-noise — key feature)
    - abs_mean          : |mean| (magnitude regardless of direction)
    - mean_sq_over_var  : mean² / std²  (Mahalanobis-style signal strength)
    - std_rank          : percentile rank of std (captures vol regime)
    - mean_rank         : percentile rank of mean (non-linear ranking)

Usage:
    python big_ngboost_calibrated_v2.py
    python big_ngboost_calibrated_v2.py --horizons 15
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit  # sigmoid
from scipy.stats import laplace
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


FEATURE_FILE        = Path("data/features/btc_1m_features.parquet")
LABEL_FILE          = Path("data/labels/btc_1m_labels.parquet")
UNCALIBRATED_DIR    = Path("ngboost/models/uncalibrated_ngboost")
CALIBRATED_DIR      = Path("ngboost/models/calibrated_ngboost_v2")
PREDICTION_DIR      = Path("data/big_ngboost_calibrated_v2")

HORIZONS            = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 60]
TARGET_SCALE        = 10_000.0
TRAIN_FRACTION      = 0.70
VALIDATION_FRACTION = 0.15
MIN_BUCKET_SAMPLES  = 50
MIN_BAND_WIDTH      = 0.05


# ── Data ──────────────────────────────────────────────────────────────────────

def load_aligned_data(target: str) -> tuple[pd.DataFrame, pd.Series]:
    features = pd.read_parquet(FEATURE_FILE)
    labels   = pd.read_parquet(LABEL_FILE)

    if target not in labels.columns:
        raise ValueError(
            f"Missing '{target}' in {LABEL_FILE}. "
            f"Available: {labels.columns.tolist()}"
        )

    data = features.join(labels[[target]], how="inner").sort_index()
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        raise ValueError(f"No usable rows for {target}")

    X = data[features.columns].astype(float)
    y = data[target].astype(float)
    return X, y


def chronological_purged_split(X, y, horizon_minutes):
    n         = len(X)
    train_end = int(n * TRAIN_FRACTION)
    val_end   = int(n * (TRAIN_FRACTION + VALIDATION_FRACTION))
    return (
        X.iloc[:train_end - horizon_minutes],
        y.iloc[:train_end - horizon_minutes],
        X.iloc[train_end:val_end - horizon_minutes],
        y.iloc[train_end:val_end - horizon_minutes],
        X.iloc[val_end:],
        y.iloc[val_end:],
    )


# ── Distribution feature extraction ──────────────────────────────────────────

def extract_dist_features(
    model,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run NGBoost pred_dist and extract features for the Platt calibrator.

    Returns:
        features  : (n, 7) array of engineered distribution features
        mean_bps  : raw predicted mean (kept for output)
        std_bps   : raw predicted std  (kept for output)
    """
    dist     = model.pred_dist(X)
    mean_bps = dist.params["loc"]
    std_bps  = np.maximum(dist.params["scale"], 1e-6)

    snr            = mean_bps / std_bps
    abs_mean       = np.abs(mean_bps)
    mean_sq_var    = (mean_bps ** 2) / (std_bps ** 2)
    # Percentile ranks — captures non-linear regime effects
    std_rank  = (np.argsort(np.argsort(std_bps))  / len(std_bps)).astype(float)
    mean_rank = (np.argsort(np.argsort(mean_bps)) / len(mean_bps)).astype(float)
    # Raw laplace P(return > 0) — the uncalibrated model probability
    raw_prob_above = 1.0 - laplace.cdf(0.0, loc=mean_bps, scale=std_bps)

    features = np.column_stack([
        mean_bps,
        std_bps,
        snr,
        abs_mean,
        mean_sq_var,
        std_rank,
        mean_rank,
        raw_prob_above,
    ])

    return features, mean_bps, std_bps


FEATURE_NAMES = [
    "mean_bps", "std_bps", "snr", "abs_mean",
    "mean_sq_var", "std_rank", "mean_rank", "raw_prob_above",
]


# ── Platt calibrator ──────────────────────────────────────────────────────────

class PlattCalibrator:
    """
    Logistic regression on distribution features + temperature scaling.

    Step 1: Fit logistic regression on val set features → P(return > 0).
            Uses L2 regularization and class-weight balancing.

    Step 2: Temperature scaling — fit a single scalar T on val set that
            minimizes binary cross-entropy of logit(prob) / T.
            This corrects overconfidence/underconfidence without changing
            the ranking of predictions.
    """

    def __init__(self) -> None:
        self.scaler  = StandardScaler()
        self.lr      = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
            solver="lbfgs",
        )
        self.temperature: float = 1.0

    def fit(
        self,
        features_val: np.ndarray,
        y_val_bps: np.ndarray,
    ) -> "PlattCalibrator":
        y_binary = (y_val_bps > 0).astype(int)

        # Step 1: logistic regression
        X_scaled = self.scaler.fit_transform(features_val)
        self.lr.fit(X_scaled, y_binary)

        # Step 2: temperature scaling on val set
        logits = self.lr.decision_function(X_scaled)
        self.temperature = self._fit_temperature(logits, y_binary)

        return self

    def _fit_temperature(
        self,
        logits: np.ndarray,
        y_binary: np.ndarray,
    ) -> float:
        """Find T that minimises binary cross-entropy of sigmoid(logit/T)."""
        def nll(T: float) -> float:
            T = max(T, 1e-3)
            prob = expit(logits / T)
            prob = np.clip(prob, 1e-7, 1 - 1e-7)
            return -float(np.mean(
                y_binary * np.log(prob) + (1 - y_binary) * np.log(1 - prob)
            ))

        result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        return float(result.x)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return calibrated P(return > 0) for each row."""
        X_scaled = self.scaler.transform(features)
        logits   = self.lr.decision_function(X_scaled)
        prob     = expit(logits / self.temperature)
        return np.clip(prob, 1e-6, 1 - 1e-6)

    def feature_importance(self) -> pd.Series:
        """Logistic regression coefficients (after scaling)."""
        return pd.Series(
            self.lr.coef_[0],
            index=FEATURE_NAMES,
        ).sort_values(key=abs, ascending=False)


# ── Coverage curve ────────────────────────────────────────────────────────────

def build_coverage_curve(
    prob_above: np.ndarray,
    actual_above: np.ndarray,
) -> dict:
    """
    Measure empirical P(YES) in each 1% prob_above bucket.
    Sparse buckets stored as NaN — interpolated at inference.
    """
    prob_levels        = []
    calibration_errors = []

    for level_pct in range(1, 100, 1):
        level      = level_pct / 100
        mask       = (prob_above >= level - 0.005) & (prob_above < level + 0.005)
        n_bucket   = mask.sum()
        prob_levels.append(level)

        if n_bucket < MIN_BUCKET_SAMPLES:
            calibration_errors.append(np.nan)
            continue

        empirical = float(actual_above[mask].mean())
        calibration_errors.append(abs(empirical - level))

    return {
        "prob_levels":        prob_levels,
        "calibration_errors": calibration_errors,
    }


def interpolate_coverage_error(
    prob_above: float | np.ndarray,
    coverage_curve: dict,
) -> float | np.ndarray:
    levels = np.array(coverage_curve["prob_levels"])
    errors = np.array(coverage_curve["calibration_errors"], dtype=float)
    valid  = ~np.isnan(errors)
    if valid.sum() < 2:
        return np.full_like(np.asarray(prob_above, dtype=float), 0.05)
    return np.interp(prob_above, levels[valid], errors[valid])


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(
    prob_above: np.ndarray,
    actual_above: np.ndarray,
    tag: str,
    calibrator: PlattCalibrator,
) -> dict:
    sep = "-" * 55

    # Reliability diagram
    print(f"\n{tag} — reliability diagram on prob_above (test set):")
    print(f"  {'Bucket':<12} {'N':>7} {'Model avg':>10} {'Actual':>8} {'Error':>8}")
    print(f"  {sep}")

    edges  = [0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.01]
    labels = ["0–10%","10–20%","20–30%","30–40%","40–50%",
              "50–60%","60–70%","70–80%","80–90%","90–100%"]

    cal_errors = []
    for lo, hi, label in zip(edges[:-1], edges[1:], labels):
        mask = (prob_above >= lo) & (prob_above < hi)
        n    = mask.sum()
        if n < MIN_BUCKET_SAMPLES:
            print(f"  {label:<12} {n:>7}  (too few samples)")
            continue
        avg_model = float(prob_above[mask].mean())
        actual    = float(actual_above[mask].mean())
        error     = abs(actual - avg_model)
        cal_errors.append(error)
        status = "✓" if error < 0.05 else "⚠"
        print(f"  {label:<12} {n:>7,} {avg_model:>9.1%} {actual:>7.1%} "
              f"{error:>+7.1%}  {status}")

    mean_cal_err = float(np.mean(cal_errors)) if cal_errors else float("nan")
    print(f"  {'Mean error':<12} {'':>7} {'':>10} {'':>8} {mean_cal_err:>+7.1%}")

    # Accuracy metrics
    brier = float(((prob_above - actual_above) ** 2).mean())
    eps   = 1e-7
    ll    = -float((
        actual_above       * np.log(prob_above       + eps) +
        (1 - actual_above) * np.log(1 - prob_above   + eps)
    ).mean())
    dir_acc = float(((prob_above >= 0.5).astype(int) == actual_above.astype(int)).mean())

    print(f"\n{tag} — accuracy metrics:")
    print(f"  Brier score        : {brier:.4f}  (random=0.2500)")
    print(f"  Log loss           : {ll:.4f}  (random=0.6931)")
    print(f"  Direction accuracy : {dir_acc:.2%}  (random=50.00%)")
    print(f"  Mean cal. error    : {mean_cal_err:.2%}")
    print(f"  Temperature        : {calibrator.temperature:.4f}")

    print(f"\n{tag} — feature importance (logistic regression coefficients):")
    for fname, coef in calibrator.feature_importance().items():
        bar = "█" * int(abs(coef) * 10)
        sign = "+" if coef > 0 else "-"
        print(f"  {fname:<20} {sign}{abs(coef):.4f}  {bar}")

    # Prediction spread
    print(f"\n{tag} — prediction distribution:")
    pcts = np.percentile(prob_above, [1, 5, 10, 25, 50, 75, 90, 95, 99])
    print(f"  p1={pcts[0]:.2%}  p5={pcts[1]:.2%}  p10={pcts[2]:.2%}  "
          f"p25={pcts[3]:.2%}  p50={pcts[4]:.2%}  "
          f"p75={pcts[5]:.2%}  p90={pcts[6]:.2%}  p95={pcts[7]:.2%}  p99={pcts[8]:.2%}")
    n_outside_40_60 = int(((prob_above < 0.40) | (prob_above > 0.60)).sum())
    print(f"  Outside 40–60%: {n_outside_40_60:,} / {len(prob_above):,} "
          f"({n_outside_40_60/len(prob_above):.1%}) — tradeable signals")

    return {
        "brier":            brier,
        "log_loss":         ll,
        "dir_acc":          dir_acc,
        "mean_cal_error":   mean_cal_err,
        "temperature":      calibrator.temperature,
        "n_tradeable":      n_outside_40_60,
    }


# ── Per-horizon calibration ───────────────────────────────────────────────────

def horizon_label(n: int) -> str:
    return "1h" if n == 60 else f"{n}m"


def calibrate_horizon(horizon: int) -> None:
    tag        = horizon_label(horizon)
    target     = f"future_log_return_{tag}"
    model_path = UNCALIBRATED_DIR / f"ngboost_{tag}.joblib"

    print(f"\n{'=' * 60}")
    print(f"Calibrating horizon: {tag}  (Platt + temperature scaling)")
    print(f"{'=' * 60}")

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    bundle = joblib.load(model_path)
    model  = bundle["model"]

    X, y = load_aligned_data(target)
    _, _, X_val, y_val, X_test, y_test = \
        chronological_purged_split(X, y, horizon)

    y_val_bps  = y_val.to_numpy()  * TARGET_SCALE
    y_test_bps = y_test.to_numpy() * TARGET_SCALE

    print(f"Val rows: {len(X_val):,}  Test rows: {len(X_test):,}")

    # Extract distribution features
    print("Extracting distribution features (val)...")
    feat_val,  mean_val,  std_val  = extract_dist_features(model, X_val)
    print("Extracting distribution features (test)...")
    feat_test, mean_test, std_test = extract_dist_features(model, X_test)

    # Fit Platt calibrator on val set
    print("Fitting Platt calibrator...")
    calibrator = PlattCalibrator()
    calibrator.fit(feat_val, y_val_bps)

    # Get calibrated prob_above on test set
    prob_above   = calibrator.predict_proba(feat_test)
    actual_above = (y_test_bps > 0).astype(float)

    # Build coverage curve
    coverage_curve = build_coverage_curve(prob_above, actual_above)
    n_sparse = sum(1 for e in coverage_curve["calibration_errors"] if np.isnan(e))
    print(f"Coverage curve: {99 - n_sparse}/99 buckets populated, "
          f"{n_sparse} sparse")

    # Evaluate
    metrics = evaluate(prob_above, actual_above, tag, calibrator)

    # Uncertainty bands
    cal_errors = interpolate_coverage_error(prob_above, coverage_curve)
    half       = MIN_BAND_WIDTH / 2.0
    prob_low   = np.clip(np.minimum(prob_above - cal_errors, prob_above - half), 0.0, 1.0)
    prob_high  = np.clip(np.maximum(prob_above + cal_errors, prob_above + half), 0.0, 1.0)

    # Save calibrated bundle
    CALIBRATED_DIR.mkdir(parents=True, exist_ok=True)
    calibrated_path = CALIBRATED_DIR / f"ngboost_{tag}.joblib"
    joblib.dump(
        {
            **bundle,
            "calibrator_v2":  calibrator,
            "calibrator_type": "platt_temperature",
            "coverage_curve": coverage_curve,
            "calibrated":     True,
            # Disabled — band width filters trades instead
            "no_trade_low":   0.0,
            "no_trade_high":  0.0,
            "metrics":        metrics,
        },
        calibrated_path,
    )

    # Save predictions
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame({
        "actual_log_return":         y_test_bps / TARGET_SCALE,
        "predicted_mean_log_return": mean_test  / TARGET_SCALE,
        "predicted_std_log_return":  std_test   / TARGET_SCALE,
        "prob_above":                prob_above,
        "calibration_error":         cal_errors,
        "prob_low":                  prob_low,
        "prob_high":                 prob_high,
        "yes_won":                   actual_above.astype(int),
    }, index=X_test.index)
    predictions.to_parquet(PREDICTION_DIR / f"ngboost_{tag}_test.parquet")

    print(f"\nSaved → {calibrated_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--horizons", nargs="+", type=int, default=HORIZONS,
        help="Which horizons to calibrate (e.g. --horizons 15)"
    )
    args = parser.parse_args()

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(f"Features not found: {FEATURE_FILE}")
    if not LABEL_FILE.exists():
        raise FileNotFoundError(f"Labels not found: {LABEL_FILE}")

    for horizon in args.horizons:
        calibrate_horizon(horizon)

    labels = [horizon_label(h) for h in args.horizons]
    print(f"\nAll done. Calibrated {len(args.horizons)} models: {labels}")
    print(f"Models saved to: {CALIBRATED_DIR}")
    print(
        "\nTo use in paper_test_edge.py:\n"
        "  bundle = joblib.load('ngboost_15m.joblib')\n"
        "  calibrator = bundle['calibrator_v2']\n"
        "  feat, mean_bps, std_bps = extract_dist_features(model, X_live)\n"
        "  prob_above = calibrator.predict_proba(feat)[0]"
    )


if __name__ == "__main__":
    main()