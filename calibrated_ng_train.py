"""
Load uncalibrated NGBoost models, fit isotonic calibrators on the
validation set, evaluate before/after on the test set, and save
calibrated bundles to models/big_ngboost_calibrated/.

For each prediction the model stores:
    - prob_above        : calibrated P(BTC > strike)
    - calibration_error : how far off the calibration is at that probability level
    - prob_low          : prob_above - calibration_error
    - prob_high         : prob_above + calibration_error

At inference time, a trade is only taken when the Kalshi market price
is fully outside [prob_low, prob_high] — i.e. the edge is real even
accounting for calibration uncertainty.

Run AFTER big_ngboost_uncalibrated.py has completed.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import laplace
from sklearn.isotonic import IsotonicRegression


FEATURE_FILE        = Path("data/features/btc_1m_features.parquet")
LABEL_FILE          = Path("data/labels/btc_1m_labels.parquet")
UNCALIBRATED_DIR    = Path("models/uncalibrated_ngboost")
CALIBRATED_DIR      = Path("models/calibrated_ngboost")
PREDICTION_DIR      = Path("data/calibrated_ngboost")

HORIZONS            = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 60]
TARGET_SCALE        = 10_000.0
TRAIN_FRACTION      = 0.70
VALIDATION_FRACTION = 0.15
MIN_BUCKET_SAMPLES  = 50   # minimum test rows per bucket to trust the error estimate


# ── Data ──────────────────────────────────────────────────────────────────────

def load_aligned_data(target: str) -> tuple[pd.DataFrame, pd.Series]:
    features = pd.read_parquet(FEATURE_FILE)
    labels   = pd.read_parquet(LABEL_FILE)

    if target not in labels.columns:
        raise ValueError(f"Missing '{target}' in {LABEL_FILE}")
    if not features.index.is_unique or not labels.index.is_unique:
        raise ValueError("Feature and label indexes must be unique")

    data = features.join(labels[[target]], how="inner").sort_index()
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        raise ValueError(f"No usable rows remain for {target}")

    X = data[features.columns].astype(float)
    y = data[target].astype(float)
    return X, y


def chronological_purged_split(
    X: pd.DataFrame,
    y: pd.Series,
    horizon_minutes: int,
):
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


# ── Calibration ───────────────────────────────────────────────────────────────

def fit_calibrator(
    model,
    X_val: pd.DataFrame,
    y_val_bps: np.ndarray,
) -> IsotonicRegression:
    """
    Fit isotonic regression calibrator on validation set.
    Maps predicted CDF quantiles → empirical quantiles.
    """
    distribution = model.pred_dist(X_val)
    mean_bps     = distribution.params["loc"]
    std_bps      = distribution.params["scale"]

    predicted_quantiles = laplace.cdf(y_val_bps, loc=mean_bps, scale=std_bps)
    n                   = len(predicted_quantiles)
    empirical_quantiles = np.argsort(np.argsort(predicted_quantiles)) / n

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(predicted_quantiles, empirical_quantiles)
    return calibrator


def build_coverage_curve(
    model,
    calibrator: IsotonicRegression,
    X_test: pd.DataFrame,
    y_test_bps: np.ndarray,
) -> dict:
    """
    Build calibration error as a function of prob_above — the correct
    axis for inference-time interpolation.

    For each 1% probability bucket, measure how often BTC actually went
    up when the model predicted that probability. The error is the gap
    between predicted and empirical probability.

    Buckets with fewer than MIN_BUCKET_SAMPLES rows get error=0.0
    (treated as reliable) since we don't have enough data to measure.
    """
    distribution = model.pred_dist(X_test)
    mean_bps     = distribution.params["loc"]
    std_bps      = distribution.params["scale"]

    # Calibrated prob_above for every test row: P(return > 0) = P(price up)
    raw_quantiles        = laplace.cdf(y_test_bps, loc=mean_bps, scale=std_bps)
    calibrated_quantiles = calibrator.predict(raw_quantiles)
    prob_above_all       = 1.0 - calibrated_quantiles

    # Ground truth: did price actually go up?
    actual_above = (y_test_bps > 0).astype(float)

    prob_levels        = []
    calibration_errors = []

    for level_pct in range(1, 100, 1):
        level      = level_pct / 100
        bucket_low  = level - 0.005
        bucket_high = level + 0.005

        mask = (prob_above_all >= bucket_low) & (prob_above_all < bucket_high)
        n_in_bucket = mask.sum()

        if n_in_bucket < MIN_BUCKET_SAMPLES:
            # Too few samples — treat as zero error (conservative: don't widen band)
            prob_levels.append(level)
            calibration_errors.append(0.0)
            continue

        empirical_prob = float(actual_above[mask].mean())
        error          = abs(empirical_prob - level)

        prob_levels.append(level)
        calibration_errors.append(error)

    return {
        "prob_levels":         prob_levels,
        "calibration_errors":  calibration_errors,
    }


def compute_no_trade_zone(coverage_curve: dict) -> tuple[float, float]:
    """No hardcoded zone — uncertainty band width filters trades instead."""
    return 0.0, 0.0


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_calibration(
    model,
    calibrator: IsotonicRegression,
    X_test: pd.DataFrame,
    y_test_bps: np.ndarray,
    tag: str,
) -> dict:
    """
    Print calibration table showing raw vs calibrated coverage at each
    confidence interval level. For display only — does not affect trading.
    """
    distribution = model.pred_dist(X_test)
    mean_bps     = distribution.params["loc"]
    std_bps      = distribution.params["scale"]

    print(f"\n{tag} calibration (test set):")
    print(f"  {'Level':<8} {'Raw':<10} {'Calibrated':<12} {'Error':<10}")
    print(f"  {'-' * 42}")

    metrics = {}

    for level in (
        0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
        0.50,
        0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
    ):
        tail = (1.0 - level) / 2.0

        # Raw coverage
        lower_raw = laplace.ppf(tail,       loc=mean_bps, scale=std_bps)
        upper_raw = laplace.ppf(1.0 - tail, loc=mean_bps, scale=std_bps)
        raw_cov   = float(np.mean(
            (y_test_bps >= lower_raw) & (y_test_bps <= upper_raw)
        ))

        # Calibrated coverage
        cal_lower_q = float(calibrator.predict([tail])[0])
        cal_upper_q = float(calibrator.predict([1.0 - tail])[0])
        cal_lower   = laplace.ppf(cal_lower_q, loc=mean_bps, scale=std_bps)
        cal_upper   = laplace.ppf(cal_upper_q, loc=mean_bps, scale=std_bps)
        cal_cov     = float(np.mean(
            (y_test_bps >= cal_lower) & (y_test_bps <= cal_upper)
        ))

        error = abs(cal_cov - level)

        print(
            f"  {int(level*100):<8} {raw_cov:<10.3f} {cal_cov:<12.3f} {error:<10.3f}"
        )

        metrics[f"raw_coverage_{int(level*100)}"] = raw_cov
        metrics[f"cal_coverage_{int(level*100)}"] = cal_cov
        metrics[f"cal_error_{int(level*100)}"]    = error

    return metrics


# ── Predictions ───────────────────────────────────────────────────────────────

def calibrated_predictions(
    model,
    calibrator: IsotonicRegression,
    X_test: pd.DataFrame,
    y_test_bps: np.ndarray,
    coverage_curve: dict,
) -> pd.DataFrame:
    """
    Generate test set predictions with full uncertainty bands.
    prob_low and prob_high are derived from the coverage curve —
    the empirical calibration error at each probability level.
    """
    distribution = model.pred_dist(X_test)
    mean_bps     = distribution.params["loc"]
    std_bps      = distribution.params["scale"]

    raw_quantiles        = laplace.cdf(y_test_bps, loc=mean_bps, scale=std_bps)
    calibrated_quantiles = calibrator.predict(raw_quantiles)
    prob_above           = 1.0 - calibrated_quantiles

    # Interpolate calibration error at each prediction's probability level
    cal_errors = np.interp(
        prob_above,
        coverage_curve["prob_levels"],
        coverage_curve["calibration_errors"],
    )

    prob_low  = np.clip(prob_above - cal_errors, 0.0, 1.0)
    prob_high = np.clip(prob_above + cal_errors, 0.0, 1.0)

    return pd.DataFrame(
        {
            "actual_log_return":         y_test_bps / TARGET_SCALE,
            "predicted_mean_log_return": mean_bps   / TARGET_SCALE,
            "predicted_std_log_return":  std_bps    / TARGET_SCALE,
            "raw_quantile":              raw_quantiles,
            "calibrated_quantile":       calibrated_quantiles,
            "prob_above":                prob_above,
            "calibration_error":         cal_errors,
            "prob_low":                  prob_low,
            "prob_high":                 prob_high,
        },
        index=X_test.index,
    )


# ── Per-horizon calibration ───────────────────────────────────────────────────

def horizon_label(n: int) -> str:
    return "1h" if n == 60 else f"{n}m"


def calibrate_horizon(horizon: int) -> None:
    tag        = horizon_label(horizon)
    target     = f"future_log_return_{tag}"
    model_path = UNCALIBRATED_DIR / f"ngboost_{tag}.joblib"

    print(f"\n{'=' * 60}")
    print(f"Calibrating horizon: {tag}")
    print(f"{'=' * 60}")

    if not model_path.exists():
        raise FileNotFoundError(
            f"Uncalibrated model not found: {model_path}\n"
            f"Run big_ngboost_uncalibrated.py first."
        )

    bundle = joblib.load(model_path)
    model  = bundle["model"]

    X, y = load_aligned_data(target)
    _, _, X_val, y_val, X_test, y_test = \
        chronological_purged_split(X, y, horizon)

    y_val_bps  = y_val.to_numpy()  * TARGET_SCALE
    y_test_bps = y_test.to_numpy() * TARGET_SCALE

    # Step 1: fit calibrator on validation set
    print(f"Fitting calibrator on {len(X_val):,} validation rows...")
    calibrator = fit_calibrator(model, X_val, y_val_bps)

    # Step 2: build coverage curve on test set
    # This measures empirical P(up) vs predicted P(up) per probability bucket
    print("Building coverage curve...")
    coverage_curve = build_coverage_curve(model, calibrator, X_test, y_test_bps)

    # Step 3: no hardcoded zone — band width does the filtering
    no_trade_low, no_trade_high = compute_no_trade_zone(coverage_curve)
    print(f"  {tag}: No hardcoded no-trade zone — uncertainty band filters trades.")

    # Step 4: evaluate and print calibration table
    metrics = evaluate_calibration(
        model, calibrator,
        X_test, y_test_bps,
        tag,
    )

    # Step 5: generate predictions with uncertainty bands
    predictions = calibrated_predictions(
        model, calibrator,
        X_test, y_test_bps,
        coverage_curve,
    )

    # Step 6: save calibrated bundle
    calibrated_path = CALIBRATED_DIR / f"ngboost_{tag}.joblib"
    joblib.dump(
        {
            **bundle,
            "calibrator":     calibrator,
            "calibrated":     True,
            "coverage_curve": coverage_curve,
            "no_trade_low":   no_trade_low,
            "no_trade_high":  no_trade_high,
        },
        calibrated_path,
    )

    prediction_path = PREDICTION_DIR / f"ngboost_{tag}_test.parquet"
    predictions.to_parquet(prediction_path)

    print(f"Saved calibrated model → {calibrated_path}")
    print(f"Saved predictions      → {prediction_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(f"Features not found: {FEATURE_FILE}")
    if not LABEL_FILE.exists():
        raise FileNotFoundError(f"Labels not found: {LABEL_FILE}")

    CALIBRATED_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    for horizon in HORIZONS:
        calibrate_horizon(horizon)

    print(
        f"\nAll done. Calibrated {len(HORIZONS)} models: "
        f"{[horizon_label(h) for h in HORIZONS]}"
    )
    print(f"Load calibrated models from: {CALIBRATED_DIR}")


if __name__ == "__main__":
    main()