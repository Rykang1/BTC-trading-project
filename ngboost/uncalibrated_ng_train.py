"""Train probabilistic NGBoost models for BTC log returns across multiple horizons."""

from pathlib import Path
from multiprocessing import Pool, cpu_count

import joblib
import numpy as np
import pandas as pd
from ngboost import NGBRegressor
from ngboost.distns import Laplace
from ngboost.scores import LogScore
from scipy.stats import norm, laplace
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor

FEATURE_FILE   = Path("data/features/btc_1m_features.parquet")
LABEL_FILE     = Path("data/labels/btc_1m_labels.parquet")
MODEL_DIR      = Path("ng_boost/models/uncalibrated_ngboost")
PREDICTION_DIR = Path("data/big_ngboost_uncalibrated")

HORIZONS            = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 60]
TARGET_SCALE        = 10_000.0
TRAIN_FRACTION      = 0.70
VALIDATION_FRACTION = 0.15
RANDOM_SEED         = 42


# ── Data ──────────────────────────────────────────────────────────────────────

def load_aligned_data(target: str) -> tuple[pd.DataFrame, pd.Series]:
    features = pd.read_parquet(FEATURE_FILE)
    labels   = pd.read_parquet(LABEL_FILE)

    if target not in labels.columns:
        raise ValueError(
            f"Missing '{target}' in {LABEL_FILE}. "
            f"Available: {labels.columns.tolist()}"
        )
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

    if train_end <= horizon_minutes:
        raise ValueError("Not enough rows for the requested purged split")

    return (
        X.iloc[:train_end - horizon_minutes],
        y.iloc[:train_end - horizon_minutes],
        X.iloc[train_end:val_end - horizon_minutes],
        y.iloc[train_end:val_end - horizon_minutes],
        X.iloc[val_end:],
        y.iloc[val_end:],
    )


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model() -> NGBRegressor:
    base_learner = DecisionTreeRegressor(
        max_depth=5,          # was 3
        min_samples_leaf=10,  # was 30
        random_state=RANDOM_SEED,
    )
    return NGBRegressor(
        Dist=Laplace,         # was Normal — better for fat-tailed returns
        Score=LogScore,
        Base=base_learner,
        natural_gradient=True,
        n_estimators=3_000,   # was 2_000
        learning_rate=0.005,  # was 0.01 — slower, more thorough
        minibatch_frac=0.5,
        col_sample=0.8,
        random_state=RANDOM_SEED,
        verbose=True,
        verbose_eval=100,
    )


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_distribution(
    model: NGBRegressor,
    X_test: pd.DataFrame,
    y_test_bps: np.ndarray,
) -> tuple[dict, pd.DataFrame]:
    distribution = model.pred_dist(X_test)
    mean_bps     = distribution.params["loc"]
    std_bps      = distribution.params["scale"]

    metrics = {
        "negative_log_likelihood": float(-np.mean(distribution.logpdf(y_test_bps))),
        "mae_bps":  float(mean_absolute_error(y_test_bps, mean_bps)),
        "rmse_bps": float(root_mean_squared_error(y_test_bps, mean_bps)),
    }

    for level in (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
        tail  = (1.0 - level) / 2.0
        lower = laplace.ppf(tail,       loc=mean_bps, scale=std_bps)
        upper = laplace.ppf(1.0 - tail, loc=mean_bps, scale=std_bps)
        metrics[f"coverage_{int(level * 100)}"] = float(
            np.mean((y_test_bps >= lower) & (y_test_bps <= upper))
        )

    predictions = pd.DataFrame(
        {
            "actual_log_return":         y_test_bps / TARGET_SCALE,
            "predicted_mean_log_return": mean_bps   / TARGET_SCALE,
            "predicted_std_log_return":  std_bps    / TARGET_SCALE,
        },
        index=X_test.index,
    )
    return metrics, predictions


# ── Training ──────────────────────────────────────────────────────────────────

def horizon_label(n: int) -> str:
    return "1h" if n == 60 else f"{n}m"


def train_horizon(horizon: int) -> None:
    tag    = horizon_label(horizon)
    target = f"future_log_return_{tag}"

    print(f"\n{'=' * 60}")
    print(f"Training horizon: {tag}  (target: {target})")
    print(f"{'=' * 60}")

    X, y = load_aligned_data(target)
    X_train, y_train, X_val, y_val, X_test, y_test = \
        chronological_purged_split(X, y, horizon)

    y_train_bps = y_train.to_numpy() * TARGET_SCALE
    y_val_bps   = y_val.to_numpy()   * TARGET_SCALE
    y_test_bps  = y_test.to_numpy()  * TARGET_SCALE

    print(f"Rows  →  train: {len(X_train):,}  val: {len(X_val):,}  test: {len(X_test):,}")

    model = build_model()
    model.fit(
        X_train, y_train_bps,
        X_val=X_val, Y_val=y_val_bps,
        early_stopping_rounds=200,
    )

    metrics, predictions = evaluate_distribution(model, X_test, y_test_bps)

    print(f"\n{tag} test metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.6f}")

    model_path = MODEL_DIR / f"ngboost_{tag}.joblib"
    joblib.dump(
        {
            "model":           model,
            "feature_columns": X.columns.tolist(),
            "target":          target,
            "target_scale":    TARGET_SCALE,
            "horizon_minutes": horizon,
            "horizon_label":   tag,
        },
        model_path,
    )

    prediction_path = PREDICTION_DIR / f"ngboost_{tag}_test.parquet"
    predictions.to_parquet(prediction_path)

    print(f"Saved model       → {model_path}")
    print(f"Saved predictions → {prediction_path}")



def main() -> None:
    if not FEATURE_FILE.exists():
        raise FileNotFoundError(f"Features not found: {FEATURE_FILE}")
    if not LABEL_FILE.exists():
        raise FileNotFoundError(f"Labels not found: {LABEL_FILE}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    # Use at most 6 cores — NGBoost itself uses 1 core per model,
    # so running 6 in parallel on a typical 8-core Mac is safe
    n_workers = min(6, cpu_count() - 2, len(HORIZONS))
    print(f"Training {len(HORIZONS)} models across {n_workers} parallel workers...")

    with Pool(processes=n_workers) as pool:
        pool.map(train_horizon, HORIZONS)

    print(f"\nAll done. Trained {len(HORIZONS)} models: {[horizon_label(h) for h in HORIZONS]}")


if __name__ == "__main__":
    main()

