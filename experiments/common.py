"""Helpers shared by the experiment scripts.

Run every script from the project root, e.g. ``python experiments/01_feature_ablation.py``.
Models are trained with ``tennis_predictor.model.fit``, exactly like ``--train``.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score

from tennis_predictor import feature_cache

EPS = 1e-6                       # probabilities are clipped to [EPS, 1 - EPS] before taking logs
PRICE_EPS = 1e-4                 # wider clip for market prices, which can sit at exactly 0 or 1
RNG = np.random.default_rng(42)  # one seeded generator for every bootstrap


def load_feature_matrix() -> pd.DataFrame:
    """The cached feature matrix with an added ``year`` column (oldest first)."""
    conn = feature_cache.connect()
    features = feature_cache.load_features(conn)
    conn.close()
    features["year"] = features["match_date"].dt.year
    return features


def scores(y: np.ndarray, p: np.ndarray, eps: float = EPS) -> dict[str, float]:
    """Log loss, Brier score, accuracy and AUC of probabilities ``p`` for outcomes ``y``."""
    p = np.clip(p, eps, 1 - eps)
    return {"n": len(y), "log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p),
            "accuracy": accuracy_score(y, p >= 0.5),
            "auc": roc_auc_score(y, p) if len(set(y)) == 2 else np.nan}


def row_log_loss(y: np.ndarray, p: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Log loss of each prediction separately (for paired comparisons)."""
    p = np.clip(p, eps, 1 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def logit(p: np.ndarray, eps: float = EPS) -> np.ndarray:
    """log(p / (1 - p)), with p clipped away from 0 and 1."""
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def bootstrap_ci(values: np.ndarray, n_resamples: int = 4000) -> tuple[float, float]:
    """95% bootstrap confidence interval for the mean of ``values``."""
    values = np.asarray(values)
    means = values[RNG.integers(0, len(values), size=(n_resamples, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_sum_ci(values: np.ndarray, n_resamples: int = 2000) -> tuple[float, float]:
    """95% bootstrap confidence interval for the sum of ``values`` (e.g. total P&L over markets)."""
    values = np.asarray(values)
    if len(values) == 0:
        return 0.0, 0.0
    sums = RNG.choice(values, size=(n_resamples, len(values))).sum(axis=1)
    return float(np.percentile(sums, 2.5)), float(np.percentile(sums, 97.5))
