from __future__ import annotations
import numpy as np

def threshold_from_train(scores_train: np.ndarray, quantile: float) -> float:
    return float(np.quantile(scores_train, quantile))

def anomalies_from_threshold(scores: np.ndarray, thr: float) -> np.ndarray:
    return (scores >= thr).astype(np.int8)


def percentiles_from_train(scores: np.ndarray, scores_train: np.ndarray) -> np.ndarray:
    """Convert raw anomaly scores to empirical percentiles using the train split.

    Percentile for a score s is: P(train_score <= s). Returns values in [0, 1].

    Notes:
      - Uses a fast ECDF via sorting + searchsorted.
      - Ties map to the right (i.e., inclusive) by using side='right'.
    """
    train = np.asarray(scores_train, dtype=float)
    train = train[np.isfinite(train)]
    if train.size == 0:
        return np.full_like(scores, fill_value=np.nan, dtype=np.float32)
    train_sorted = np.sort(train)
    s = np.asarray(scores, dtype=float)
    ranks = np.searchsorted(train_sorted, s, side="right")
    pct = ranks / float(train_sorted.size)
    return pct.astype(np.float32)
