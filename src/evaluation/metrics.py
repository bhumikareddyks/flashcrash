from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from sklearn.metrics import roc_auc_score

@dataclass
class EvalParams:
    match_tolerance_bars: int

def match_events(true_lows: np.ndarray, pred_lows: np.ndarray, tol: int) -> tuple[int, int, int]:
    true_lows = np.sort(true_lows.astype(int))
    pred_lows = np.sort(pred_lows.astype(int))
    used_true = np.zeros(len(true_lows), dtype=bool)
    tp = 0
    for p in pred_lows:
        if len(true_lows) == 0:
            continue
        diffs = np.abs(true_lows - p)
        candidates = np.where((diffs <= tol) & (~used_true))[0]
        if candidates.size == 0:
            continue
        j = candidates[np.argmin(diffs[candidates])]
        used_true[j] = True
        tp += 1
    fp = len(pred_lows) - tp
    fn = len(true_lows) - tp
    return tp, fp, fn

def event_level_scores(true_events: list[dict], pred_events: list[dict], params: EvalParams) -> dict:
    true_lows = np.array([e["low_idx"] for e in true_events], dtype=int)
    pred_lows = np.array([e["low_idx"] for e in pred_events], dtype=int)
    tp, fp, fn = match_events(true_lows, pred_lows, params.match_tolerance_bars)
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "precision": float(precision), "recall": float(recall), "f1": float(f1)}

def pointwise_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    s = scores.astype(float)
    s = (s - s.min()) / (s.max() - s.min() + 1e-12)
    return float(roc_auc_score(y_true, s))
