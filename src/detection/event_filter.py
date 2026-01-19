from __future__ import annotations

from typing import Any, Optional
import numpy as np

def annotate_events_with_severity(
    events: list[dict],
    timestamps: Optional[np.ndarray],
    scores: np.ndarray,
    score_percentiles: np.ndarray,
    model_name: str,
    clip_start_idx: Optional[int] = None,
    clip_end_idx: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Annotate flashcrash events with model severity inside the event window.

    Severity is computed within [start_idx, end_idx] (inclusive), optionally clipped.

    Adds:
      - model
      - model_max_score
      - model_max_score_percentile   (ECDF percentile from train split)
      - model_max_score_idx
      - model_max_score_time (if timestamps is provided)
    """
    scores = np.asarray(scores, dtype=float)
    pct = np.asarray(score_percentiles, dtype=float)
    out: list[dict[str, Any]] = []
    N = len(scores)
    for e in events:
        s = int(e["start_idx"])
        t = int(e["end_idx"])
        s0 = max(0, s)
        t0 = min(N - 1, t)
        if clip_start_idx is not None:
            s0 = max(s0, int(clip_start_idx))
        if clip_end_idx is not None:
            t0 = min(t0, int(clip_end_idx))
        if t0 < s0:
            # No overlap with the clipped window; mark as missing severity
            ee = dict(e)
            ee.update(
                {
                    "model": model_name,
                    "model_max_score": float("nan"),
                    "model_max_score_percentile": float("nan"),
                    "model_max_score_idx": int(e.get("low_idx", s)),
                }
            )
            if timestamps is not None:
                try:
                    ee["model_max_score_time"] = str(timestamps[int(ee["model_max_score_idx"])])
                except Exception:
                    pass
            out.append(ee)
            continue

        seg = scores[s0 : t0 + 1]
        seg_pct = pct[s0 : t0 + 1]
        argmax = int(np.nanargmax(seg)) if np.isfinite(seg).any() else 0
        max_idx = s0 + argmax
        ee = dict(e)
        ee.update(
            {
                "model": model_name,
                "model_max_score": float(np.nanmax(seg)),
                "model_max_score_percentile": float(np.nanmax(seg_pct)),
                "model_max_score_idx": int(max_idx),
            }
        )
        if timestamps is not None:
            try:
                ee["model_max_score_time"] = str(timestamps[max_idx])
            except Exception:
                pass
        out.append(ee)
    return out

def filter_events_by_min_percentile(
    scored_events: list[dict[str, Any]],
    min_percentile: float,
) -> list[dict[str, Any]]:
    """Keep only events whose model_max_score_percentile >= min_percentile."""
    out = []
    for e in scored_events:
        p = e.get("model_max_score_percentile", float("nan"))
        try:
            if float(p) >= float(min_percentile):
                out.append(e)
        except Exception:
            continue
    return out
