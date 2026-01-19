from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import matplotlib.pyplot as plt


def plot_price_with_flashcrashes(
    timestamps: np.ndarray,
    close: np.ndarray,
    events: list[dict],
    out_path: Path,
    title: str,
    *,
    split_idxs: Optional[Iterable[int]] = None,
    split_labels: Optional[Iterable[str]] = None,
    anomaly_idxs: Optional[np.ndarray] = None,
    reference_low_idxs: Optional[np.ndarray] = None,
) -> None:
    """Plot the price series with detected flashcrash lows.

    Parameters
    ----------
    timestamps, close:
        Full series.
    events:
        Flashcrash events; each must contain a 'low_idx'.
    split_idxs:
        Optional indices (into timestamps) where vertical split lines are drawn.
    split_labels:
        Optional labels for those split lines.
    anomaly_idxs:
        Optional pointwise anomaly indices to visualize *before* rule filtering.
        This helps show differences between models.
    reference_low_idxs:
        Optional indices used as a visual reference overlay (light 'X' marks).
        In this project, you should pass the rule-based flashcrash lows here so
        other methods can show which reference events were missed (X without red dot).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)

    x = timestamps.astype("datetime64[ns]")
    y = close.astype(float)

    plt.figure(figsize=(14, 5))
    plt.plot(x, y)

    # Optional anomaly cloud (faint) for context
    if anomaly_idxs is not None and len(anomaly_idxs) > 0:
        anomaly_idxs = np.asarray(anomaly_idxs, dtype=int)
        anomaly_idxs = anomaly_idxs[(anomaly_idxs >= 0) & (anomaly_idxs < len(x))]
        if len(anomaly_idxs) > 0:
            plt.scatter(x[anomaly_idxs], y[anomaly_idxs], s=6, alpha=0.25, zorder=3)

    # Reference overlay: light X at rule-based lows (or other reference)
    if reference_low_idxs is not None and len(reference_low_idxs) > 0:
        ref = np.asarray(reference_low_idxs, dtype=int)
        ref = ref[(ref >= 0) & (ref < len(x))]
        if len(ref) > 0:
            plt.scatter(
                x[ref],
                y[ref],
                marker="x",
                s=70,
                linewidths=1.6,
                alpha=0.55,
                color="0.65",
                zorder=6,
            )

    # Method detections: red dots (as before)
    if events:
        low_idxs = np.array([e["low_idx"] for e in events], dtype=int)
        low_idxs = low_idxs[(low_idxs >= 0) & (low_idxs < len(x))]
        if len(low_idxs) > 0:
            plt.scatter(x[low_idxs], y[low_idxs], color="red", s=25, zorder=7)

    # Train/Test split markers
    if split_idxs is not None:
        split_idxs = list(split_idxs)
        labels = list(split_labels) if split_labels is not None else [None] * len(split_idxs)
        for idx, lab in zip(split_idxs, labels):
            if idx is None:
                continue
            idx = int(idx)
            if 0 <= idx < len(x):
                plt.axvline(x[idx], linestyle=":", linewidth=1, alpha=0.8, label=lab)
        if any(labels):
            plt.legend(loc="upper right")

    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Close")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
