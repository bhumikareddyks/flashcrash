from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from torch.utils.data import Dataset

@dataclass
class RandomWindowDataset(Dataset):
    """Samples random contiguous windows from a multivariate time series.

    If `valid_starts` is provided, windows are sampled ONLY from those start indices.
    This is useful for robust training when the series contains injected/anomalous segments.
    """
    X: np.ndarray
    window: int
    n_samples: int
    seed: int = 42
    valid_starts: np.ndarray | None = None  # 1D array of allowed start indices

    def __post_init__(self):
        self.N = int(self.X.shape[0])
        self.rng = np.random.default_rng(self.seed)
        if self.N <= self.window:
            raise ValueError(f"Series too short (N={self.N}) for window={self.window}")

        max_start = self.N - self.window
        if self.valid_starts is None:
            self.valid_starts = np.arange(0, max_start + 1, dtype=np.int64)
        else:
            vs = np.asarray(self.valid_starts, dtype=np.int64)
            vs = vs[(vs >= 0) & (vs <= max_start)]
            if len(vs) == 0:
                raise ValueError("valid_starts is empty after filtering; cannot sample windows.")
            self.valid_starts = vs

    def __len__(self) -> int:
        return int(self.n_samples)

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = int(self.rng.choice(self.valid_starts))
        x = self.X[start : start + self.window]
        return torch.from_numpy(x)
