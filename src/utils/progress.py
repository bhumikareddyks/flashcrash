from __future__ import annotations

from tqdm import tqdm


def make_pbar(total: int, desc: str) -> tqdm:
    """A minimal progress bar that shows only stage + percent."""
    total = int(max(1, total))
    return tqdm(
        total=total,
        desc=desc,
        bar_format="{desc}: {percentage:3.0f}%",
        dynamic_ncols=True,
        leave=True,
    )
