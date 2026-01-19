from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_dir: Path
    raw_dir: Path
    processed_dir: Path
    features_dir: Path
    results_dir: Path
    models_dir: Path

def make_paths(root: Path, out_dir: str, results_dir: str) -> ProjectPaths:
    data_dir = root / out_dir
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    features_dir = data_dir / "features"
    results_dir_p = root / results_dir
    models_dir = root / "models"
    for p in [data_dir, raw_dir, processed_dir, features_dir, results_dir_p, models_dir]:
        p.mkdir(parents=True, exist_ok=True)
    return ProjectPaths(
        root=root,
        data_dir=data_dir,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        features_dir=features_dir,
        results_dir=results_dir_p,
        models_dir=models_dir,
    )
