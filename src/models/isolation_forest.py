from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sklearn.ensemble import IsolationForest
import joblib

@dataclass
class IsoForestArtifacts:
    model_path: Path

def train_isolation_forest(
    X_train: np.ndarray,
    model_dir: Path,
    n_estimators: int,
    max_samples: int,
    contamination: float,
    random_state: int,
) -> IsoForestArtifacts:
    model_dir.mkdir(parents=True, exist_ok=True)
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train)
    model_path = model_dir / "isoforest.joblib"
    joblib.dump(model, model_path)
    return IsoForestArtifacts(model_path=model_path)

def score_isolation_forest(model_path: Path, X: np.ndarray) -> np.ndarray:
    model: IsolationForest = joblib.load(model_path)
    return (-model.score_samples(X)).astype(np.float32)
