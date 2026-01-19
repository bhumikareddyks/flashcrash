from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

from ..utils.logging import get_logger

logger = get_logger(__name__)

@dataclass
class FeatureBundle:
    timestamps: np.ndarray
    close: np.ndarray
    X: np.ndarray
    feature_names: list[str]
    scaler_path: Path

def _safe_log_return(close: pd.Series, clip: float) -> pd.Series:
    lr = np.log(close).diff()
    if clip is not None and clip > 0:
        lr = lr.clip(-clip, clip)
    return lr

def build_features(
    csv_path: Path,
    out_dir: Path,
    rolling_windows: list[int],
    train_ratio: float,
    clip_returns: float,
) -> FeatureBundle:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True)

    close = df["close"].astype(float)
    vol = df["volume"].astype(float).replace(0.0, np.nan)

    feats: dict[str, pd.Series] = {}
    feats["log_ret"] = _safe_log_return(close, clip_returns).fillna(0.0)
    feats["abs_log_ret"] = feats["log_ret"].abs()
    feats["hl_spread"] = ((df["high"].astype(float) - df["low"].astype(float)) / close).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    feats["oc_spread"] = ((df["close"].astype(float) - df["open"].astype(float)) / df["open"].astype(float)).replace([np.inf, -np.inf], 0.0).fillna(0.0)
    feats["log_vol"] = np.log1p(vol).fillna(0.0)
    feats["log_trades"] = np.log1p(df["num_trades"].astype(float)).fillna(0.0)
    feats["taker_ratio"] = (df["taker_buy_base"].astype(float) / (df["volume"].astype(float).replace(0.0, np.nan))).fillna(0.0)

    for w in rolling_windows:
        feats[f"rv_{w}"] = feats["log_ret"].rolling(w).std().fillna(0.0)
        feats[f"rvol_{w}"] = feats["log_vol"].rolling(w).mean().fillna(0.0)

    feature_names = list(feats.keys())
    X = np.column_stack([feats[k].to_numpy(dtype=np.float32) for k in feature_names]).astype(np.float32)
    timestamps = df.index.to_numpy(dtype="datetime64[ns]")
    close_np = close.to_numpy(dtype=np.float32)

    n = len(df)
    n_train = max(int(n * train_ratio), 1)
    scaler = StandardScaler()
    scaler.fit(X[:n_train])
    Xs = scaler.transform(X).astype(np.float32)

    scaler_path = out_dir / "scaler.joblib"
    joblib.dump(scaler, scaler_path)

    np.save(out_dir / "timestamps.npy", timestamps)
    np.save(out_dir / "close.npy", close_np)
    np.save(out_dir / "X.npy", Xs)
    (out_dir / "feature_names.json").write_text(json.dumps(feature_names, indent=2), encoding="utf-8")

    logger.info(f"Saved features to {out_dir} (n={n}, d={Xs.shape[1]})")
    return FeatureBundle(timestamps=timestamps, close=close_np, X=Xs, feature_names=feature_names, scaler_path=scaler_path)
