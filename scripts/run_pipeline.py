"""
End-to-end flash-crash detection pipeline (per configured resampling frequency).

Pipeline (per frequency):
1) Download/ensure 1s Binance data → resample to target frequencies.
2) Build/load cached engineered features.
3) Split into Train / (optional Val) / Test by index.
4) Build rule-based flashcrash reference (pseudo-ground-truth).
5) Train + tune:
   - Isolation Forest (point scores → threshold → candidates → flashcrash rules)
   - Transformer AutoEncoder (recon (+ discrepancy) → threshold → candidates → rules)
6) Save: events, scores, tuning tables, metrics JSON, plots, summary CSVs.

Note: “metrics” measure agreement with the rule-based reference, not real market labels.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.config import load_config
from src.utils.paths import make_paths
from src.utils.logging import get_logger
from src.utils.progress import make_pbar

from src.data.preprocess import build_from_binance_1s_then_resample
from src.features.build_features import build_features

from src.models.isolation_forest import train_isolation_forest, score_isolation_forest, IsoForestArtifacts
from src.models.train_transformer_ae import train_transformer_ae, TransformerArtifacts
from src.models.score_transformer_ae import score_transformer_ae

from src.scoring.thresholds import threshold_from_train, percentiles_from_train
from src.detection.flashcrash_rules import (
    FlashCrashParams,
    find_flashcrashes_rule_based,
    events_to_label_series,
    candidates_to_pred_events,
)
from src.detection.event_filter import annotate_events_with_severity
from src.evaluation.metrics import EvalParams, event_level_scores, pointwise_roc_auc
from src.visualization.plots import plot_price_with_flashcrashes

logger = get_logger("pipeline")


# =============================================================================
# Naming helpers (nice filenames / plot titles)
# =============================================================================
def _freq_label(freq: str) -> str:
    return {"10s": "10seconds", "30s": "30seconds", "1min": "1min"}.get(freq, freq)


def _model_label(model: str) -> str:
    return {
        "rule_based": "rule method",
        "isoforest": "i forest",
        "transformer_ae": "transformer auto encoder",
    }.get(model, model)


def _named_plot_filename(freq: str, model: str) -> str:
    return f"flash crash {_model_label(model)} - {_freq_label(freq)}.png"


def _alias_plot_into_gallery(results_dir: Path, freq: str, model: str, plot_path: Path) -> None:
    """Copy per-model plot into results/plots with both legacy + friendly names."""
    try:
        gallery = results_dir / "plots"
        gallery.mkdir(parents=True, exist_ok=True)

        # legacy name (backward compat)
        (gallery / f"{freq}_{model}_flashcrashes.png").write_bytes(plot_path.read_bytes())

        # friendly name (next to original)
        named = plot_path.parent / _named_plot_filename(freq, model)
        if named != plot_path:
            named.write_bytes(plot_path.read_bytes())

        # friendly name (in shared gallery)
        (gallery / _named_plot_filename(freq, model)).write_bytes(plot_path.read_bytes())
    except Exception as e:
        logger.warning(f"Plot gallery copy failed for {freq}/{model}: {e}")


# =============================================================================
# Small parsing / filtering utilities
# =============================================================================
def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d")


def _filter_events_by_idx_range(events: list[dict], start_low_idx: int, end_low_idx: int) -> list[dict]:
    """Keep events whose trough index (low_idx) falls in [start, end)."""
    out: list[dict] = []
    for e in events:
        li = int(e.get("low_idx", -1))
        if start_low_idx <= li < end_low_idx:
            out.append(e)
    return out


def _span_days(ts: np.ndarray, start_idx: int, end_idx: int) -> float:
    """Approx segment length in days (used for false-alarms/day)."""
    if end_idx <= start_idx + 1:
        return 0.0
    t0 = ts[int(start_idx)].astype("datetime64[ns]")
    t1 = ts[int(end_idx - 1)].astype("datetime64[ns]")
    dt = (t1 - t0) / np.timedelta64(1, "D")
    return float(max(dt, 1e-9))


# =============================================================================
# Core pipeline per frequency
# =============================================================================
def run_for_frequency(cfg: dict, paths, freq: str) -> dict:
    """
    Run end-to-end detection for one resampled frequency.
    Saves artifacts under:
      results/<freq>/<model>/
      models/<freq>/<model>/
      features/<freq>/
    """
    # -------------------------------------------------------------------------
    # Preprocessing input (already resampled to <freq>)
    # -------------------------------------------------------------------------
    processed_csv = paths.processed_dir / f"{freq}.csv"
    if not processed_csv.exists():
        raise FileNotFoundError(f"Missing processed CSV for {freq}: {processed_csv}")

    # -------------------------------------------------------------------------
    # Feature engineering (cached)
    # -------------------------------------------------------------------------
    feat_dir = paths.features_dir / freq
    req = ["timestamps.npy", "close.npy", "X.npy", "feature_names.json", "scaler.joblib"]
    feat_overwrite = bool(cfg.get("features", {}).get("overwrite", False))

    if (not feat_overwrite) and feat_dir.exists() and all((feat_dir / r).exists() for r in req):
        logger.info(f"[{freq}] Loading cached features.")
        ts = np.load(feat_dir / "timestamps.npy")
        close = np.load(feat_dir / "close.npy").astype(np.float32)
        X = np.load(feat_dir / "X.npy").astype(np.float32)
    else:
        fb = build_features(
            csv_path=processed_csv,
            out_dir=feat_dir,
            rolling_windows=cfg["features"]["rolling_windows"],
            train_ratio=cfg["split"]["train_ratio"],
            clip_returns=cfg["features"]["clip_returns"],
        )
        ts, close, X = fb.timestamps, fb.close, fb.X

    # -------------------------------------------------------------------------
    # Train / Val / Test split (index-based)
    # -------------------------------------------------------------------------
    N = int(len(ts))
    train_ratio = float(cfg["split"].get("train_ratio", 0.6))
    val_ratio = float(cfg["split"].get("val_ratio", 0.0))

    n_train = int(N * train_ratio)
    n_val = int(N * val_ratio)
    n_trainval = int(min(N, n_train + n_val))

    if n_train < 10:
        raise ValueError(f"Train split too small (n_train={n_train}).")
    if n_trainval >= N:
        raise ValueError(f"Train+val covers entire series (n_train={n_train}, n_val={n_val}, N={N}).")

    X_train = X[:n_train]

    # -------------------------------------------------------------------------
    # Shared params + tuning grids
    # -------------------------------------------------------------------------
    fc_params = FlashCrashParams(**cfg["flashcrash_rules"])
    ev_params = EvalParams(**cfg["evaluation"])

    q_grid = list(cfg.get("tuning", {}).get("threshold_quantiles", [])) or [
        float(cfg.get("scoring", {}).get("threshold_quantile", 0.99))
    ]
    q_grid = [float(q) for q in q_grid]

    isf_cont_grid = list(cfg.get("tuning", {}).get("isoforest_contaminations", [])) or [
        float(cfg.get("isolation_forest", {}).get("contamination", 0.01))
    ]
    isf_cont_grid = [float(c) for c in isf_cont_grid]

    tae_w_grid = list(cfg.get("tuning", {}).get("transformer_discrepancy_weights", [])) or [
        float(cfg.get("transformer_ae", {}).get("score_discrepancy_weight", 0.0))
    ]
    tae_w_grid = [float(w) for w in tae_w_grid]

    show_anomaly_points = bool(cfg.get("outputs", {}).get("plot_show_anomaly_points", False))

    # -------------------------------------------------------------------------
    # RULE-BASED REFERENCE (pseudo-ground-truth)
    # -------------------------------------------------------------------------
    logger.info(f"[{freq}] Rule-based reference")
    pbar_rb = make_pbar(total=1, desc=f"{freq} - Rule-based")

    baseline_events = find_flashcrashes_rule_based(ts, close, fc_params)
    baseline_low_idxs = (
        np.array([e["low_idx"] for e in baseline_events], dtype=int)
        if baseline_events
        else np.array([], dtype=int)
    )

    baseline_events_val = _filter_events_by_idx_range(baseline_events, n_train, n_trainval)
    baseline_events_test = _filter_events_by_idx_range(baseline_events, n_trainval, N)

    y_true = events_to_label_series(N, baseline_events)
    y_true_val = y_true[n_train:n_trainval]
    y_true_test = y_true[n_trainval:]

    base_dir = paths.results_dir / freq / "rule_based"
    base_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(baseline_events).to_csv(base_dir / "flashcrashes.csv", index=False)

    plot_price_with_flashcrashes(
        ts,
        close,
        baseline_events,
        base_dir / "flashcrashes.png",
        f"{freq} - Rule-based reference (lows)",
        split_idxs=[n_trainval],
        split_labels=["Train/Val | Test"],
        reference_low_idxs=baseline_low_idxs,
    )
    _alias_plot_into_gallery(paths.results_dir, freq, "rule_based", base_dir / "flashcrashes.png")

    pbar_rb.update(1)
    pbar_rb.close()

    summary: dict = {
        "frequency": freq,
        "n_points": int(N),
        "n_train": int(n_train),
        "n_val": int(n_trainval - n_train),
        "n_test": int(N - n_trainval),
        "n_baseline_flashcrashes_full": int(len(baseline_events)),
        "n_baseline_flashcrashes_val": int(len(baseline_events_val)),
        "n_baseline_flashcrashes_test": int(len(baseline_events_test)),
    }

    # -------------------------------------------------------------------------
    # ISOLATION FOREST (train → score → threshold → candidates → rules → events)
    # -------------------------------------------------------------------------
    logger.info(f"[{freq}] Isolation Forest")
    pbar_isf = make_pbar(total=1, desc=f"{freq} - Isolation Forest")

    isf_dir = paths.models_dir / freq / "isoforest"
    isf_dir.mkdir(parents=True, exist_ok=True)

    tuning_rows: list[dict] = []
    best = None
    best_art: IsoForestArtifacts | None = None
    best_scores = None
    best_thr = None
    best_q = None
    best_cont = None
    days_val = _span_days(ts, n_train, n_trainval)

    base_isf_cfg = dict(cfg["isolation_forest"])
    base_isf_cfg.pop("overwrite_model", None)

    for cont in isf_cont_grid:
        tmp_dir = isf_dir / f"tune_cont_{cont:.5f}"
        art = train_isolation_forest(
            X_train=X_train,
            model_dir=tmp_dir,
            contamination=float(cont),
            **{k: v for k, v in base_isf_cfg.items() if k != "contamination"},
        )

        scores = score_isolation_forest(art.model_path, X)

        for q in q_grid:
            thr = threshold_from_train(scores[:n_train], float(q))
            cand = np.where(scores >= thr)[0]
            pred = candidates_to_pred_events(ts, close, cand, fc_params)

            pred_val = _filter_events_by_idx_range(pred, n_train, n_trainval)
            m_val = event_level_scores(baseline_events_val, pred_val, ev_params)

            fa_per_day = float(m_val.get("fp", 0)) / days_val if days_val > 0 else float("nan")

            row = {
                "contamination": float(cont),
                "threshold_quantile": float(q),
                "pointwise_threshold": float(thr),
                "val_precision": float(m_val["precision"]),
                "val_recall": float(m_val["recall"]),
                "val_f1": float(m_val["f1"]),
                "val_tp": int(m_val["tp"]),
                "val_fp": int(m_val["fp"]),
                "val_fn": int(m_val["fn"]),
                "false_alarms_per_day_val": fa_per_day,
                "n_pred_flashcrashes_val": int(len(pred_val)),
                "n_true_flashcrashes_val": int(len(baseline_events_val)),
            }
            tuning_rows.append(row)

            # pick: max F1, then recall, then fewer false alarms/day
            key = (row["val_f1"], row["val_recall"], -row["false_alarms_per_day_val"])
            if best is None or key > best:
                best = key
                best_art = art
                best_scores = scores
                best_thr = float(thr)
                best_q = float(q)
                best_cont = float(cont)

    if best_art is None or best_scores is None:
        raise RuntimeError("IsoForest tuning failed.")

    best_model_path = isf_dir / "isoforest_best.joblib"
    best_model_path.write_bytes(best_art.model_path.read_bytes())
    isf_art = IsoForestArtifacts(model_path=best_model_path)

    isf_scores = best_scores
    isf_point_thr = float(best_thr)
    thr_q = float(best_q)
    isf_cont = float(best_cont)

    (paths.results_dir / freq / "isoforest").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tuning_rows).to_csv(paths.results_dir / freq / "isoforest" / "tuning_val.csv", index=False)

    isf_pct = percentiles_from_train(isf_scores, isf_scores[:n_train])
    isf_candidate_idxs = np.where(isf_scores >= isf_point_thr)[0]

    isf_pred_events = candidates_to_pred_events(ts, close, isf_candidate_idxs, fc_params)
    isf_pred_events_val = _filter_events_by_idx_range(isf_pred_events, n_train, n_trainval)
    isf_pred_events_test = _filter_events_by_idx_range(isf_pred_events, n_trainval, N)

    isf_pred_scored = annotate_events_with_severity(isf_pred_events, ts, isf_scores, isf_pct, model_name="isoforest")
    isf_pred_scored_val = annotate_events_with_severity(
        isf_pred_events_val, ts, isf_scores, isf_pct, model_name="isoforest", clip_start_idx=n_train
    )
    isf_pred_scored_test = annotate_events_with_severity(
        isf_pred_events_test, ts, isf_scores, isf_pct, model_name="isoforest", clip_start_idx=n_trainval
    )

    out_dir = paths.results_dir / freq / "isoforest"
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {
            "timestamp": ts.astype("datetime64[ns]"),
            "score": isf_scores.astype(np.float32),
            "score_percentile": isf_pct.astype(np.float32),
            "pointwise_anomaly": (isf_scores >= isf_point_thr).astype(np.int8),
        }
    ).to_csv(out_dir / "scores.csv", index=False)
    pd.DataFrame(isf_pred_scored).to_csv(out_dir / "flashcrashes.csv", index=False)

    plot_price_with_flashcrashes(
        ts,
        close,
        isf_pred_events,
        out_dir / "flashcrashes.png",
        f"{freq} - IsolationForest (q={thr_q:.3f}, cont={isf_cont:.4f})",
        split_idxs=[n_trainval],
        split_labels=["Train/Val | Test"],
        anomaly_idxs=isf_candidate_idxs if show_anomaly_points else None,
        reference_low_idxs=baseline_low_idxs,
    )
    _alias_plot_into_gallery(paths.results_dir, freq, "isoforest", out_dir / "flashcrashes.png")

    pbar_isf.update(1)
    pbar_isf.close()

    # evaluation (event-level + pointwise ROC-AUC) + save
    isf_metrics_full = event_level_scores(baseline_events, isf_pred_events, ev_params)
    isf_metrics_full["roc_auc"] = pointwise_roc_auc(y_true, isf_scores)
    isf_metrics_full["threshold_quantile"] = float(thr_q)
    isf_metrics_full["pointwise_threshold"] = float(isf_point_thr)
    isf_metrics_full["n_pred_flashcrashes_full"] = int(len(isf_pred_events))

    isf_metrics_val = event_level_scores(baseline_events_val, isf_pred_events_val, ev_params)
    isf_metrics_val["roc_auc"] = pointwise_roc_auc(y_true_val, isf_scores[n_train:n_trainval])
    isf_metrics_val["threshold_quantile"] = float(thr_q)
    isf_metrics_val["pointwise_threshold"] = float(isf_point_thr)
    isf_metrics_val["contamination"] = float(isf_cont)
    isf_metrics_val["n_pred_flashcrashes_val"] = int(len(isf_pred_events_val))

    isf_metrics_test = event_level_scores(baseline_events_test, isf_pred_events_test, ev_params)
    isf_metrics_test["roc_auc"] = pointwise_roc_auc(y_true_test, isf_scores[n_trainval:])
    isf_metrics_test["threshold_quantile"] = float(thr_q)
    isf_metrics_test["pointwise_threshold"] = float(isf_point_thr)
    isf_metrics_test["contamination"] = float(isf_cont)
    isf_metrics_test["n_pred_flashcrashes_test"] = int(len(isf_pred_events_test))

    days_test = _span_days(ts, n_trainval, N)
    isf_metrics_test["false_alarms_per_day_test"] = (
        float(isf_metrics_test.get("fp", 0)) / days_test if days_test > 0 else float("nan")
    )

    (out_dir / "metrics_full.json").write_text(json.dumps(isf_metrics_full, indent=2), encoding="utf-8")
    (out_dir / "metrics_val.json").write_text(json.dumps(isf_metrics_val, indent=2), encoding="utf-8")
    (out_dir / "metrics_test.json").write_text(json.dumps(isf_metrics_test, indent=2), encoding="utf-8")

    summary["isoforest_full"] = isf_metrics_full
    summary["isoforest_val"] = isf_metrics_val
    summary["isoforest_test"] = isf_metrics_test

    # -------------------------------------------------------------------------
    # TRANSFORMER AE (train → score components → tune w,q → candidates → rules)
    # -------------------------------------------------------------------------
    logger.info(f"[{freq}] Transformer AE")

    tae_dir = paths.models_dir / freq / "transformer_ae"
    tae_model_path = tae_dir / "transformer_ae.pt"
    tae_cfg_path = tae_dir / "transformer_ae_config.json"
    tae_overwrite = bool(cfg.get("transformer_ae", {}).get("overwrite_model", False))

    if (not tae_overwrite) and tae_model_path.exists() and tae_cfg_path.exists():
        logger.info(f"[{freq}] Reusing existing TransformerAE model.")
        tae_art = TransformerArtifacts(model_path=tae_model_path, config_path=tae_cfg_path)
    else:
        tae_cfg = dict(cfg["transformer_ae"])
        tae_cfg.pop("overwrite_model", None)
        tae_cfg.pop("score_log_every_batches", None)
        tae_art = train_transformer_ae(X_train=X_train, model_dir=tae_dir, **tae_cfg)

    tae_scores_raw, tae_recon, tae_disc = score_transformer_ae(
        model_path=tae_art.model_path,
        cfg_path=tae_art.config_path,
        X=X,
        window=int(cfg["transformer_ae"]["window"]),
        batch_size=int(cfg["transformer_ae"]["batch_size"]),
        device=str(cfg["transformer_ae"].get("device", "auto")),
        log_every_batches=int(cfg["transformer_ae"].get("score_log_every_batches", 50)),
        discrepancy_weight=float(cfg["transformer_ae"].get("score_discrepancy_weight", 0.0)),
        return_components=True,
    )

    # tune discrepancy weight + threshold quantile on val (same selection rule as IF)
    tae_tune_rows: list[dict] = []
    tae_best = None
    tae_best_q = None
    tae_best_thr = None
    tae_best_w = None
    days_val = _span_days(ts, n_train, n_trainval)

    for w in tae_w_grid:
        combined = tae_recon + float(w) * tae_disc
        for q in q_grid:
            thr = threshold_from_train(combined[:n_train], float(q))
            cand = np.where(combined >= thr)[0]
            pred = candidates_to_pred_events(ts, close, cand, fc_params)

            pred_val = _filter_events_by_idx_range(pred, n_train, n_trainval)
            m_val = event_level_scores(baseline_events_val, pred_val, ev_params)
            fa_per_day = float(m_val.get("fp", 0)) / days_val if days_val > 0 else float("nan")

            row = {
                "discrepancy_weight": float(w),
                "threshold_quantile": float(q),
                "pointwise_threshold": float(thr),
                "val_precision": float(m_val["precision"]),
                "val_recall": float(m_val["recall"]),
                "val_f1": float(m_val["f1"]),
                "val_tp": int(m_val["tp"]),
                "val_fp": int(m_val["fp"]),
                "val_fn": int(m_val["fn"]),
                "false_alarms_per_day_val": fa_per_day,
                "n_pred_flashcrashes_val": int(len(pred_val)),
                "n_true_flashcrashes_val": int(len(baseline_events_val)),
            }
            tae_tune_rows.append(row)

            key = (row["val_f1"], row["val_recall"], -row["false_alarms_per_day_val"])
            if tae_best is None or key > tae_best:
                tae_best = key
                tae_best_q = float(q)
                tae_best_thr = float(thr)
                tae_best_w = float(w)

    if tae_best_thr is None or tae_best_q is None or tae_best_w is None:
        raise RuntimeError("TransformerAE tuning failed.")

    tae_scores = tae_recon + float(tae_best_w) * tae_disc
    tae_point_thr = float(tae_best_thr)
    thr_q = float(tae_best_q)
    tae_w = float(tae_best_w)

    tae_pct = percentiles_from_train(tae_scores, tae_scores[:n_train])
    tae_candidate_idxs = np.where(tae_scores >= tae_point_thr)[0]

    tae_pred_events = candidates_to_pred_events(ts, close, tae_candidate_idxs, fc_params)
    tae_pred_events_val = _filter_events_by_idx_range(tae_pred_events, n_train, n_trainval)
    tae_pred_events_test = _filter_events_by_idx_range(tae_pred_events, n_trainval, N)

    tae_pred_scored = annotate_events_with_severity(
        tae_pred_events, ts, tae_scores, tae_pct, model_name="transformer_ae"
    )
    tae_pred_scored_val = annotate_events_with_severity(
        tae_pred_events_val, ts, tae_scores, tae_pct, model_name="transformer_ae", clip_start_idx=n_train
    )
    tae_pred_scored_test = annotate_events_with_severity(
        tae_pred_events_test, ts, tae_scores, tae_pct, model_name="transformer_ae", clip_start_idx=n_trainval
    )

    out_dir = paths.results_dir / freq / "transformer_ae"
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        {
            "timestamp": ts.astype("datetime64[ns]"),
            "score": tae_scores.astype(np.float32),
            "score_percentile": tae_pct.astype(np.float32),
            "pointwise_anomaly": (tae_scores >= tae_point_thr).astype(np.int8),
        }
    ).to_csv(out_dir / "scores.csv", index=False)

    pd.DataFrame(tae_pred_scored).to_csv(out_dir / "flashcrashes.csv", index=False)
    pd.DataFrame(tae_tune_rows).to_csv(out_dir / "tuning_val.csv", index=False)

    plot_price_with_flashcrashes(
        ts,
        close,
        tae_pred_events,
        out_dir / "flashcrashes.png",
        f"{freq} - TransformerAE (q={thr_q:.3f}, w={tae_w:.2f})",
        split_idxs=[n_trainval],
        split_labels=["Train/Val | Test"],
        anomaly_idxs=tae_candidate_idxs if show_anomaly_points else None,
        reference_low_idxs=baseline_low_idxs,
    )
    _alias_plot_into_gallery(paths.results_dir, freq, "transformer_ae", out_dir / "flashcrashes.png")

    # evaluation + save
    tae_metrics_full = event_level_scores(baseline_events, tae_pred_events, ev_params)
    tae_metrics_full["roc_auc"] = pointwise_roc_auc(y_true, tae_scores)
    tae_metrics_full["threshold_quantile"] = float(thr_q)
    tae_metrics_full["pointwise_threshold"] = float(tae_point_thr)
    tae_metrics_full["n_pred_flashcrashes_full"] = int(len(tae_pred_events))

    tae_metrics_val = event_level_scores(baseline_events_val, tae_pred_events_val, ev_params)
    tae_metrics_val["roc_auc"] = pointwise_roc_auc(y_true_val, tae_scores[n_train:n_trainval])
    tae_metrics_val["threshold_quantile"] = float(thr_q)
    tae_metrics_val["pointwise_threshold"] = float(tae_point_thr)
    tae_metrics_val["discrepancy_weight"] = float(tae_w)
    tae_metrics_val["n_pred_flashcrashes_val"] = int(len(tae_pred_events_val))

    tae_metrics_test = event_level_scores(baseline_events_test, tae_pred_events_test, ev_params)
    tae_metrics_test["roc_auc"] = pointwise_roc_auc(y_true_test, tae_scores[n_trainval:])
    tae_metrics_test["threshold_quantile"] = float(thr_q)
    tae_metrics_test["pointwise_threshold"] = float(tae_point_thr)
    tae_metrics_test["discrepancy_weight"] = float(tae_w)
    tae_metrics_test["n_pred_flashcrashes_test"] = int(len(tae_pred_events_test))

    days_test = _span_days(ts, n_trainval, N)
    tae_metrics_test["false_alarms_per_day_test"] = (
        float(tae_metrics_test.get("fp", 0)) / days_test if days_test > 0 else float("nan")
    )

    (out_dir / "metrics_full.json").write_text(json.dumps(tae_metrics_full, indent=2), encoding="utf-8")
    (out_dir / "metrics_val.json").write_text(json.dumps(tae_metrics_val, indent=2), encoding="utf-8")
    (out_dir / "metrics_test.json").write_text(json.dumps(tae_metrics_test, indent=2), encoding="utf-8")

    summary["transformer_ae_full"] = tae_metrics_full
    summary["transformer_ae_val"] = tae_metrics_val
    summary["transformer_ae_test"] = tae_metrics_test

    return summary


# =============================================================================
# Main entrypoint
# =============================================================================
def main() -> None:
    """
    Run:
      python -m src.pipeline --config configs/default.yaml

    Writes:
      results/<freq>/<model>/...
      results/metrics_summary.json
      results/metrics_summary_full.csv
      results/metrics_summary.csv
      results/plots/...
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(".").resolve()
    paths = make_paths(root, cfg["project"]["out_dir"], cfg["outputs"]["results_dir"])

    # -------------------------------------------------------------------------
    # DATA DOWNLOAD + PREPROCESSING (1s data → resample to requested freqs)
    # -------------------------------------------------------------------------
    start = parse_dt(cfg["project"]["start_date"])
    end = parse_dt(cfg["project"]["end_date"])

    build_from_binance_1s_then_resample(
        symbol=cfg["project"]["symbol"],
        start_date=start,
        end_date=end,
        base_url=cfg["project"]["base_url"],
        raw_interval=cfg["project"]["raw_interval"],
        raw_1s_dir=paths.raw_dir / "1s",
        processed_dir=paths.processed_dir,
        frequencies=cfg["data"]["frequencies"],
        overwrite=cfg["data"]["overwrite_processed"],
        keep_zips=cfg["data"]["keep_downloaded_zips"],
        raw_cache_dir=(paths.raw_dir / "zips") if cfg["data"]["keep_downloaded_zips"] else None,
        save_raw_1s=cfg["data"].get("save_raw_1s", True),
        raw_1s_partition=cfg["data"].get("raw_1s_partition", "daily"),
    )

    # -------------------------------------------------------------------------
    # RUN PER FREQUENCY
    # -------------------------------------------------------------------------
    summaries: list[dict] = []
    for f in cfg["data"]["frequencies"]:
        logger.info(f"=== Frequency: {f} ===")
        summaries.append(run_for_frequency(cfg, paths, f))

    # -------------------------------------------------------------------------
    # RESULTS: save aggregated summaries + thesis tables + quick plots
    # -------------------------------------------------------------------------
    (paths.results_dir / "metrics_summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    rows_full: list[dict] = []
    for s in summaries:
        for model in ["isoforest", "transformer_ae"]:
            mv = s.get(f"{model}_val", {})
            mt = s.get(f"{model}_test", {})

            rows_full.append(
                {
                    "frequency": s["frequency"],
                    "model": model,
                    "contamination": float(mt.get("contamination", float("nan"))) if model == "isoforest" else float("nan"),
                    "discrepancy_weight": float(mt.get("discrepancy_weight", float("nan"))) if model == "transformer_ae" else float("nan"),
                    "threshold_quantile": float(mt.get("threshold_quantile", float("nan"))),
                    "pointwise_threshold": float(mt.get("pointwise_threshold", float("nan"))),
                    "val_precision": float(mv.get("precision", float("nan"))),
                    "val_recall": float(mv.get("recall", float("nan"))),
                    "val_f1": float(mv.get("f1", float("nan"))),
                    "val_roc_auc": float(mv.get("roc_auc", float("nan"))),
                    "test_precision": float(mt.get("precision", float("nan"))),
                    "test_recall": float(mt.get("recall", float("nan"))),
                    "test_f1": float(mt.get("f1", float("nan"))),
                    "test_roc_auc": float(mt.get("roc_auc", float("nan"))),
                    "n_pred_flashcrashes_val": int(mv.get("n_pred_flashcrashes_val", 0)),
                    "n_true_flashcrashes_val": int(s.get("n_baseline_flashcrashes_val", 0)),
                    "n_pred_flashcrashes_test": int(mt.get("n_pred_flashcrashes_test", 0)),
                    "n_true_flashcrashes_test": int(s.get("n_baseline_flashcrashes_test", 0)),
                    "false_alarms_per_day_test": float(mt.get("false_alarms_per_day_test", float("nan"))),
                    "test_tp": int(mt.get("tp", 0)),
                    "test_fp": int(mt.get("fp", 0)),
                    "test_fn": int(mt.get("fn", 0)),
                }
            )

    df_full = pd.DataFrame(rows_full)
    df_full.to_csv(paths.results_dir / "metrics_summary_full.csv", index=False)

    thesis_cols = [
        "frequency",
        "model",
        "contamination",
        "discrepancy_weight",
        "threshold_quantile",
        "pointwise_threshold",
        "val_f1",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_tp",
        "test_fp",
        "test_fn",
        "false_alarms_per_day_test",
        "n_pred_flashcrashes_test",
        "n_true_flashcrashes_test",
    ]

    df_thesis = df_full.copy()
    df_thesis.loc[df_thesis["model"] != "isoforest", "contamination"] = np.nan
    df_thesis.loc[df_thesis["model"] != "transformer_ae", "discrepancy_weight"] = np.nan
    df_thesis = df_thesis[thesis_cols].round(
        {
            "contamination": 5,
            "discrepancy_weight": 2,
            "threshold_quantile": 3,
            "pointwise_threshold": 6,
            "val_f1": 4,
            "test_precision": 4,
            "test_recall": 4,
            "test_f1": 4,
            "false_alarms_per_day_test": 4,
        }
    )
    df_thesis.to_csv(paths.results_dir / "metrics_summary.csv", index=False)

    # quick comparison plots (optional, non-fatal if fails)
    try:
        plots_dir = paths.results_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)

        pivot_f1 = df_full.pivot(index="frequency", columns="model", values="test_f1")
        pivot_f1.plot(kind="bar", figsize=(8, 4))
        plt.ylabel("Test F1")
        plt.title("Flashcrash detection: Test F1 by model")
        plt.tight_layout()
        plt.savefig(plots_dir / "summary_test_f1.png", dpi=150)
        plt.close()

        pivot_fa = df_full.pivot(index="frequency", columns="model", values="false_alarms_per_day_test")
        pivot_fa.plot(kind="bar", figsize=(8, 4))
        plt.ylabel("False alarms/day (test)")
        plt.title("Flashcrash detection: False alarms/day by model")
        plt.tight_layout()
        plt.savefig(plots_dir / "summary_false_alarms.png", dpi=150)
        plt.close()
    except Exception as e:
        logger.warning(f"Summary plots failed: {e}")

    logger.info(f"Done. Results in: {paths.results_dir}")


if __name__ == "__main__":
    main()
