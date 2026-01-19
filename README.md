# Flash Crash Detection (Rule-based Reference + Isolation Forest + Anomaly-Transformer AutoEncoder)

This project detects *flash crashes* in **original (non-synthetic)** high-frequency crypto data from Binance.

## What the pipeline does


### Download reliability

Binance Vision downloads can occasionally fail mid-run with transient connection resets (e.g., `RemoteDisconnected` / `Connection aborted`). This project uses a **retry + backoff downloader** so the pipeline should keep going instead of crashing.

If your network is unstable or you want resumable runs, set `data.keep_downloaded_zips: true` in `config.yaml` so each daily zip is cached under `data/raw/zips/`.

For each requested frequency (**10s / 30s / 1min**):

1) Download **original Binance 1-second klines** for the configured symbol + date range  
2) Resample 1s → **10s / 30s / 1min** OHLCV  
3) **Rule-based flashcrash rules (reference baseline)**  
   - Find flashcrash events directly from price (drop + rebound within windows)  
   - This serves as the **reference** (pseudo-ground-truth) for evaluation
4) **Isolation Forest (unsupervised)**
   - Build features, split **chronologically** (default **40% train / 20% val / 40% test**)  
   - Train Isolation Forest on the train split  
   - Score anomalies on the full series  
   - Select pointwise anomalies using a train-based quantile threshold. If you provide a grid in
     `tuning.threshold_quantiles`, the best threshold is selected using **validation F1**.  
   - Convert anomaly points → **flashcrash events** using the same `flashcrash_rules` (drop + rebound checks)
5) **Transformer AutoEncoder (Anomaly-Transformer inspired, unsupervised)**
   - Same workflow as Isolation Forest, but anomaly score is:
     - reconstruction error, plus
     - optional attention discrepancy (KL(attention || Gaussian prior)) weighted by `w`.
   - `tuning.transformer_discrepancy_weights` and `tuning.threshold_quantiles` are tuned on validation.

**Important:** The learned models are evaluated **against the rule-based reference**. The reference is *not* shown as a “model row” in the summary table; it is the baseline you compare to.

## Outputs

Results are written to `results/`:

- `results/<freq>/rule_based/flashcrashes.csv` + `flashcrashes.png`
- `results/<freq>/isoforest/` (scores + predicted flashcrashes + plot)
- `results/<freq>/transformer_ae/` (scores + predicted flashcrashes + plot)
- `results/metrics_summary.csv` (thesis-friendly metrics; learned models only)
- `results/metrics_summary_full.csv` (full metrics: val + test + extra diagnostics)
- `results/metrics_summary.json` (full per-frequency summaries)

## Configuration

Edit `config.yaml`:
- `project.symbol`, `start_date`, `end_date`
- `flashcrash_rules.*` (drop/rebound thresholds and windows)
- `tuning.threshold_quantiles` (recommended) or `scoring.threshold_quantile`
- `isolation_forest.*`
- `transformer_ae.*`

## Notes for thesis writing

- It is normal to see **very similar** flashcrash dots between models because both learned models
  ultimately apply the **same flashcrash rules** after flagging pointwise anomalies.
  Differences are more visible when you also plot the *raw anomaly points* (enable
  `outputs.plot_show_anomaly_points: true`) and when you report **TP/FP/FN** and
  false-alarms-per-day.

## Changelog
- v18: Fix config key `score_log_every_batches` passed into `train_transformer_ae` (now removed from training kwargs). Adds stable progress logs.
- v19: Learned models now generate flashcrash events from anomaly points + rules (instead of filtering baseline events). Dashboard/table shows learned models only (baseline is reference).
