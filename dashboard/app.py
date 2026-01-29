import base64
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

PROJECT_TITLE = "Hybrid Unsupervised Flash-Crash Detection in High-Frequency Cryptocurrency Time Series"

st.set_page_config(page_title=PROJECT_TITLE, layout="wide")

# -------------------------
# Styling (light-theme safe + KPI cards that always fit)
# -------------------------
st.markdown(
    """
<style>
.block-container { padding-top: 1.0rem; padding-bottom: 2.25rem; }
h1, h2, h3 { letter-spacing: -0.02em; }
h1 { margin-bottom: 0.2rem; }
[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid rgba(0,0,0,0.08); }
.small-note { color: rgba(0,0,0,0.60); font-size: 0.85rem; margin-top: -6px; }
hr { margin: 0.75rem 0 1rem 0; }

/* ===== Custom KPI cards that always fit (wrap + responsive font) ===== */
.kpi-card{
  border: 1px solid rgba(0,0,0,0.08);
  border-radius: 14px;
  padding: 12px 12px;
  background: rgba(255,255,255,0.92);
  height: 100%;
}
.kpi-label{
  font-size: clamp(0.74rem, 0.9vw, 0.92rem);
  color: rgba(0,0,0,0.65);
  margin-bottom: 6px;
  line-height: 1.2;
  overflow-wrap: anywhere;
  word-break: break-word;
  white-space: normal;
}
.kpi-value{
  font-size: clamp(0.92rem, 1.15vw, 1.20rem);
  font-weight: 800;
  color: rgba(0,0,0,0.88);
  line-height: 1.15;
  overflow-wrap: anywhere;
  word-break: break-word;
  white-space: normal;
}
</style>
""",
    unsafe_allow_html=True,
)

# -------------------------
# Paths (make Streamlit robust)
# -------------------------
# dashboard/app.py -> project root = dashboard/..
ROOT = Path(__file__).resolve().parents[1]


def find_first_existing(paths):
    for p in paths:
        if p is not None and Path(p).exists():
            return Path(p)
    return None


def find_metrics_file() -> Optional[Path]:
    common = [
        ROOT / "results" / "metrics_summary.csv",
        ROOT / "results" / "metrics.csv",
        ROOT / "results" / "summary.csv",
        ROOT / "flashcrash_detection_project" / "results" / "metrics_summary.csv",
        ROOT / "flashcrash_detection_project_CLEAN_v2" / "results" / "metrics_summary.csv",
    ]
    hit = find_first_existing(common)
    if hit:
        return hit

    hits = list(ROOT.rglob("metrics_summary.csv"))
    if hits:
        return hits[0]

    for name in ["metrics.csv", "summary.csv", "metrics_summary_v2.csv"]:
        hits2 = list(ROOT.rglob(name))
        if hits2:
            return hits2[0]

    return None


metrics_path = find_metrics_file()

if metrics_path is not None and metrics_path.exists():
    df = pd.read_csv(metrics_path)
    metrics_note = f"Metrics loaded: {metrics_path.name}"
else:
    df = pd.DataFrame()
    metrics_note = "Metrics not found (run pipeline to generate results/metrics_summary.csv)"

# Decide results_dir based on metrics file (if found)
results_dir = metrics_path.parent if metrics_path else (ROOT / "results")
plots_dir = results_dir / "plots"
results_dir.mkdir(parents=True, exist_ok=True)
plots_dir.mkdir(parents=True, exist_ok=True)

freqs = ["10s", "30s", "1min"]
freq_label = {"10s": "10seconds", "30s": "30seconds", "1min": "1 min"}
file_tag = {"10s": "10seconds", "30s": "30seconds", "1min": "1min"}


def resolve_plot(freq: str, model_key: str) -> Optional[Path]:
    tag = file_tag.get(freq, freq)
    folder = results_dir / freq / model_key

    preferred = {
        "rule_based": folder / f"flash crash rule method - {tag}.png",
        "isoforest": folder / f"flash crash i forest - {tag}.png",
        "transformer_ae": folder / f"flash crash transformer auto encoder - {tag}.png",
    }.get(model_key)

    candidates = []
    if preferred is not None:
        candidates.append(preferred)

    candidates += [
        folder / "flashcrashes.png",
        plots_dir / f"{freq}_{model_key}_flashcrashes.png",
    ]

    for p in candidates:
        if p.exists():
            return p

    patterns = {
        "rule_based": [f"flash crash rule method - {tag}.png", "flashcrashes.png"],
        "isoforest": [f"flash crash i forest - {tag}.png", "flashcrashes.png"],
        "transformer_ae": [f"flash crash transformer auto encoder - {tag}.png", "flashcrashes.png"],
    }.get(model_key, [])

    for pat in patterns:
        hits = list(ROOT.rglob(pat))
        if hits:
            hits_sorted = sorted(
                hits,
                key=lambda x: (
                    str(freq) not in str(x).lower(),
                    str(model_key) not in str(x).lower(),
                    len(str(x)),
                ),
            )
            return hits_sorted[0]

    return None


def fmt(x, nd=4):
    try:
        if pd.isna(x):
            return "—"
        return f"{float(x):.{nd}f}"
    except Exception:
        return "—"


def fmt_int(x):
    try:
        if pd.isna(x):
            return "—"
        return str(int(float(x)))
    except Exception:
        return "—"


def label_model(m: str) -> str:
    return {"isoforest": "Isolation Forest", "transformer_ae": "Transformer Auto Encoder"}.get(m, m)


def kpi_card(label: str, value: str):
    st.markdown(
        f"""
<div class="kpi-card">
  <div class="kpi-label">{label}</div>
  <div class="kpi-value">{value}</div>
</div>
        """,
        unsafe_allow_html=True,
    )


# -------------------------
# Sidebar navigation
# -------------------------
st.sidebar.title("Navigate")
nav = st.sidebar.selectbox(
    "Select view",
    ["Home", "10seconds", "30seconds", "1 min"],
    index=0,
)

# Clean status (no green popup)
st.sidebar.markdown(f"<div class='small-note'>{metrics_note}</div>", unsafe_allow_html=True)

st.sidebar.markdown("**Legend**")
st.sidebar.markdown("- Red dots = detections")
st.sidebar.markdown("- Light X = rule reference")
st.sidebar.caption("If an X appears without a red dot on a model plot, that flash crash was missed by the model.")

# -------------------------
# Home
# -------------------------
st.title(PROJECT_TITLE)
st.markdown("<div class='small-note'>Rule reference vs Isolation Forest and Transformer Auto Encoder</div>", unsafe_allow_html=True)
st.markdown("<hr/>", unsafe_allow_html=True)

if nav == "Home":
    st.subheader("Overall scores (all datasets)")

    if not df.empty and "model" in df.columns:
        df_models_all = df[df["model"].isin(["isoforest", "transformer_ae"])].copy()
    else:
        df_models_all = pd.DataFrame()

    if not df_models_all.empty:
        show = df_models_all.copy()
        show["Dataset"] = show["frequency"].map(freq_label).fillna(show["frequency"])
        show["Model"] = show["model"].map(label_model)
        cols = [
            "Dataset",
            "Model",
            "test_precision",
            "test_recall",
            "test_f1",
            "test_tp",
            "test_fp",
            "test_fn",
            "false_alarms_per_day_test",
        ]
        show = show[cols].rename(
            columns={
                "test_precision": "Precision",
                "test_recall": "Recall",
                "test_f1": "F1",
                "test_tp": "TP",
                "test_fp": "FP",
                "test_fn": "FN",
                "false_alarms_per_day_test": "False alarms/day",
            }
        )
        st.dataframe(show, use_container_width=True, hide_index=True)
    else:
        st.info("No metrics rows available yet.")

    st.subheader("Project overview")
    st.markdown(
        """
This project detects **flash crashes** in **high-frequency cryptocurrency time series** using a hybrid unsupervised approach.

- A **rule-based method** is used as the reference detector.
- Two unsupervised models are evaluated against it: **Isolation Forest** and a **Transformer Auto Encoder**.
- **How to read plots:** Red dots = method detections, Light X = rule reference.  
  If an X appears *without* a red dot on a model plot, that flash crash was **missed**.
        """
    )

# -------------------------
# Dataset pages
# -------------------------
else:
    # map nav label back to freq key
    inv = {"10seconds": "10s", "30seconds": "30s", "1 min": "1min"}
    f = inv[nav]

    if not df.empty and {"frequency", "model"}.issubset(df.columns):
        df_f = df[df["frequency"] == f].copy()
        df_models = df_f[df_f["model"].isin(["isoforest", "transformer_ae"])].copy()
    else:
        df_f = pd.DataFrame()
        df_models = pd.DataFrame()

    st.header(f"{freq_label.get(f, f)} dataset")
    st.caption("Red dots = method detections • Light X = rule reference (X without dot = missed)")

    # Reference count
    n_true = "—"
    if not df_f.empty and "n_true_flashcrashes_test" in df_f.columns:
        s = pd.to_numeric(df_f["n_true_flashcrashes_test"], errors="coerce").dropna()
        if not s.empty:
            n_true = str(int(float(s.iloc[0])))

    best_f1 = "—"
    best_recall = "—"
    lowest_fpday = "—"

    if not df_models.empty:
        if "test_f1" in df_models.columns:
            s = pd.to_numeric(df_models["test_f1"], errors="coerce")
            if s.notna().any():
                r = df_models.loc[s.idxmax()]
                best_f1 = f"{label_model(r['model'])} (F1={fmt(r.get('test_f1'))})"
        if "test_recall" in df_models.columns:
            s = pd.to_numeric(df_models["test_recall"], errors="coerce")
            if s.notna().any():
                r = df_models.loc[s.idxmax()]
                best_recall = f"{label_model(r['model'])} (Recall={fmt(r.get('test_recall'))})"
        if "false_alarms_per_day_test" in df_models.columns:
            s = pd.to_numeric(df_models["false_alarms_per_day_test"], errors="coerce")
            if s.notna().any():
                r = df_models.loc[s.idxmin()]
                lowest_fpday = f"{label_model(r['model'])} ({fmt(r.get('false_alarms_per_day_test'))}/day)"

    # ✅ KPI cards that wrap and always fit
    c1, c2, c3, c4 = st.columns(4, gap="large")
    with c1:
        kpi_card("Reference flash crashes (test)", n_true)
    with c2:
        kpi_card("Best model (Test F1)", best_f1)
    with c3:
        kpi_card("Best model (Recall)", best_recall)
    with c4:
        kpi_card("Lowest false alarms/day", lowest_fpday)

    st.subheader("Scores for testing phase")
    if not df_models.empty:
        show = df_models.copy()
        show["Model"] = show["model"].map(label_model)
        show = show[
            [
                "Model",
                "test_precision",
                "test_recall",
                "test_f1",
                "test_tp",
                "test_fp",
                "test_fn",
                "false_alarms_per_day_test",
            ]
        ].rename(
            columns={
                "test_precision": "Precision",
                "test_recall": "Recall",
                "test_f1": "F1",
                "test_tp": "TP",
                "test_fp": "FP",
                "test_fn": "FN",
                "false_alarms_per_day_test": "False alarms/day",
            }
        )
        st.dataframe(show, use_container_width=True, hide_index=True)
    else:
        st.info("No metrics rows available yet.")

    st.subheader("Plots")
    colA, colB, colC = st.columns(3)

    p_rule = resolve_plot(f, "rule_based")
    p_isf = resolve_plot(f, "isoforest")
    p_tae = resolve_plot(f, "transformer_ae")

    with colA:
        st.markdown("**Rule method (reference)**")
        if p_rule and p_rule.exists():
            st.image(str(p_rule), use_container_width=True)
        else:
            st.info(f"Missing plot: {f}/rule_based")

    with colB:
        st.markdown("**Isolation Forest**")
        if p_isf and p_isf.exists():
            st.image(str(p_isf), use_container_width=True)
        else:
            st.info(f"Missing plot: {f}/isoforest")

    with colC:
        st.markdown("**Transformer Auto Encoder**")
        if p_tae and p_tae.exists():
            st.image(str(p_tae), use_container_width=True)
        else:
            st.info(f"Missing plot: {f}/transformer_ae")
