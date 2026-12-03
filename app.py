# app.py
# Streamlit dashboard for the breast cancer histopathology classifier.
# Runs CNN inference on uploaded slides, shows Grad-CAM heatmaps, model metrics etc.

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any, Optional

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (
    predict_cancer,
    validate_image_input,
    ImageValidationError,
    ModelNotFoundError,
    load_classification_model,
    load_optimal_threshold,
)
from src.preprocess import scan_and_validate_dataset, parse_breakhis_filename, SUBTYPE_MAPPINGS
from src.gradcam import compute_gradcam_heatmap, generate_gradcam_overlay
from src.bach_generalization import check_bach_availability, evaluate_bach_generalization

st.set_page_config(
    page_title="HistopathAI | Breast Histopathology",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme" not in st.session_state:
    st.session_state["theme"] = "dark"
if "active_nav" not in st.session_state:
    st.session_state["active_nav"] = "Overview"


def get_css(theme: str) -> str:
    dark = theme == "dark"
    c = {
        "bg":          "#0a0e1a" if dark else "#f1f5f9",
        "card":        "#111827" if dark else "#ffffff",
        "card2":       "#1a2234" if dark else "#f8fafc",
        "border":      "#1e293b" if dark else "#e2e8f0",
        "txt":         "#f1f5f9" if dark else "#0f172a",
        "txt2":        "#94a3b8" if dark else "#475569",
        "muted":       "#64748b" if dark else "#94a3b8",
        "blue":        "#3b82f6" if dark else "#2563eb",
        "green":       "#10b981" if dark else "#059669",
        "red":         "#ef4444" if dark else "#dc2626",
        "topbar":      "#0f172a" if dark else "#ffffff",
        "shadow":      "0 4px 24px -4px rgba(0,0,0,0.5)" if dark else "0 1px 4px rgba(0,0,0,0.06)",
        "badge_bg":    "rgba(59,130,246,0.14)" if dark else "rgba(37,99,235,0.07)",
        "badge_bdr":   "rgba(59,130,246,0.3)"  if dark else "rgba(37,99,235,0.18)",
        "sidebar_bg":  "#0d1424" if dark else "#ffffff",
        "sidebar_txt": "#cbd5e1" if dark else "#334155",
        "hover_bg":    "rgba(59,130,246,0.1)"  if dark else "rgba(37,99,235,0.05)",
        "input_bg":    "#1e293b" if dark else "#f8fafc",
        "input_bdr":   "#334155" if dark else "#cbd5e1",
    }
    return f"""<style>
    .stApp {{ background:{c['bg']}; color:{c['txt']}; font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; }}

    section[data-testid="stSidebar"] {{ background:{c['sidebar_bg']}; border-right:1px solid {c['border']}; }}
    section[data-testid="stSidebar"] * {{ color:{c['sidebar_txt']} !important; }}
    section[data-testid="stSidebar"] .stRadio label {{ padding:8px 14px; border-radius:8px; margin:2px 0; transition:background 0.15s; display:block; cursor:pointer; }}
    section[data-testid="stSidebar"] .stRadio label:hover {{ background:{c['hover_bg']}; }}

    .ov-card {{ background:{c['card']}; border:1px solid {c['border']}; border-radius:14px; padding:24px; box-shadow:{c['shadow']}; margin-bottom:20px; }}
    .kpi {{ background:{c['card']}; border:1px solid {c['border']}; border-radius:14px; padding:20px; box-shadow:{c['shadow']}; position:relative; overflow:hidden; transition:transform 0.15s,border-color 0.15s; }}
    .kpi::before {{ content:""; position:absolute; top:0; left:0; right:0; height:3px; background:linear-gradient(90deg,{c['blue']},#818cf8); }}
    .kpi:hover {{ transform:translateY(-2px); border-color:{c['blue']}; }}
    .kpi-label {{ font-size:0.78rem; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; color:{c['txt2']}; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center; }}
    .kpi-num {{ font-size:2.1rem; font-weight:800; color:{c['txt']}; letter-spacing:-0.03em; line-height:1.1; margin-bottom:4px; }}
    .kpi-sub {{ font-size:0.8rem; color:{c['muted']}; font-weight:500; }}

    .pg-title {{ font-size:1.5rem; font-weight:800; letter-spacing:-0.02em; color:{c['txt']}; margin-bottom:4px; }}
    .pg-desc  {{ font-size:0.95rem; color:{c['txt2']}; margin-bottom:24px; line-height:1.55; }}

    .brand {{ font-size:1.3rem; font-weight:800; color:{c['txt']}; display:flex; align-items:center; gap:10px; }}
    .brand-pill {{ background:linear-gradient(135deg,{c['blue']},#818cf8); color:#fff; font-size:0.65rem; font-weight:700; padding:3px 8px; border-radius:6px; letter-spacing:0.06em; text-transform:uppercase; }}
    .chip {{ background:{c['badge_bg']}; color:{c['blue']}; border:1px solid {c['badge_bdr']}; font-size:0.78rem; font-weight:600; padding:4px 12px; border-radius:9999px; display:inline-flex; align-items:center; gap:5px; }}

    .dx-mal {{ background:linear-gradient(135deg,rgba(239,68,68,0.07),rgba(220,38,38,0.14)); border:1px solid rgba(239,68,68,0.3); border-left:5px solid {c['red']}; border-radius:12px; padding:20px 22px; margin-bottom:20px; }}
    .dx-ben {{ background:linear-gradient(135deg,rgba(16,185,129,0.07),rgba(5,150,105,0.14)); border:1px solid rgba(16,185,129,0.3); border-left:5px solid {c['green']}; border-radius:12px; padding:20px 22px; margin-bottom:20px; }}
    .dx-title {{ font-size:1.3rem; font-weight:800; margin-bottom:4px; }}
    .dx-title.mal {{ color:{c['red']}; }}
    .dx-title.ben {{ color:{c['green']}; }}
    .dx-meta {{ font-size:0.88rem; color:{c['txt2']}; }}

    .tag {{ display:inline-block; background:{c['card2']}; border:1px solid {c['border']}; color:{c['txt2']}; padding:3px 10px; border-radius:6px; font-size:0.76rem; font-weight:600; margin:2px 4px 2px 0; }}

    .stButton > button {{ border-radius:10px; font-weight:600; padding:10px 20px; transition:transform 0.15s,box-shadow 0.15s; }}
    .stButton > button:hover {{ transform:translateY(-1px); box-shadow:0 4px 14px rgba(37,99,235,0.18); }}

    .stSelectbox > div > div, .stTextInput > div > div {{ background:{c['input_bg']}; border-color:{c['input_bdr']}; color:{c['txt']}; border-radius:8px; }}
    [data-testid="stMetric"] {{ background:{c['card']}; border:1px solid {c['border']}; border-radius:10px; padding:14px 16px; }}
    [data-testid="stMetricLabel"] {{ color:{c['txt2']} !important; font-weight:600 !important; }}
    [data-testid="stMetricValue"] {{ color:{c['txt']} !important; }}

    .foot {{ text-align:center; padding:24px 0 12px; font-size:0.78rem; color:{c['muted']}; border-top:1px solid {c['border']}; margin-top:32px; }}
    .stDataFrame {{ border-radius:10px; overflow:hidden; }}
    .stProgress > div > div {{ border-radius:6px; }}
</style>"""


st.markdown(get_css(st.session_state["theme"]), unsafe_allow_html=True)

# top bar
c1, c2, c3 = st.columns([4, 4, 2])
with c1:
    st.markdown('<div class="brand">🔬 HistopathAI <span class="brand-pill">Research</span></div>',
                unsafe_allow_html=True)
with c2:
    model_ok = Path("models/cancer_cnn.keras").exists()
    status   = "🟢 CNN Active" if model_ok else "⚠️ Model Missing"
    st.markdown(f'<div style="text-align:center;padding-top:2px"><span class="chip">{status}</span></div>',
                unsafe_allow_html=True)
with c3:
    cur = st.session_state["theme"]
    if st.button("🌙 Dark" if cur == "light" else "☀️ Light", key="thm", use_container_width=True):
        st.session_state["theme"] = "dark" if cur == "light" else "light"
        st.rerun()

# sidebar
with st.sidebar:
    st.markdown("### 🔬 HistopathAI")
    st.caption("Histopathology Research Platform")
    st.markdown("---")

    pages = [
        "Overview", "Image Analysis", "Explainable AI (Grad-CAM)",
        "Model Performance", "Training Analytics", "Dataset Explorer",
        "BACH Generalization", "About & Ethics",
    ]
    page = st.radio("Navigation", pages,
                    index=pages.index(st.session_state["active_nav"]),
                    label_visibility="collapsed")
    st.session_state["active_nav"] = page

    st.markdown("---")
    st.markdown("**⚙️ Diagnostic Threshold**")
    default_thresh = min(0.90, max(0.10, round(load_optimal_threshold("models"), 2)))
    threshold = st.slider("Malignancy Threshold", 0.10, 0.90, default_thresh, 0.05,
                          help="Prob cutoff for classifying as Malignant (defaults to Youden's J optimal threshold).")
    mode = "High Sensitivity" if threshold < default_thresh - 0.10 else ("Optimal / Balanced" if threshold <= default_thresh + 0.05 else "High Specificity")
    st.caption(f"Threshold: **{threshold:.2f}** · {mode}")

    st.markdown("---")
    st.caption("**Dataset**: BreaKHis 100X H&E\n\n**Arch**: Scratch CNN v2\n\n**Leakage**: 0% (patient-level)")


@st.cache_data
def load_metrics():
    p = Path("models/evaluation_metrics.json")
    if p.exists():
        with open(p) as f:
            return json.load(f)
    return {}


# -------------------------------------------------------------------------
# OVERVIEW
# -------------------------------------------------------------------------
if page == "Overview":
    st.markdown('<div class="pg-title">Histopathology Research Hub</div>', unsafe_allow_html=True)
    st.markdown('<div class="pg-desc">CNN trained from scratch on BreaKHis slides with patient-isolated splits and Grad-CAM visualization.</div>', unsafe_allow_html=True)

    m = load_metrics()
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown("""<div class="kpi"><div class="kpi-label"><span>Biopsy Slides</span> 🔬</div>
        <div class="kpi-num">771</div><div class="kpi-sub">234 Benign · 537 Malignant</div></div>""", unsafe_allow_html=True)
    with k2:
        st.markdown("""<div class="kpi"><div class="kpi-label"><span>Patients</span> 🛡️</div>
        <div class="kpi-num">82</div><div class="kpi-sub">Zero cross-split overlap</div></div>""", unsafe_allow_html=True)
    with k3:
        rv = m.get("recall_sensitivity", 0) * 100
        st.markdown(f"""<div class="kpi"><div class="kpi-label"><span>Test Recall</span> 🎯</div>
        <div class="kpi-num" style="color:#059669">{rv:.1f}%</div><div class="kpi-sub">Carcinoma detection rate</div></div>""", unsafe_allow_html=True)
    with k4:
        av = m.get("roc_auc", 0)
        st.markdown(f"""<div class="kpi"><div class="kpi-label"><span>ROC-AUC</span> 📈</div>
        <div class="kpi-num" style="color:#2563eb">{av:.3f}</div><div class="kpi-sub">On 143 held-out slides</div></div>""", unsafe_allow_html=True)

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="ov-card">', unsafe_allow_html=True)
        st.subheader("🔬 Core Principles")
        st.markdown("""
- **From-Scratch Training** — No pretrained weights. Everything learns from BreaKHis data only.
- **Patient-Level Splits** — Slides from the same patient stay in one split. No leakage.
- **Oncology Priority** — Lower threshold → catch more cancer (fewer missed cases).
- **Grad-CAM** — Heatmaps show which tissue regions the network focused on.
""")
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="ov-card">', unsafe_allow_html=True)
        st.subheader("📊 System Status")
        model_status = "✅ Found" if Path("models/cancer_cnn.keras").exists() else "❌ Not trained yet"
        st.markdown(f"""
- **Model**: `cancer_cnn.keras` ({model_status})
- **Dataset**: BreaKHis (100X, H&E stained)
- **Subtypes**: Adenosis, Fibroadenoma, Ductal / Lobular / Mucinous / Papillary Carcinoma
- **Explainability**: Grad-CAM on last conv layer
""")
        st.markdown('</div>', unsafe_allow_html=True)


# -------------------------------------------------------------------------
# IMAGE ANALYSIS
# -------------------------------------------------------------------------
elif page == "Image Analysis":
    st.markdown('<div class="pg-title">Histopathological Image Analysis</div>', unsafe_allow_html=True)
    st.markdown('<div class="pg-desc">Upload a microscopic slide or pick a benchmark sample and run CNN inference.</div>', unsafe_allow_html=True)

    col_in, col_out = st.columns(2, gap="large")

    with col_in:
        st.markdown('<div class="ov-card">', unsafe_allow_html=True)
        st.subheader("1. Upload Histopathology Slide")
        src = st.radio("Choose Input Source:", ["Upload Image File", "Select Benchmark Sample Slide"],
                       horizontal=True, label_visibility="visible")

        chosen_img = None
        slide_meta = {}

        if src == "Upload Image File":
            up = st.file_uploader("Upload biopsy slide", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])
            if up:
                chosen_img = up
                slide_meta = {"source": "upload", "name": up.name}
        else:
            cands = []
            for d in ["dataset/benign", "dataset/malignant"]:
                if Path(d).exists():
                    cands.extend(list(Path(d).glob("*.png"))[:20])
            if cands:
                label_map = {}
                for p in cands:
                    mt  = parse_breakhis_filename(p.name)
                    key = f"{p.parent.name.upper()}: {p.name}"
                    label_map[key] = (str(p), mt)
                sel = st.selectbox("Select a benchmark sample:", list(label_map.keys()))
                chosen_img, slide_meta = label_map[sel]
            else:
                st.info("No dataset slides found.")

        if chosen_img:
            try:
                prev = Image.open(chosen_img)
                st.markdown("**Image Preview:**")
                st.image(prev, use_container_width=True)
                tags  = f'<span class="tag">📏 {prev.size[0]}×{prev.size[1]}</span>'
                tags += f'<span class="tag">🎨 {prev.mode}</span>'
                tags += '<span class="tag">🔬 100X</span>'
                if "patient_id" in slide_meta:
                    tags += f'<span class="tag">🏷️ {slide_meta["patient_id"]}</span>'
                st.markdown(f'<div style="margin-top:6px">{tags}</div>', unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Cannot preview: {e}")
        st.markdown('</div>', unsafe_allow_html=True)

    with col_out:
        st.markdown('<div class="ov-card">', unsafe_allow_html=True)
        st.subheader("2. Diagnostic Classification Result")

        if not chosen_img:
            st.markdown("""<div style="text-align:center;padding:40px 10px;color:#94a3b8">
            <div style="font-size:2.5rem;margin-bottom:10px">🔬</div>
            <div style="font-weight:600">No Slide Selected</div>
            <div style="font-size:0.85rem;margin-top:4px">Pick or upload a slide on the left.</div>
            </div>""", unsafe_allow_html=True)
        else:
            if st.button("⚡ Run CNN Diagnostic Inference", type="primary", use_container_width=True):
                with st.spinner("Running neural inference..."):
                    try:
                        res = predict_cancer(chosen_img, model_path="models/cancer_cnn.keras",
                                             threshold=threshold, include_gradcam=True)
                        st.session_state["last_result"] = res
                    except ImageValidationError as e:
                        st.error(f"❌ Image Error: {e}")
                    except ModelNotFoundError as e:
                        st.error(f"❌ Model not found: {e}")
                    except Exception as e:
                        st.error(f"❌ Inference failed: {e}")

            res = st.session_state.get("last_result")
            if res:
                mal  = res["malignant_probability"]
                ben  = res["benign_probability"]
                conf = res["confidence_percentage"]

                if res["is_malignant"]:
                    st.markdown(f"""<div class="dx-mal"><div class="dx-title mal">⚠️ MALIGNANT TISSUE DETECTED</div>
                    <div class="dx-meta">Model Confidence: <b>{conf}</b> | Threshold: {threshold:.1f}</div></div>""",
                                unsafe_allow_html=True)
                else:
                    st.markdown(f"""<div class="dx-ben"><div class="dx-title ben">✅ BENIGN TISSUE</div>
                    <div class="dx-meta">Model Confidence: <b>{conf}</b> | Threshold: {threshold:.1f}</div></div>""",
                                unsafe_allow_html=True)

                st.markdown("**Probability Distribution**")
                mc, bc = st.columns(2)
                with mc:
                    st.metric("Malignant Probability", f"{mal*100:.2f}%")
                    st.progress(mal)
                with bc:
                    st.metric("Benign Probability", f"{ben*100:.2f}%")
                    st.progress(ben)

                st.markdown(f"""
🔍 **Clinical Risk Interpretation**

| Field | Value |
|-------|-------|
| Risk Category | {res['risk_level']} |
| Source Dimensions | {res['original_dimensions']} ({res['format']}) |
| Architecture | {res['model_architecture']} |
""")

                if res.get("gradcam_available"):
                    st.markdown("---")
                    st.markdown("**🧠 Grad-CAM Activation Map**")
                    gc1, gc2 = st.columns(2)
                    with gc1:
                        st.image(res["gradcam_heatmap"], caption="Activation Heatmap", use_container_width=True)
                    with gc2:
                        st.image(res["gradcam_overlay"], caption="Heatmap Overlay", use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)


# -------------------------------------------------------------------------
# GRAD-CAM
# -------------------------------------------------------------------------
elif page == "Explainable AI (Grad-CAM)":
    st.markdown('<div class="pg-title">Explainable AI — Grad-CAM</div>', unsafe_allow_html=True)
    st.markdown('<div class="pg-desc">Shows which tissue regions the CNN paid attention to when making its prediction.</div>', unsafe_allow_html=True)

    cands = []
    for d in ["dataset/benign", "dataset/malignant"]:
        if Path(d).exists():
            cands.extend(list(Path(d).glob("*.png"))[:12])

    if not cands:
        st.info("No slides found in dataset folder.")
    else:
        label_map = {f"{p.parent.name.upper()}: {p.name}": str(p) for p in cands}
        key  = st.selectbox("Select slide:", list(label_map.keys()))
        path = label_map[key]

        if st.button("🔍 Generate Saliency Maps", type="primary"):
            with st.spinner("Computing Grad-CAM..."):
                try:
                    res = predict_cancer(path, threshold=threshold, include_gradcam=True)
                    if res.get("gradcam_available"):
                        g1, g2, g3 = st.columns(3)
                        with g1:
                            st.markdown("##### Original Slide")
                            st.image(path, use_container_width=True)
                            st.caption(key.split(":")[0])
                        with g2:
                            st.markdown("##### Grad-CAM Heatmap")
                            st.image(res["gradcam_heatmap"], use_container_width=True)
                            st.caption("Last conv layer activations")
                        with g3:
                            st.markdown("##### Overlay")
                            st.image(res["gradcam_overlay"], use_container_width=True)
                            st.caption(f"{res['prediction']} ({res['confidence_percentage']})")

                        st.markdown('<div class="ov-card">', unsafe_allow_html=True)
                        st.markdown(f"""
**Prediction**: `{res['prediction']}` &nbsp;|&nbsp; Malignant prob: `{res['malignant_probability']*100:.2f}%`

- **Red/Yellow** — Where the network detected abnormal features
- **Blue/Cyan** — Regions with little influence on the prediction
- This is model attention, not a clinical finding
""")
                        st.markdown('</div>', unsafe_allow_html=True)
                    else:
                        st.error(f"Grad-CAM failed: {res.get('gradcam_error')}")
                except Exception as ex:
                    st.error(f"Error: {ex}")


# -------------------------------------------------------------------------
# MODEL PERFORMANCE
# -------------------------------------------------------------------------
elif page == "Model Performance":
    st.markdown('<div class="pg-title">Independent Test Set Evaluation</div>', unsafe_allow_html=True)
    st.markdown('<div class="pg-desc">Metrics computed on 143 slides the model never saw during training.</div>', unsafe_allow_html=True)

    m = load_metrics()
    if m:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Overall Accuracy",    f"{m.get('accuracy',0)*100:.2f}%")
        c2.metric("Precision",           f"{m.get('precision',0)*100:.2f}%")
        c3.metric("Recall (Sensitivity)", f"{m.get('recall_sensitivity',0)*100:.2f}%")
        c4.metric("Specificity",         f"{m.get('specificity',0)*100:.2f}%")
        c5.metric("F1-Score",            f"{m.get('f1_score',0):.4f}")

        st.markdown("")
        left, right = st.columns(2, gap="large")

        with left:
            st.markdown('<div class="ov-card">', unsafe_allow_html=True)
            st.subheader("Test Set Confusion Matrix 🔗")
            n = m.get("test_samples", 143)
            st.caption(f"Independent Test Set Samples Evaluated: **{n}**")
            cm_img = Path("models/confusion_matrix.png")
            if cm_img.exists():
                st.image(str(cm_img), use_container_width=True)
            else:
                st.info("Train the model to generate the confusion matrix.")
            st.markdown('</div>', unsafe_allow_html=True)

        with right:
            st.markdown('<div class="ov-card">', unsafe_allow_html=True)
            st.subheader("🚨 Oncology Error Analysis")
            tp = m.get("true_positives_malignant", 0)
            tn = m.get("true_negatives_benign", 0)
            fp = m.get("false_positives", 0)
            fn = m.get("false_negatives_malignant_missed", 0)
            st.markdown(f"""
- True Positives (Malignant Correctly Detected): **{tp}**
- True Negatives (Benign Correctly Identified): **{tn}**
- False Positives (Benign Flagged as Cancer): **{fp}**
- False Negatives (Cancer Missed as Benign): **{fn}**
""")
            if fn == 0:
                st.success("✅ Zero False Negatives: All malignant cases in the test set were captured.")
            else:
                st.warning(f"⚠️ {fn} cancer case(s) were missed. Lower the threshold to improve sensitivity.")
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="ov-card">', unsafe_allow_html=True)
        st.subheader("ROC, PR & Calibration Curves")
        roc_img = Path("models/roc_curve.png")
        pr_img  = Path("models/pr_curve.png")
        cal_img = Path("models/calibration_curve.png")
        r1, r2, r3 = st.columns(3)
        with r1:
            if roc_img.exists():
                st.image(str(roc_img), use_container_width=True)
        with r2:
            if pr_img.exists():
                st.image(str(pr_img), use_container_width=True)
        with r3:
            if cal_img.exists():
                st.image(str(cal_img), use_container_width=True)
        if not roc_img.exists() and not pr_img.exists():
            st.info("Run training to generate evaluation curves.")
        st.markdown('</div>', unsafe_allow_html=True)

        res_file = Path("models/results.json")
        if res_file.exists():
            with open(res_file, "r", encoding="utf-8") as rf:
                res_data = json.load(rf)
            st.markdown('<div class="ov-card">', unsafe_allow_html=True)
            st.subheader("95% Bootstrap Confidence Intervals & 5-Fold Patient CV")
            ci_y = res_data.get("test_metrics_youden_ci95", {})
            if ci_y:
                ci_rows = [
                    {
                        "Metric": k.upper(),
                        "Test Value": f"{v['value']:.4f}",
                        "95% CI (Patient Bootstrap)": f"[{v['ci_low']:.4f}, {v['ci_high']:.4f}]",
                    }
                    for k, v in ci_y.items()
                ]
                st.dataframe(pd.DataFrame(ci_rows), use_container_width=True)
            cv_info = res_data.get("cross_validation", {})
            if cv_info.get("available"):
                st.info(
                    f"**5-Fold Patient CV (StratifiedGroupKFold):** "
                    f"Mean ROC-AUC = `{cv_info['mean_roc_auc']:.4f} ± {cv_info['std_roc_auc']:.4f}` · "
                    f"Mean Accuracy = `{cv_info['mean_accuracy']*100:.2f}% ± {cv_info['std_accuracy']*100:.2f}%`"
                )
            st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("⚠️ No evaluation metrics found. Run `python src/train.py` first.")


# -------------------------------------------------------------------------
# TRAINING ANALYTICS
# -------------------------------------------------------------------------
elif page == "Training Analytics":
    st.markdown('<div class="pg-title">Training Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="pg-desc">Loss and accuracy curves over training epochs.</div>', unsafe_allow_html=True)

    curves_f = Path("models/training_curves.png")
    hist_f   = Path("models/training_history.json")

    if not curves_f.exists() and not hist_f.exists():
        st.warning("⚠️ No training history yet. Run `python src/train.py` to train the model.")
    else:
        if curves_f.exists():
            st.markdown('<div class="ov-card">', unsafe_allow_html=True)
            st.subheader("Training vs Validation Curves")
            st.image(str(curves_f), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        if hist_f.exists():
            st.markdown('<div class="ov-card">', unsafe_allow_html=True)
            st.subheader("Epoch-by-Epoch History")
            with open(hist_f) as f:
                hist = json.load(f)
            df = pd.DataFrame(hist)
            df.index = df.index + 1
            df.index.name = "Epoch"
            st.dataframe(df.style.format("{:.4f}"), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)


# -------------------------------------------------------------------------
# DATASET EXPLORER
# -------------------------------------------------------------------------
elif page == "Dataset Explorer":
    st.markdown('<div class="pg-title">BreaKHis Dataset Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="pg-desc">Slide counts, subtype breakdown, and a visual gallery.</div>', unsafe_allow_html=True)

    if not Path("dataset").exists():
        st.warning("Dataset folder not found.")
    else:
        df_full, stats = scan_and_validate_dataset("dataset")

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total Slides", stats["valid_images"])
        d2.metric("Benign",       stats["benign"])
        d3.metric("Malignant",    stats["malignant"])
        d4.metric("Patients",     stats["unique_patients"])

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown('<div class="ov-card">', unsafe_allow_html=True)
            st.subheader("Class Distribution")
            st.bar_chart(df_full["class_name"].value_counts())
            st.markdown('</div>', unsafe_allow_html=True)
        with right:
            st.markdown('<div class="ov-card">', unsafe_allow_html=True)
            st.subheader("Subtype Distribution")
            st.bar_chart(df_full["subtype_name"].value_counts())
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="ov-card">', unsafe_allow_html=True)
        st.subheader("Slide Gallery")
        sub_filter = st.selectbox("Filter by subtype:", ["All"] + sorted(df_full["subtype_name"].unique().tolist()))
        filtered   = df_full if sub_filter == "All" else df_full[df_full["subtype_name"] == sub_filter]
        samples    = filtered.head(min(6, len(filtered)))
        if len(samples) > 0:
            cols = st.columns(len(samples))
            for i, (_, row) in enumerate(samples.iterrows()):
                with cols[i]:
                    st.image(row["file_path"],
                             caption=f"{row['subtype_name']}\n{row['filename'][-18:]}",
                             use_container_width=True)
        else:
            st.info("No slides match the selected filter.")
        st.markdown('</div>', unsafe_allow_html=True)


# -------------------------------------------------------------------------
# BACH GENERALIZATION
# -------------------------------------------------------------------------
elif page == "BACH Generalization":
    st.markdown('<div class="pg-title">Cross-Dataset Generalization</div>', unsafe_allow_html=True)
    st.markdown('<div class="pg-desc">External validation on the ICIAR 2018 BACH benchmark.</div>', unsafe_allow_html=True)

    bach = check_bach_availability()
    st.markdown('<div class="ov-card">', unsafe_allow_html=True)
    st.subheader("Domain Shift Analysis")
    st.markdown("""
Models trained on one hospital's slides often perform worse on data from a different lab.

- **Source domain**: BreaKHis (P&D Lab, Brazil, 100X magnification)
- **Target domain**: BACH (ICIAR 2018, European protocol)
- **Label mapping**: Normal + Benign → 0, In Situ + Invasive → 1
""")
    if not bach["available"]:
        st.info(f"ℹ️ {bach['instructions']}")
    else:
        st.success(f"✅ BACH dataset found: {bach['total_images']} images")
        if st.button("Run BACH Evaluation", type="primary"):
            with st.spinner("Evaluating on BACH..."):
                st.json(evaluate_bach_generalization())
    st.markdown('</div>', unsafe_allow_html=True)


# -------------------------------------------------------------------------
# ABOUT & ETHICS
# -------------------------------------------------------------------------
elif page == "About & Ethics":
    st.markdown('<div class="pg-title">About & Clinical Ethics</div>', unsafe_allow_html=True)
    st.markdown('<div class="pg-desc">Architecture details, dataset citation, and regulatory disclaimer.</div>', unsafe_allow_html=True)

    st.markdown('<div class="ov-card">', unsafe_allow_html=True)
    st.subheader("CNN Architecture (Scratch-Trained)")
    st.code("""Input (160 × 160 × 3)
  Stage 1 → 2× Conv2D(32)  + BN + ReLU + MaxPool + Drop(0.15)
  Stage 2 → 2× Conv2D(64)  + BN + ReLU + MaxPool + Drop(0.20)
  Stage 3 → 2× SepConv(128) + BN + ReLU + MaxPool + Drop(0.25)
  Stage 4 → SepConv(256) + BN + ReLU + GlobalAvgPool
  Head    → Dense(128) + BN + ReLU + Drop(0.40) + Dense(1, Sigmoid)

Init      : he_normal (random, no pretrained weights)
Loss      : Binary Cross-Entropy + Balanced Class Weights
Optimizer : Adam + ReduceLROnPlateau (val_loss)
Threshold : Youden's J (computed on validation set)""", language="text")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="ov-card">', unsafe_allow_html=True)
    st.subheader("Dataset Citation")
    st.markdown("""
Spanhol, F. A., Oliveira, L. S., Petitjean, C., & Heutte, L. (2016).
*A Dataset for Breast Cancer Histopathological Image Classification.*
IEEE Transactions on Biomedical Engineering, 63(7), 1455–1462.
""")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="ov-card">', unsafe_allow_html=True)
    st.subheader("⚠️ Regulatory & Ethical Scope")
    st.warning("""
**OncoVision AI is an academic research project.**

It is NOT an FDA-cleared or CE-marked medical device.
It must NOT be used for primary clinical diagnosis, cancer screening, or treatment decisions.
All histopathological findings require validation by board-certified pathologists.

This tool demonstrates deep learning concepts on a public benchmark dataset only.
""")
    st.markdown('</div>', unsafe_allow_html=True)


# footer
st.markdown("""<div class="foot">
<b>HistopathAI</b> · Breast Histopathology Research · BreaKHis 100X · Academic Use Only
</div>""", unsafe_allow_html=True)
