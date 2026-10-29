"""
Breast Cancer Histopathology Classification System
Streamlit Web Application
"""

import os
import json
from pathlib import Path
from PIL import Image
import streamlit as st
import numpy as np

# Page configuration
st.set_page_config(
    page_title="Breast Cancer Image Classification | Deep Learning CNN",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3d59;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4b6584;
        margin-bottom: 1.5rem;
    }
    .disclaimer-box {
        background-color: #fff3cd;
        border-left: 5px solid #ffc107;
        padding: 14px 18px;
        border-radius: 4px;
        font-size: 0.95rem;
        color: #856404;
        margin-bottom: 1.5rem;
    }
    .result-card-malignant {
        background: linear-gradient(135deg, #ff4d4f 0%, #cf1322 100%);
        color: white;
        padding: 24px;
        border-radius: 12px;
        box-shadow: 0 4px 14px rgba(207, 19, 34, 0.25);
        margin-bottom: 1.2rem;
    }
    .result-card-benign {
        background: linear-gradient(135deg, #52c41a 0%, #237804 100%);
        color: white;
        padding: 24px;
        border-radius: 12px;
        box-shadow: 0 4px 14px rgba(35, 120, 4, 0.25);
        margin-bottom: 1.2rem;
    }
    .result-title {
        font-size: 1.8rem;
        font-weight: 700;
        margin-bottom: 6px;
    }
    .result-subtitle {
        font-size: 1.05rem;
        opacity: 0.95;
    }
    .metric-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# Lazy import prediction functions
@st.cache_resource
def get_prediction_engine():
    from src.predict import predict_cancer, ImageValidationError, ModelNotFoundError
    return predict_cancer, ImageValidationError, ModelNotFoundError


def main():
    st.markdown('<div class="main-header">🔬 Breast Cancer Histopathology Image Classification</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Deep Learning Convolutional Neural Network (CNN) Trained from Scratch (Random-Initialized Weights)</div>', unsafe_allow_html=True)

    # Medical Disclaimer Banner
    st.markdown("""
    <div class="disclaimer-box">
        <strong>⚠️ IMPORTANT MEDICAL DISCLAIMER:</strong> This AI system is strictly an academic, research, and educational demonstration. It is <strong>NOT</strong> certified for clinical diagnostic use, screening, or medical treatment decisions. All microscopic histopathological evaluations must be performed by certified clinical pathologists and medical specialists.
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration & Info")
        st.info("**Dataset**: BreaKHis Breast Cancer Histopathology Benchmark\n\n**Classes**: Benign vs. Malignant\n\n**Weights**: Pure Scratch CNN (No Pretrained VGG/ResNet)")

        st.markdown("---")
        st.subheader("Decision Boundary")
        threshold = st.slider(
            "Malignancy Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Threshold above which an image is classified as Malignant. Lower thresholds prioritize sensitivity (reducing false negatives)."
        )

        st.markdown("---")
        st.subheader("Model Artifact")
        model_path = "models/cancer_cnn.keras"
        if Path(model_path).exists():
            size_mb = Path(model_path).stat().st_size / (1024 * 1024)
            st.success(f"✅ Model Loaded\n\nPath: `{model_path}`\n\nSize: {size_mb:.2f} MB")
        else:
            st.warning("⚠️ Trained model `models/cancer_cnn.keras` not found yet. Train model or download weights.")

    # Main Tabs
    tab1, tab2, tab3 = st.tabs(["🔬 Image Diagnostic Classifier", "📊 Test Evaluation Metrics", "📖 Methodology & Architecture"])

    with tab1:
        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.subheader("1. Upload Histopathology Slide")
            upload_mode = st.radio(
                "Choose Input Source:",
                ["Upload Image File", "Select Benchmark Sample Slide"],
                horizontal=True
            )

            selected_image = None
            image_source_label = ""

            if upload_mode == "Upload Image File":
                uploaded_file = st.file_uploader(
                    "Upload microscopic breast tissue image (PNG, JPG, TIFF, BMP)",
                    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                    help="Histopathology microscopic biopsy image"
                )
                if uploaded_file is not None:
                    selected_image = uploaded_file
                    image_source_label = uploaded_file.name

            else:
                # Search for sample images in dataset directory
                sample_files = []
                for p in ["dataset/benign", "dataset/malignant", "dataset/test/benign", "dataset/test/malignant"]:
                    if Path(p).exists():
                        sample_files.extend(list(Path(p).glob("*.png")) + list(Path(p).glob("*.jpg")))
                
                if sample_files:
                    sample_options = {f"{f.parent.name.upper()}: {f.name}": str(f) for f in sample_files[:20]}
                    chosen_key = st.selectbox("Select a benchmark sample:", list(sample_options.keys()))
                    selected_image = sample_options[chosen_key]
                    image_source_label = chosen_key
                else:
                    st.info("No sample images detected in dataset folder yet.")

            if selected_image:
                st.markdown("**Image Preview:**")
                try:
                    preview_img = Image.open(selected_image)
                    st.image(preview_img, use_container_width=True, caption=f"Selected: {image_source_label} ({preview_img.size[0]}x{preview_img.size[1]}, {preview_img.mode})")
                except Exception as e:
                    st.error(f"Cannot display image preview: {e}")

        with col2:
            st.subheader("2. Diagnostic Classification Result")
            if selected_image is None:
                st.info("👈 Please upload or select a histopathology image from the left panel.")
            else:
                predict_btn = st.button("🚀 Run CNN Diagnostic Inference", type="primary", use_container_width=True)
                
                if predict_btn:
                    predict_cancer, ImageValidationError, ModelNotFoundError = get_prediction_engine()
                    with st.spinner("Analyzing microscopic tissue patterns..."):
                        try:
                            result = predict_cancer(
                                image_input=selected_image,
                                model_path=model_path,
                                threshold=threshold
                            )

                            is_malignant = result["is_malignant"]
                            pred_class = result["prediction"]
                            confidence_pct = result["confidence_percentage"]
                            mal_prob = result["malignant_probability"]
                            ben_prob = result["benign_probability"]

                            # Result Banner Card
                            if is_malignant:
                                st.markdown(f"""
                                <div class="result-card-malignant">
                                    <div class="result-title">🚨 {pred_class.upper()} TISSUE DETECTED</div>
                                    <div class="result-subtitle">Model Confidence: <strong>{confidence_pct}</strong> | Threshold: {threshold}</div>
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                st.markdown(f"""
                                <div class="result-card-benign">
                                    <div class="result-title">✅ {pred_class.upper()} TISSUE CLASSIFIED</div>
                                    <div class="result-subtitle">Model Confidence: <strong>{confidence_pct}</strong> | Threshold: {threshold}</div>
                                </div>
                                """, unsafe_allow_html=True)

                            # Probability Breakdown
                            st.markdown("#### Probability Distribution")
                            c_mal, c_ben = st.columns(2)
                            with c_mal:
                                st.metric("Malignant Probability", f"{mal_prob * 100:.2f}%")
                                st.progress(mal_prob)
                            with c_ben:
                                st.metric("Benign Probability", f"{ben_prob * 100:.2f}%")
                                st.progress(ben_prob)

                            st.markdown("---")
                            st.markdown("#### 🔍 Clinical Risk Interpretation")
                            st.write(f"**Risk Category**: {result['risk_level']}")
                            st.write(f"**Source Dimensions**: {result['original_dimensions']} ({result['format']})")
                            st.write(f"**Architecture**: {result['model_architecture']}")

                            if 0.35 <= mal_prob <= 0.65:
                                st.warning("⚠️ **Borderline Assessment**: This prediction is near the decision threshold. In histopathology, borderline tissue requires immunohistochemistry (IHC) or secondary biopsy verification.")

                        except ImageValidationError as ive:
                            st.error(f"❌ **Image Validation Error**: {str(ive)}")
                        except ModelNotFoundError as mnfe:
                            st.error(f"❌ **Model Error**: {str(mnfe)}")
                        except Exception as e:
                            st.error(f"❌ **Inference Failed**: {str(e)}")

    with tab2:
        st.subheader("📊 Independent Test Set Evaluation")
        metrics_file = Path("models/evaluation_metrics.json")
        cm_file = Path("models/confusion_matrix.png")
        curves_file = Path("models/training_curves.png")

        if metrics_file.exists():
            with open(metrics_file, "r") as f:
                metrics = json.load(f)

            st.markdown(f"**Independent Test Set Samples Evaluated**: `{metrics.get('test_samples', 'N/A')}`")

            # Metrics Row
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Overall Accuracy", f"{metrics.get('accuracy', 0)*100:.2f}%")
            m2.metric("Precision", f"{metrics.get('precision', 0)*100:.2f}%")
            m3.metric("Recall (Sensitivity)", f"{metrics.get('recall_sensitivity', 0)*100:.2f}%")
            m4.metric("Specificity", f"{metrics.get('specificity', 0)*100:.2f}%")
            m5.metric("F1-Score", f"{metrics.get('f1_score', 0):.4f}")

            st.markdown("---")
            # Oncology False Negatives Callout
            fn = metrics.get("false_negatives_malignant_missed", 0)
            fp = metrics.get("false_positives", 0)
            tp = metrics.get("true_positives_malignant", 0)
            tn = metrics.get("true_negatives_benign", 0)

            c_matrix_col, c_analysis_col = st.columns([1, 1], gap="large")
            with c_matrix_col:
                st.markdown("#### Test Set Confusion Matrix")
                if cm_file.exists():
                    st.image(str(cm_file), use_container_width=True)
                else:
                    st.write(f"TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}")

            with c_analysis_col:
                st.markdown("#### 🚨 Oncology Error Analysis")
                st.markdown(f"""
                - **True Positives (Malignant Correctly Detected)**: `{tp}`
                - **True Negatives (Benign Correctly Identified)**: `{tn}`
                - **False Positives (Benign Flagged as Cancer)**: `{fp}`
                - **False Negatives (Cancer Missed as Benign)**: `{fn}`
                """)
                if fn > 0:
                    st.error(f"⚠️ **False Negatives ({fn})**: In clinical breast oncology, false negatives are critical because a patient with an active carcinoma might be discharged without timely therapy. Minimizing FN is a primary research objective.")
                else:
                    st.success("✅ **Zero False Negatives**: All malignant cases in the test set were captured.")

            if curves_file.exists():
                st.markdown("---")
                st.markdown("#### Training & Validation History Curves")
                st.image(str(curves_file), use_container_width=True)

        else:
            st.info("ℹ️ Test evaluation metrics will be displayed here once training is completed via `python src/train.py`.")

    with tab3:
        st.subheader("📖 Dataset & Model Architecture")
        st.markdown("""
        ### BreaKHis Benchmark Dataset
        The **Breast Cancer Histopathological Image Classification (BreaKHis)** dataset consists of microscopic biopsy images collected at the P&D Laboratory, Brazil.
        
        - **Tissue Types**:
          - **Benign**: Adenosis, Fibroadenoma, Phyllodes Tumor, Tubular Adenoma.
          - **Malignant**: Ductal Carcinoma, Lobular Carcinoma, Mucinous Carcinoma, Papillary Carcinoma.
        - **Magnifications**: 40X, 100X, 200X, 400X.
        - **Strict Patient-Level Split**: Image splitting is performed at the patient/biopsy ID level to ensure that slices from the same tumor slide never appear in both training and test sets (preventing data leakage).

        ### CNN Architecture (Trained Purely from Scratch)
        Unlike standard transfer learning approaches, this CNN model is initialized with random weights (`he_normal`) and trained end-to-end:
        - **Stage 1 (Texture & Edges)**: 2x `Conv2D(32, 3x3)` + `BatchNorm` + `ReLU` + `MaxPool(2x2)` + `Dropout(0.20)`
        - **Stage 2 (Cell Morphology)**: 2x `Conv2D(64, 3x3)` + `BatchNorm` + `ReLU` + `MaxPool(2x2)` + `Dropout(0.25)`
        - **Stage 3 (Tissue Patterns)**: `Conv2D(128, 3x3)` + `BatchNorm` + `ReLU` + `MaxPool(2x2)` + `Dropout(0.30)`
        - **Stage 4 (Deep Feature Maps)**: `Conv2D(256, 3x3)` + `BatchNorm` + `ReLU` + `GlobalAveragePooling2D`
        - **Classifier Head**: `Dense(128)` + `BatchNorm` + `ReLU` + `Dropout(0.40)` + `Dense(1, Sigmoid)`
        """)


if __name__ == "__main__":
    main()

