# 🔬 OncoVision AI — Breast Cancer Histopathology Image Classification (CNN)

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.42.0-red.svg)
![Grad--CAM](https://img.shields.io/badge/Explainable_AI-Grad--CAM-purple.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Model](https://img.shields.io/badge/Weights-Scratch--Trained_(No_Pretrained)-blueviolet.svg)

An enterprise-grade Deep Learning research system designed to classify microscopic breast histopathology biopsy images into **Benign** (non-cancerous) and **Malignant** (cancerous) categories. Built with a custom multi-stage Convolutional Neural Network (CNN) trained strictly from scratch with random weight initialization (no pretrained transfer learning), patient-level leakage prevention, integrated **Grad-CAM (Explainable AI)**, and deployed via a modern medical SaaS research dashboard with persistent **Light & Dark themes**.

---

> [!WARNING]
> **SCIENTIFIC & EDUCATIONAL MEDICAL DISCLAIMER**: This application is strictly an academic demonstration and research system. It is **NOT** a certified medical device and must **NEVER** be used as a substitute for professional clinical pathology diagnosis, screening, or treatment recommendations. All diagnoses must be validated by certified clinical pathologists.

---

## 📑 Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Dataset (BreaKHis Benchmark)](#-dataset-breakhis-benchmark)
- [CNN Architecture (Trained from Scratch)](#-cnn-architecture-trained-from-scratch)
- [Explainable AI (Grad-CAM)](#-explainable-ai-grad-cam)
- [Project Directory Structure](#-project-directory-structure)
- [Installation and Environment Setup](#-installation-and-environment-setup)
- [Dataset Preprocessing & Integrity](#-dataset-preprocessing--integrity)
- [Model Training & Experiments](#-model-training--experiments)
- [Independent Test Evaluation & Oncology Metrics](#-independent-test-evaluation--oncology-metrics)
- [Interactive Streamlit Web Dashboard](#-interactive-streamlit-web-dashboard)
- [Automated Testing Suite](#-automated-testing-suite)
- [Interview & Viva Defense Guide](#-interview--viva-defense-guide)
- [Limitations & Clinical Considerations](#-limitations--clinical-considerations)
- [Citations & License](#-citations--license)

---

## 🎯 Project Overview
Histopathological examination of biopsied breast tissue is the clinical gold standard for breast cancer diagnosis. This system implements an end-to-end automated research workflow:
1. Ingests high-resolution microscopic tissue slides across authentic clinical subtypes.
2. Segregates training, validation, and testing at the **patient level** across 82 unique biopsy cases to eliminate cross-split data leakage.
3. Learns multi-scale cellular morphology directly from raw pixels using a custom CNN without borrowing weights from ImageNet models.
4. Generates **Grad-CAM visual saliency heatmaps** highlighting cellular regions that influence model decisions.
5. Provides an enterprise **Light Mode / Dark Mode** web platform with real-time confidence scores and decision threshold calibration.

---

## ✨ Key Features
- **Zero Pretrained Weights**: Model is trained end-to-end using `he_normal` initialization to study real microscopic pattern convergence without natural image bias.
- **Strict Patient-Level Split**: Multiple slide cuts from the same biopsy ID are isolated together, guaranteeing zero patient overlap between training and testing.
- **Explainable AI (Grad-CAM)**: Real-time gradient-weighted class activation mapping superimposed over high-resolution tissue slides.
- **Subtype Metadata Parsing**: Automatic extraction of histological subtypes (Adenosis, Fibroadenoma, Ductal Carcinoma, Lobular Carcinoma, etc.).
- **Balanced Loss Weighting**: Class-weighted optimization counteracting clinical biopsy distribution skew.
- **Independent BACH Evaluation**: Module evaluating cross-center generalization on the ICIAR 2018 benchmark.
- **Enterprise Medical UI**: Streamlit research dashboard with persistent Light/Dark themes, interactive charts, and slide previews.

---

## 🗂️ Dataset (BreaKHis Benchmark)
This project utilizes the official **BreaKHis (Breast Cancer Histopathological Database)** benchmark:
- **Reference**: Spanhol, F. A., et al., *"A Dataset for Breast Cancer Histopathological Image Classification"*, IEEE TBME, 2016.
- **Microscopic Magnification**: 100X optical magnification.
- **Biopsy Types**: Core needle biopsies (CNB) and surgical open biopsies (SOB).
- **Tissue Subtypes**:
  - **Benign (234 slides)**: Adenosis (A), Fibroadenoma (F), Phyllodes Tumor (PT), Tubular Adenoma (TA).
  - **Malignant (537 slides)**: Ductal Carcinoma (DC), Lobular Carcinoma (LC), Mucinous Carcinoma (MC), Papillary Carcinoma (PC).
- **Class Labeling**:
  - `0` → **Benign** (non-cancerous tissue)
  - `1` → **Malignant** (carcinomatous tissue)

---

## 🧠 CNN Architecture (Trained from Scratch)
```
Input Layer (224 × 224 × 3)
│
├── [Stage 1] 2x Conv2D (32 filters, 3x3, same) + BatchNorm + ReLU
│             MaxPooling2D (2x2) + Dropout (0.20)
│
├── [Stage 2] 2x Conv2D (64 filters, 3x3, same) + BatchNorm + ReLU
│             MaxPooling2D (2x2) + Dropout (0.25)
│
├── [Stage 3] Conv2D (128 filters, 3x3, same) + BatchNorm + ReLU
│             MaxPooling2D (2x2) + Dropout (0.30)
│
├── [Stage 4] Conv2D (256 filters, 3x3, same) + BatchNorm + ReLU
│             GlobalAveragePooling2D
│
└── [Classifier Head]
              Dense (128 units, he_normal) + BatchNorm + ReLU
              Dropout (0.40)
              Dense (1 unit, Sigmoid) → P(Malignant)
```
- **Total Parameters**: 470,433 (~1.79 MB)
- **Weight Initialization**: `he_normal`
- **Loss Function**: Binary Cross-Entropy with balanced class weights
- **Optimizer**: Adam (`lr=1e-4`, decay via `ReduceLROnPlateau`)

---

## 🔍 Explainable AI (Grad-CAM)
Grad-CAM (Gradient-weighted Class Activation Mapping) computes the gradient of the predicted score with respect to the feature map activations of the final convolutional layer (`conv4_1`):

$$\alpha_k = \frac{1}{Z} \sum_{i} \sum_{j} \frac{\partial y}{\partial A^k_{ij}}$$

$$L_{\text{Grad-CAM}} = \text{ReLU}\left( \sum_{k} \alpha_k A^k \right)$$

- **Warm Regions (Red / Yellow)**: Highlight cellular density anomalies, hyperchromatic nuclei, or disorganized architectural clusters.
- **Cool Regions (Blue / Cyan)**: Represent stromal collagen or non-contributory background tissue.
- **Scientific Labeling**: Labeled strictly as model attribution explanations, not proof of clinical biological causation.

---

## 📁 Project Directory Structure
```
cancer-diseses/
│
├── dataset/                    # Real microscopic BreaKHis biopsy images
│   ├── benign/                 # 234 authentic Benign slides
│   └── malignant/              # 537 authentic Malignant slides
│
├── models/                     # Trained weights, split manifests, and metrics
│   ├── cancer_cnn.keras        # Best checkpoint from training
│   ├── train_split.csv         # 515 patient-isolated training records
│   ├── val_split.csv           # 113 validation records
│   ├── test_split.csv          # 143 untouched test records
│   ├── evaluation_metrics.json # Test metrics summary
│   ├── confusion_matrix.png    # Test set confusion matrix
│   ├── roc_curve.png           # Receiver Operating Characteristic curve
│   ├── pr_curve.png            # Precision-Recall curve
│   └── training_curves.png     # Loss and accuracy vs. epochs
│
├── notebooks/                  # Reproducible Jupyter analysis notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
│
├── src/                        # Modular source code
│   ├── __init__.py
│   ├── preprocess.py           # Preprocessing, clinical metadata, SHA-256 hashes
│   ├── train.py                # Scratch CNN training, architectures & curves
│   ├── predict.py              # Inference engine with Grad-CAM integration
│   ├── gradcam.py              # Explainable AI heatmap generator
│   ├── download_dataset.py     # BreaKHis benchmark automated downloader
│   └── bach_generalization.py  # Independent BACH ICIAR 2018 evaluation
│
├── tests/                      # Automated unit and system test suite
│   └── test_system.py          # 10 clinical AI validation checks
│
├── app.py                      # Enterprise Streamlit SaaS research dashboard
├── requirements.txt            # Python dependencies
├── .env.example                # Environment configuration template
├── README.md                   # Complete system documentation
└── .gitignore                  # Git exclusions
```

---

## 🚀 Installation and Environment Setup

### 1. Clone the repository
```bash
git clone https://github.com/your-username/Cancer-Image-Classification.git
cd Cancer-Image-Classification
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# On Windows:
.\venv\Scripts\activate

# On Linux / macOS:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## 📥 Dataset Preprocessing & Integrity
To scan the dataset, detect duplicates via SHA-256, parse clinical subtypes, and verify image integrity:
```bash
python -c "from src.preprocess import scan_and_validate_dataset; df, stats = scan_and_validate_dataset('dataset'); print(stats)"
```

---

## 🏋️ Model Training & Experiments
To train the CNN from scratch with balanced class weighting:
```bash
python src/train.py --epochs 12 --batch_size 16 --arch multistage --lr 0.0001
```
Supported architecture flags (`--arch`):
- `multistage`: 4-stage ConvNet with Batch Normalization and Global Average Pooling (Primary).
- `baseline`: 3-stage standard ConvNet.
- `residual`: Scratch Residual ConvNet with skip connections (no pretrained weights).

---

## 📊 Independent Test Evaluation & Oncology Metrics
The best model checkpoint is evaluated on the independent held-out test set (split by patient ID):
- **Accuracy**: Overall fraction of correct classifications.
- **Recall / Sensitivity**: $\frac{\text{TP}}{\text{TP} + \text{FN}}$ — Critical in cancer diagnosis to avoid missing malignant cases.
- **Precision**: $\frac{\text{TP}}{\text{TP} + \text{FP}}$ — Reliability of a positive cancer prediction.
- **Specificity**: $\frac{\text{TN}}{\text{TN} + \text{FP}}$ — True negative rate for benign tissue.
- **ROC-AUC**: Discriminative capability across varying classification thresholds.

To run prediction on a single image via CLI with Grad-CAM:
```bash
python src/predict.py --image dataset/benign/SOB_B_A-14-22549AB-100-002.png --gradcam
```

---

## 💻 Interactive Streamlit Web Dashboard
Launch the enterprise research platform locally:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

### Dedicated Research Modules:
1. **🏠 Overview**: Executive KPI cards, dataset stats, and research highlights.
2. **🔬 Image Analysis**: Drag-and-drop biopsy slide upload, benchmark slide selector, live CNN inference, and dual probability meters.
3. **🧠 Explainable AI (Grad-CAM)**: Side-by-side original biopsy, activation heatmap, and blended tissue overlay with clinical interpretation disclaimers.
4. **📊 Model Performance**: Confusion matrix, ROC curve, Precision-Recall curve, and oncology False-Negative analysis.
5. **📈 Training Analytics**: Loss, accuracy, and learning rate curves across training epochs.
6. **🗃️ Dataset Explorer**: Class distribution, patient statistics, magnification filters, and slide gallery.
7. **🌐 BACH Generalization**: External ICIAR benchmark transferability report.
8. **ℹ️ About & Clinical Ethics**: Scratch CNN architecture specifications and regulatory medical disclaimer.

---

## 🧪 Automated Testing Suite
Run the 10 automated test cases verifying robustness, data leakage, and Grad-CAM:
```bash
python -m unittest tests/test_system.py -v
```
All 10 tests verify:
- Valid image prediction and probability bounds
- Non-image text file rejection
- Corrupt image handling without crash
- 0-byte file handling
- Large image downsampling (1500x1500+)
- Missing model file handling
- Deterministic reproducibility
- Zero patient leakage across splits
- Grad-CAM heatmap generation and overlay dimension consistency
- BreaKHis clinical metadata parsing

---

## 🎙️ Interview & Viva Defense Guide

### Q1: Why train a CNN from scratch rather than using transfer learning (ResNet50 / VGG16)?
> **Answer**: Pretrained models are trained on ImageNet, which contains everyday macro-objects (dogs, cars, objects). Histopathology features fundamentally different statistical distributions: cellular chromatin density, nuclear-to-cytoplasmic ratios, and gland architecture. Training from scratch with random `he_normal` initialization allows us to analyze how convolutional kernels discover microscopic cellular patterns from raw pixels without ImageNet bias.

### Q2: How did you prevent data leakage during dataset splitting?
> **Answer**: In histopathology, multiple microscopic slices are cut from the same biopsy tissue block. If random image-level splitting is used, slices from the same patient land in both training and test sets, causing the model to memorize patient-specific staining shades rather than true malignancy features. We parsed each biopsy's patient ID from the BreaKHis filename (e.g. `SOB_B_A-14-22549AB`) and performed a patient-level split across 82 unique patients. The intersection of patient IDs between training and testing is exactly zero.

### Q3: Why are False Negatives far more critical than False Positives in oncology?
> **Answer**: A False Negative means a patient with invasive carcinoma is told they are healthy, delaying chemotherapy or surgery with potentially fatal consequences. A False Positive simply results in a follow-up immunohistochemistry (IHC) stain or secondary pathologist review. Automated cancer systems prioritize high sensitivity and provide threshold adjustment to control this trade-off.

---

## ⚖️ Limitations & Clinical Considerations
1. **Academic Scope**: This system has not undergone clinical trials or FDA 510(k) / CE-IVD clearance.
2. **Magnification Factor**: Designed and trained on 100X magnification; whole-slide imaging (WSI) systems operate across 40X-400X.
3. **Staining Variations**: Biopsy slides from different pathology centers use different hematoxylin and eosin (H&E) staining protocols, which can introduce domain shift.

---

## 📄 Citations & License
This project is open-source under the MIT License. BreaKHis dataset usage is governed by the academic research terms of the Vision, Robotics and Image Laboratory (VRI), Universidade Federal do Paraná (UFPR).
