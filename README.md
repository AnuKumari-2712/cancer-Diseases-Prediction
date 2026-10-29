# 🔬 Breast Cancer Histopathology Image Classification Using Deep Learning (CNN)

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21.0-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.42.0-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Model](https://img.shields.io/badge/Weights-Scratch--Trained_(No_Pretrained)-purple.svg)

An end-to-end Deep Learning system designed to classify microscopic breast histopathology biopsy images into **Benign** (non-cancerous) and **Malignant** (cancerous) categories. Built with a custom multi-stage Convolutional Neural Network (CNN) trained strictly from scratch with random weight initialization (no pretrained transfer learning), patient-level leakage prevention, and deployed via an interactive Streamlit diagnostic web application.

---

> [!WARNING]
> **MEDICAL DISCLAIMER**: This application is strictly an educational and scientific demonstration. It is **NOT** a certified medical device and must **NEVER** be used as a substitute for professional clinical pathology diagnosis, screening, or treatment recommendations.

---

## 📑 Table of Contents
- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Dataset (BreaKHis Benchmark)](#-dataset-breakhis-benchmark)
- [CNN Architecture (Trained from Scratch)](#-cnn-architecture-trained-from-scratch)
- [Project Directory Structure](#-project-directory-structure)
- [Installation and Environment Setup](#-installation-and-environment-setup)
- [Dataset Download & Preprocessing](#-dataset-download--preprocessing)
- [Model Training](#-model-training)
- [Model Evaluation & Oncology Metrics](#-model-evaluation--oncology-metrics)
- [Interactive Streamlit Web Application](#-interactive-streamlit-web-application)
- [Automated Testing Suite](#-automated-testing-suite)
- [Limitations & Future Improvements](#-limitations--future-improvements)

---

## 🎯 Project Overview
Histopathological examination of biopsied breast tissue is the gold standard for clinical breast cancer diagnosis. Early and accurate detection significantly reduces mortality rates. This system implements an automated pipeline that:
1. Validates and ingests high-resolution microscopic tissue slides.
2. Segregates training, validation, and test data at the **patient level** to prevent cross-split data leakage.
3. Learns multi-scale cellular morphology directly from pixels using a custom CNN without borrowing weights from ImageNet models.
4. Provides full transparency into oncology false negatives, class confidence distributions, and borderline risk flags.

---

## ✨ Key Features
- **Zero Pretrained Weights**: Model is trained end-to-end using `he_normal` initialization to study real microscopic pattern convergence.
- **Strict Patient-Level Split**: Image slices belonging to the same patient/biopsy ID are isolated to avoid data leakage between training and testing.
- **Oncology Error Analysis**: Explicit tracking of False Negatives (malignant cases missed as benign) alongside standard Accuracy, Recall, and Precision.
- **Robust Image Preprocessing & Augmentation**: Random flips, rotations, zooms, and contrast jittering applied exclusively to training batches.
- **Production-Ready Inference Module**: Comprehensive exception handling rejecting corrupted, empty, non-image, and sub-resolution files.
- **Interactive Streamlit Web Dashboard**: Upload custom biopsy images, select benchmark test slides, adjust malignancy decision thresholds, and view live confidence meters.

---

## 🗂️ Dataset (BreaKHis Benchmark)
This project uses the official **BreaKHis (Breast Cancer Histopathological Database)** benchmark:
- **Reference**: Spanhol et al., *"A Dataset for Breast Cancer Histopathological Image Classification"*, IEEE TBME, 2016.
- **Microscopic Magnification**: 100X optical magnification.
- **Tissue Subtypes**:
  - **Benign**: Adenosis (A), Fibroadenoma (F), Phyllodes Tumor (PT), Tubular Adenoma (TA).
  - **Malignant**: Ductal Carcinoma (DC), Lobular Carcinoma (LC), Mucinous Carcinoma (MC), Papillary Carcinoma (PC).
- **Class Labeling**:
  - `0` → **Benign** (non-cancerous)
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

---

## 📁 Project Directory Structure
```
cancer-diseses/
│
├── dataset/                    # Real microscopic BreaKHis biopsy images
│   ├── benign/                 # Benign tissue slides (e.g. SOB_B_A-14-*.png)
│   └── malignant/              # Malignant tissue slides (e.g. SOB_M_DC-14-*.png)
│
├── notebooks/                  # Step-by-step Jupyter analysis notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
│
├── models/                     # Saved checkpoints, metrics, and figures
│   ├── cancer_cnn.keras        # Best checkpoint from training
│   ├── train_split.csv         # Patient-isolated training metadata
│   ├── val_split.csv           # Validation metadata
│   ├── test_split.csv          # Untouched test set metadata
│   ├── evaluation_metrics.json # Test metrics summary
│   ├── confusion_matrix.png    # Heatmap of test set performance
│   ├── training_curves.png     # Loss and accuracy vs. epochs
│   └── training_history.json   # Epoch-by-epoch loss and metrics
│
├── src/                        # Modular source code
│   ├── __init__.py
│   ├── download_dataset.py     # Automates BreaKHis benchmark download
│   ├── preprocess.py           # Preprocessing, data cleaning & patient splitting
│   ├── train.py                # Scratch CNN training and evaluation pipeline
│   └── predict.py              # Robust single-image inference engine
│
├── tests/                      # Automated unit and system test suite
│   ├── test_system.py          # 8 validation checks (valid, corrupt, large, leakage, etc.)
│   └── test_data/              # Artifacts for test suite
│
├── app.py                      # Interactive Streamlit Web Application
├── requirements.txt            # Python dependencies
├── README.md                   # Complete documentation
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

## 📥 Dataset Download & Preprocessing
To download and extract the real BreaKHis microscopic slides directly into `dataset/benign/` and `dataset/malignant/`:
```bash
python src/download_dataset.py
```
This script validates each image byte payload, ensures integrity with PIL, and organizes 771 authentic biopsy slides with their original clinical nomenclature.

---

## 🏋️ Model Training
To train the CNN from scratch with random weight initialization:
```bash
python src/train.py --epochs 12 --batch_size 16 --lr 0.0001
```
During training:
- `EarlyStopping` prevents overfitting when validation loss ceases to improve.
- `ModelCheckpoint` automatically saves the best performing weights to `models/cancer_cnn.keras`.
- `ReduceLROnPlateau` decays the learning rate when loss plateaus.
- Plots `models/training_curves.png` upon completion.

---

## 📊 Model Evaluation & Oncology Metrics
The best model checkpoint is evaluated on the independent held-out test set (split by patient ID):
- **Accuracy**: Overall fraction of correct classifications.
- **Recall / Sensitivity**: $\frac{\text{TP}}{\text{TP} + \text{FN}}$ — Critical in cancer diagnosis to avoid missing malignant cases.
- **Precision**: $\frac{\text{TP}}{\text{TP} + \text{FP}}$ — Reliability of a positive cancer prediction.
- **Specificity**: $\frac{\text{TN}}{\text{TN} + \text{FP}}$ — True negative rate for benign tissue.
- **F1-Score**: Harmonic mean of Precision and Recall.
- **Confusion Matrix**: Visualized as a 2x2 heatmap showing True Positives, True Negatives, False Positives, and False Negatives.

To run prediction on a single image via CLI:
```bash
python src/predict.py --image dataset/benign/SOB_B_A-14-22549AB-100-002.png
```

---

## 💻 Interactive Streamlit Web Application
Launch the web interface locally:
```bash
streamlit run app.py
```
Key Features:
1. **Interactive Diagnostic Predictor**: Drag-and-drop biopsy images or select sample slides.
2. **Threshold Slider**: Fine-tune the decision boundary (e.g. lower threshold to increase sensitivity).
3. **Probability Gauges**: Real-time meters for Malignancy vs. Benign probabilities.
4. **Model Performance Tab**: Live view of test accuracy, confusion matrix heatmap, and oncology false negatives breakdown.

---

## 🧪 Automated Testing Suite
Run the test suite covering all 8 validation checkpoints:
```bash
python -m unittest tests/test_system.py -v
```
Checks:
- Valid image prediction and confidence bounds
- Rejection of unsupported file formats (`.txt`, `.exe`, etc.)
- Graceful handling of corrupted/truncated images without crashing
- Rejection of 0-byte empty files
- Safe downsampling of ultra-large images
- Informative error on missing model files
- Deterministic reproducibility for identical inputs
- Proof of zero patient leakage across train and test splits

---

## ⚖️ Limitations & Clinical Considerations
1. **Academic Scope**: This model is trained on a subset of BreaKHis biopsy slides. It has not undergone clinical trials or FDA approval.
2. **Magnification Factor**: Designed and trained on 100X magnification; performance may vary on 40X or 400X slides.
3. **Artifact Sensitivity**: Microscopic slides with staining artifacts, blur, or air bubbles may yield anomalous predictions.
4. **False Negatives**: While minimized through class-weighted loss and threshold adjustment, automated systems must always be paired with expert pathologist review.

---

## 📄 License
This project is open-source under the MIT License. BreaKHis dataset usage is governed by the academic research terms set by the Vision, Robotics and Image Laboratory (VRI), Universidade Federal do Paraná (UFPR).

