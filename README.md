# HistopathAI — Breast Histopathology Image Classification & Full-Stack Research Platform

A production-style **AI/ML + Full-Stack (MERN + FastAPI)** research application for binary classification (`Benign` vs `Malignant`) of breast cancer histopathology slides from the **BreaKHis** benchmark dataset, featuring a **scratch-trained Convolutional Neural Network**, **Grad-CAM explainability**, **patient-isolated validation**, and a **React + Node.js + MongoDB** web platform alongside the original **Streamlit** research dashboard.

> **Disclaimer:** HistopathAI is an academic deep learning research demonstration system. It is **not** an FDA-cleared or CE-marked medical device and must never be used for primary clinical diagnosis, screening, or treatment decisions.

---

## System Architecture

```text
React + Vite + Tailwind Frontend (frontend/)
        │
        ▼ (REST + JWT Auth)
Node.js + Express Backend (backend/) ──── MongoDB (Users & Prediction Metadata)
        │
        ▼ (HTTP Multipart Inference)
Python FastAPI ML Service (ml_service/)
        │
        ▼
ImprovedHistoCNN_v2_Scratch (160×160 RGB, Grad-CAM, Youden's J Threshold)

Existing Research Dashboard (preserved):
Streamlit App (app.py) ──► src/ (train.py, predict.py, gradcam.py, preprocess.py, analytics.py)
```

---

## Key Features

### Deep Learning & ML (`src/`, `ml_service/`)
- **From-Scratch CNN (`ImprovedHistoCNN_v2_Scratch`)**: Randomly initialized (`he_normal`), zero pretrained weights, `Conv2D` + `SeparableConv2D` + `BatchNormalization` + `GlobalAveragePooling2D` + `Dense`.
- **Zero Patient-Level Data Leakage**: `src/preprocess.py` parses BreaKHis patient IDs (`771` slides across `82` patients) and splits strictly at patient level (`Train=515`, `Val=113`, `Test=143`), plus SHA-256 duplicate detection and image integrity checks.
- **Class Imbalance Mitigation**: Balanced class weights (`Benign=1.728`, `Malignant=0.704`) + Youden's J optimal threshold (`0.800` on validation set) improving held-out test specificity from `0.00%` to `63.49%` (`Accuracy: 72.73%`, `Sensitivity: 80.00%`, `ROC-AUC: 0.7687`).
- **Threshold & Confidence Analysis**: Precision, Recall, Specificity, and F1 sweep across thresholds `[0.10–0.90]` with explicit uncalibrated sigmoid score notes.
- **Grad-CAM Explainability**: Spatial gradient attribution (`src/gradcam.py`) returning original slide, heatmap, and blended overlay.
- **Experiment Tracking & External Generalization**: Tracks scratch architectures (`Baseline_ConvNet_Scratch`, `MultiStage_Histopathology_CNN`, `Residual_ConvNet_Scratch`, `ImprovedHistoCNN_v2_Scratch`) in `models/experiments.json` and preserves separated BACH evaluation (`src/bach_generalization.py`).

### Full-Stack MERN + FastAPI (`frontend/`, `backend/`, `ml_service/`)
- **FastAPI ML Service**: `/health`, `/model-info`, `/analytics`, `/predict`, `/gradcam` with Swagger UI (`/docs`), file extension/size/corruption validation, and startup model caching.
- **Node.js + Express + MongoDB**: JWT authentication (`POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/profile`), private disk storage for uploaded slides and Grad-CAM artifacts (never stored inside MongoDB or exposed publicly), owner-only prediction history (`/api/predictions`, `/api/predictions/history`, `/api/predictions/:id`, `DELETE /api/predictions/:id`), and dashboard stats (`/api/dashboard/stats`).
- **React + Vite + Tailwind CSS**: Light & Dark mode, responsive sidebar, Recharts analytics, PDF report download (`jsPDF`), and pages for Landing, Login, Signup, Dashboard, Image Analysis (file upload + dataset samples), Prediction Results, Grad-CAM, Compare Slides, Prediction History, Model Performance, and User Profile.

---

## Local Setup & Running

### 1. Python Environment (ML Core, FastAPI & Streamlit)
```bash
pip install -r requirements.txt
```

Run the **FastAPI ML Service** (port `8000`, Swagger UI at `http://localhost:8000/docs`):
```bash
uvicorn ml_service.main:app --host 0.0.0.0 --port 8000
```

Run the **Streamlit Research Dashboard** (port `8501`):
```bash
python -m streamlit run app.py
```

### 2. Node.js + Express Backend (port `5000`)
```bash
cd backend
cp .env.example .env   # Configure MONGO_URI, JWT_SECRET, ML_SERVICE_URL, CLIENT_URL
npm install
npm start
```

### 3. React + Vite Frontend (port `5173`)
```bash
cd frontend
cp .env.example .env   # Configure VITE_API_URL=http://localhost:5000/api
npm install
npm run dev
```

---

## Automated Testing

1. **Existing ML/DL Unit Tests (10 tests — validation, missing model, determinism, patient-level leakage, Grad-CAM)**:
   ```bash
   python -m unittest tests/test_system.py -v
   ```
2. **FastAPI ML Service Tests (9 tests — `/health`, `/model-info`, `/analytics`, `/predict`, `/gradcam`, validation & 503)**:
   ```bash
   python -m pytest tests/test_fastapi.py -v
   ```
3. **Node.js + MongoDB + Auth + Ownership Tests (4 tests)**:
   ```bash
   cd backend
   npm test
   ```
4. **React Production Build Check**:
   ```bash
   cd frontend
   npm run build
   ```

---

## Deployment Guide

| Service | Platform | Root Directory | Key Environment Variables |
|---|---|---|---|
| **Frontend** | Vercel | `frontend` | `VITE_API_URL=https://<node-backend>.onrender.com/api` |
| **Node.js API** | Render | `backend` | `PORT`, `MONGO_URI`, `JWT_SECRET`, `ML_SERVICE_URL`, `CLIENT_URL` |
| **FastAPI ML** | Render (Python) | `.` (repo root) | `MODEL_PATH=models/cancer_cnn.keras`, `ALLOWED_ORIGINS` |
| **Database** | MongoDB Atlas | — | Connection string in `MONGO_URI` |

---

## Dataset Citation
Spanhol, F. A., Oliveira, L. S., Petitjean, C., & Heutte, L. (2016). *A Dataset for Breast Cancer Histopathological Image Classification.* IEEE Transactions on Biomedical Engineering, 63(7), 1455–1462.
