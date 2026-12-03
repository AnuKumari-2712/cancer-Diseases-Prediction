# HistopathAI — Breast Histopathology Image Classification

HistopathAI is a full-stack deep learning research application for binary classification (`Benign` vs `Malignant`) of breast cancer histopathology slides from the **BreaKHis** benchmark dataset. It combines a scratch-trained Keras CNN (`ImprovedHistoCNN_v2_Scratch`), Grad-CAM explainability, patient-isolated evaluation, a FastAPI ML microservice, a Node.js/Express/MongoDB backend, a React/Vite/Tailwind web UI, and a Streamlit research dashboard.

> **Live Demo:** `<ADD_VERCEL_LIVE_URL_HERE>`
> **Disclaimer:** HistopathAI is an academic research demonstration system. It is not an FDA-cleared or CE-marked medical device and must never be used for primary clinical diagnosis, screening, or treatment decisions.

---

## Architecture Overview

See [docs/architecture.md](docs/architecture.md) for service-by-service design rationale.

```text
React + Vite + Tailwind Frontend (frontend/)
        │  REST + JWT Auth
        ▼
Node.js + Express Backend (backend/) ──── MongoDB (Users & Prediction Metadata)
        │  HTTP Multipart Inference
        ▼
Python FastAPI ML Service (ml_service/)
        │
        ▼
ImprovedHistoCNN_v2_Scratch (models/cancer_cnn.keras, Grad-CAM, Validation Threshold)

Standalone Research Dashboard:
Streamlit App (app.py) ──► src/ (preprocess.py, train.py, predict.py, gradcam.py, evaluate.py, analytics.py)
```

---

## Real Evaluation Results (`models/results.json`)

All metrics below are computed on `143` held-out test slides across `13` independent patients (`models/test_split.csv`). Decision thresholds were selected **strictly on the validation split** (`113` slides, `12` patients). Confidence intervals are `95%` patient-level bootstrap CIs (`1000` resamples).

### Held-Out Test Set Metrics (100X Magnification)

| Metric | Validation-Selected Sensitivity >= 0.90 (`threshold = 0.7065`) | Validation Youden's J (`threshold = 0.8580`) |
|---|---|---|
| **Accuracy** | `0.7762` (`[0.5734, 0.9504]`) | `0.7203` (`[0.5236, 0.8782]`) |
| **Sensitivity (Recall)** | `0.8875` (`[0.6812, 1.0000]`) | `0.7500` (`[0.4677, 0.9243]`) |
| **Specificity** | `0.6349` (`[0.1830, 1.0000]`) | `0.6825` (`[0.3461, 1.0000]`) |
| **Precision** | `0.7553` (`[0.4389, 1.0000]`) | `0.7500` (`[0.4189, 1.0000]`) |
| **F1-Score** | `0.8161` (`[0.5612, 0.9612]`) | `0.7500` (`[0.4831, 0.9066]`) |
| **ROC-AUC** | `0.7700` (`[0.5624, 1.0000]`) | `0.7700` (`[0.5624, 1.0000]`) |
| **PR-AUC** | `0.7315` (`[0.4161, 1.0000]`) | `0.7315` (`[0.4161, 1.0000]`) |

- **Per-Magnification Breakdown**: The local dataset contains `100X` slides only (`143` test samples); `40X`, `200X`, and `400X` are reported as `0` samples in `models/results.json`.
- **Diagnostic Curves**: Saved in `models/confusion_matrix.png`, `models/roc_curve.png`, `models/pr_curve.png`, and `models/calibration_curve.png`.
- **Patient-Level Split Verification**: Enforced via `assert len(overlap) == 0` in `src/preprocess.py` (`split_dataset`) and `src/evaluate.py` (`build_patient_cv_folds`), and verified by `tests/test_system.py::test_08_dataset_split_no_leakage` and `tests/test_evaluation.py::test_five_fold_patient_cv_zero_overlap`.

---

## Model Card

- **Intended Use**: Academic ML/DL and full-stack engineering demonstration for breast histopathology classification and Grad-CAM visualization. Not for clinical use.
- **Data**: BreaKHis `100X` H&E-stained slides (`771` valid images across `82` patients; `234` benign, `537` malignant; `0` SHA-256 duplicates).
- **Architecture**: `ImprovedHistoCNN_v2_Scratch` (`160x160` RGB, `Conv2D` + `SeparableConv2D` + `BatchNormalization` + `GlobalAveragePooling2D`, trained from `he_normal` initialization). Transfer-learning builders (`EfficientNetB0`, `ResNet50`) are implemented in `src/train.py`.
- **Metrics & Calibration**: Raw sigmoid outputs are uncalibrated confidence scores (see `models/calibration_curve.png`), not calibrated clinical probabilities.
- **Failure Modes**: Wide patient-level confidence intervals due to `13` test patients; performance may degrade under different hospital staining protocols (domain shift) or magnifications other than `100X`.
- **Ethics**: Must only be used as an educational/research tool alongside board-certified pathology review.

## Limitations

1. **Dataset Size & Magnification**: Only `100X` slides (`771` total, `13` test patients) are present locally, leading to wide `95%` bootstrap confidence intervals.
2. **CPU Training Constraints**: Full 5-fold CV (`python -m src.evaluate --cv`) and ImageNet transfer learning (`python src/train.py --arch efficientnetb0`) are implemented in code but were not run to completion on CPU due to runtime constraints (`models/results.json` records `cross_validation.available: false`).

---

## Screenshots

- `<Add Image Analysis & Grad-CAM Screenshot>`
- `<Add Model Performance & Threshold Sweep Screenshot>`
- `<Add Slide Comparison & PDF Report Screenshot>`

---

## Local Setup & Running

### 1. Python ML Service & Streamlit
```bash
pip install -r requirements.txt
# Or lightweight CPU-only inference dependencies:
pip install -r requirements-ml.txt

# Start FastAPI ML Service (http://localhost:8000/docs)
uvicorn ml_service.main:app --host 0.0.0.0 --port 8000

# Optional: Start Streamlit Dashboard (http://localhost:8501)
python -m streamlit run app.py
```

### 2. Node.js Backend (`http://localhost:5000`)
```bash
cd backend
cp .env.example .env
npm install
npm start
```

### 3. React Frontend (`http://localhost:5173`)
```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

### 4. Docker Compose (Full Stack)
```bash
docker compose up --build
```

---

## Model & Dataset Storage

- **Trained Model (`models/cancer_cnn.keras`)**: Committed directly (~2.4 MB) so the FastAPI service and tests work immediately after cloning. Optional TFLite export is available via `python -m src.export_tflite`.
- **Dataset (`dataset/`)**: New dataset directories are ignored in `.gitignore`; use `python src/download_dataset.py` to fetch BreaKHis `100X` if not present locally.

---

## Automated Testing & CI

GitHub Actions CI (`.github/workflows/ci.yml`) runs on every push/PR:
```bash
python -m unittest tests/test_system.py tests/test_evaluation.py -v
python -m pytest tests/test_fastapi.py -v
cd backend && npm test
cd frontend && npm run build
```

---

## Environment Variables

- `ml_service/.env.example`: `MODEL_PATH`, `MODELS_DIR`, `LAZY_MODEL_LOAD`, `MAX_UPLOAD_MB`, `ALLOWED_ORIGINS`, `PORT`
- `backend/.env.example`: `PORT`, `NODE_ENV`, `MONGO_URI`, `JWT_SECRET`, `JWT_EXPIRES_IN`, `ML_SERVICE_URL`, `CLIENT_URL`, `UPLOAD_DIR`
- `frontend/.env.example`: `VITE_API_URL`

## License & Contributing

MIT License — see [LICENSE](LICENSE) and [CONTRIBUTING.md](CONTRIBUTING.md).

## Dataset Citation
Spanhol, F. A., Oliveira, L. S., Petitjean, C., & Heutte, L. (2016). *A Dataset for Breast Cancer Histopathological Image Classification.* IEEE Transactions on Biomedical Engineering, 63(7), 1455–1462.
