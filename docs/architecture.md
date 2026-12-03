# HistopathAI System Architecture

HistopathAI separates the user interface, business/auth persistence, and deep learning inference into distinct services so each layer can scale, be tested, and be deployed independently.

## Service Responsibilities

### 1. React + Vite + Tailwind Frontend (`frontend/`)
- **Why it exists**: Provides a responsive, theme-aware (Light/Dark) clinical research UI for slide upload, Grad-CAM inspection, side-by-side slide comparison, PDF report export, and Recharts model analytics.
- **Boundary**: Communicates *only* with the Node.js API via REST + JWT—never directly with MongoDB or the Python ML service.

### 2. Node.js + Express + MongoDB Backend (`backend/`)
- **Why it exists**: Handles user authentication (`bcryptjs` + JWT), rate limiting, strict CORS, input validation, and private file storage (`backend/storage/`).
- **Persistence**: Stores user accounts and prediction metadata in MongoDB (`User`, `Prediction`). Binary slide images and Grad-CAM PNGs are stored on disk (not inside MongoDB documents) and served only through authenticated owner-checked routes.

### 3. Python FastAPI ML Service (`ml_service/`)
- **Why it exists**: Isolates TensorFlow/Keras inference and OpenCV/Grad-CAM image processing in a Python runtime.
- **Endpoints**: `/health` (model load status), `/model-info`, `/analytics`, `/predict`, `/gradcam`, `/samples`.

### 4. Streamlit Research Dashboard (`app.py`) & ML Core (`src/`)
- **Why it exists**: Preserves the standalone Python research interface for rapid dataset exploration, training analytics, and BACH cross-dataset evaluation while sharing the exact same `src/` modules (`preprocess.py`, `train.py`, `predict.py`, `gradcam.py`, `evaluate.py`, `analytics.py`).
