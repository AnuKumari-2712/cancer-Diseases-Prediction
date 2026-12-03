# ml_service/main.py
# FastAPI ML microservice wrapping the trained scratch CNN and Grad-CAM pipeline.

import os
import io
import sys
import json
import base64
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (
    predict_cancer,
    load_classification_model,
    load_optimal_threshold,
    select_best_model_path,
    ImageValidationError,
    ModelNotFoundError,
)
from src.preprocess import SUPPORTED_EXTENSIONS, DEFAULT_IMG_SIZE
from src.analytics import get_full_analytics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = Path(os.getenv("MODELS_DIR", str(PROJECT_ROOT / "models")))
DEFAULT_MODEL_PATH = Path(os.getenv("MODEL_PATH", select_best_model_path(str(MODELS_DIR))))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
LAZY_MODEL_LOAD = os.getenv("LAZY_MODEL_LOAD", "false").lower() == "true"
MODEL_VERSION = "ImprovedHistoCNN_v2_Scratch"

_service_state = {
    "model_loaded": False,
    "model_error": None,
    "threshold": 0.80,
}


def _array_to_png_b64(rgb_array) -> str:
    img = Image.fromarray(rgb_array)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _pil_to_png_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def init_ml_service():
    """Loads the trained CNN model and threshold config once at startup."""
    try:
        load_classification_model(str(DEFAULT_MODEL_PATH))
        _service_state["threshold"] = load_optimal_threshold(str(MODELS_DIR))
        _service_state["model_loaded"] = True
        _service_state["model_error"] = None
        logger.info("FastAPI ML Service ready. Model loaded from %s", DEFAULT_MODEL_PATH)
    except Exception as exc:
        _service_state["model_loaded"] = False
        _service_state["model_error"] = str(exc)
        logger.error("Model failed to load at startup: %s", exc)


# Load model at startup unless LAZY_MODEL_LOAD=true is set for low-memory environments
if not LAZY_MODEL_LOAD:
    init_ml_service()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not LAZY_MODEL_LOAD and not _service_state["model_loaded"]:
        init_ml_service()
    yield


app = FastAPI(
    title="HistopathAI ML Service",
    description=(
        "FastAPI microservice serving the scratch-trained Breast Histopathology CNN "
        "(ImprovedHistoCNN_v2_Scratch) and Grad-CAM explainability. For research & educational use only."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:5000,http://localhost:5173").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _read_and_validate_upload(file: UploadFile) -> bytes:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
        )
    content = await file.read()
    if not content:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    return content


@app.get("/health", tags=["System"])
async def health_check():
    """Returns ML service readiness and model load state."""
    return {
        "status": "ok" if _service_state["model_loaded"] else "degraded",
        "model_loaded": _service_state["model_loaded"],
        "model_version": MODEL_VERSION,
        "default_threshold": _service_state["threshold"],
        "error": _service_state["model_error"],
    }


@app.get("/model-info", tags=["Model"])
async def model_info():
    """Returns trained CNN metadata, preprocessing configuration, and test metrics."""
    eval_path = MODELS_DIR / "evaluation_metrics.json"
    metrics = {}
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    total_params = None
    if _service_state["model_loaded"]:
        try:
            model = load_classification_model(str(DEFAULT_MODEL_PATH))
            total_params = int(model.count_params())
        except Exception:
            pass

    return {
        "model_version": MODEL_VERSION,
        "pretrained_weights": False,
        "input_size": list(DEFAULT_IMG_SIZE),
        "supported_formats": sorted(SUPPORTED_EXTENSIONS),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "optimal_threshold": load_optimal_threshold(str(MODELS_DIR)),
        "total_parameters": total_params,
        "evaluation_metrics": metrics,
        "calibration_disclaimer": (
            "Sigmoid outputs represent uncalibrated neural network confidence scores, "
            "not calibrated clinical probabilities."
        ),
        "regulatory_disclaimer": "FOR RESEARCH & EDUCATIONAL USE ONLY. NOT A MEDICAL DIAGNOSIS.",
    }


@app.get("/analytics", tags=["Analytics"])
async def analytics():
    """Returns threshold sweep, class imbalance analysis, experiment tracking, and BACH status."""
    try:
        return get_full_analytics(models_dir=MODELS_DIR)
    except Exception as exc:
        logger.exception("Failed to load analytics")
        raise HTTPException(status_code=500, detail=f"Analytics computation failed: {exc}")


@app.get("/samples", tags=["Dataset"])
async def list_sample_slides():
    """Lists sample benign and malignant filenames from the local BreaKHis dataset."""
    dataset_dir = PROJECT_ROOT / "dataset"
    samples = []
    for cat in ("benign", "malignant"):
        folder = dataset_dir / cat
        if folder.exists():
            for p in sorted(folder.glob("*.png"))[:12]:
                samples.append({"category": cat, "filename": p.name})
    return {"samples": samples}


@app.get("/samples/{category}/{filename}", tags=["Dataset"])
async def get_sample_slide(category: str, filename: str):
    """Returns a sample BreaKHis slide image for quick testing."""
    if category not in ("benign", "malignant"):
        raise HTTPException(status_code=400, detail="Category must be benign or malignant.")
    safe_name = Path(filename).name
    target = (PROJECT_ROOT / "dataset" / category / safe_name).resolve()
    dataset_root = (PROJECT_ROOT / "dataset" / category).resolve()
    if dataset_root not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail="Sample slide not found.")
    return Response(content=target.read_bytes(), media_type="image/png")


@app.post("/predict", tags=["Inference"])
async def predict(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(default=None),
    include_gradcam: bool = Form(default=False),
):
    """Runs CNN inference on an uploaded histopathology image."""
    if threshold is not None and not (0.05 <= threshold <= 0.95):
        raise HTTPException(status_code=400, detail="Threshold must be between 0.05 and 0.95.")

    content = await _read_and_validate_upload(file)
    try:
        result = predict_cancer(
            content,
            model_path=str(DEFAULT_MODEL_PATH),
            threshold=threshold,
            include_gradcam=include_gradcam,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception("Inference error")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}")

    response = {
        "predicted_class": result["prediction"],
        "is_malignant": result["is_malignant"],
        "confidence": result["confidence"],
        "confidence_percentage": result["confidence_percentage"],
        "malignant_probability": result["malignant_probability"],
        "benign_probability": result["benign_probability"],
        "threshold_used": result["threshold_used"],
        "risk_level": result["risk_level"],
        "original_dimensions": result["original_dimensions"],
        "format": result["format"],
        "model_version": MODEL_VERSION,
        "model_architecture": result["model_architecture"],
        "calibration_note": "Raw sigmoid score; not a calibrated clinical probability.",
        "disclaimer": result["disclaimer"],
        "gradcam_available": result.get("gradcam_available", False),
    }
    if result.get("gradcam_available"):
        response["gradcam_heatmap_b64"] = _array_to_png_b64(result["gradcam_heatmap"])
        response["gradcam_overlay_b64"] = _array_to_png_b64(result["gradcam_overlay"])

    return response


@app.post("/gradcam", tags=["Explainability"])
async def gradcam(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(default=None),
):
    """Generates Grad-CAM heatmap and overlay for an uploaded histopathology image."""
    if threshold is not None and not (0.05 <= threshold <= 0.95):
        raise HTTPException(status_code=400, detail="Threshold must be between 0.05 and 0.95.")

    content = await _read_and_validate_upload(file)
    try:
        pil_orig = Image.open(io.BytesIO(content))
        orig_b64 = _pil_to_png_b64(pil_orig)
        result = predict_cancer(
            content,
            model_path=str(DEFAULT_MODEL_PATH),
            threshold=threshold,
            include_gradcam=True,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception("Grad-CAM error")
        raise HTTPException(status_code=500, detail=f"Grad-CAM error: {exc}")

    if not result.get("gradcam_available"):
        raise HTTPException(status_code=500, detail=result.get("gradcam_error", "Grad-CAM failed"))

    return {
        "predicted_class": result["prediction"],
        "confidence": result["confidence"],
        "malignant_probability": result["malignant_probability"],
        "threshold_used": result["threshold_used"],
        "model_version": MODEL_VERSION,
        "original_image_b64": orig_b64,
        "gradcam_heatmap_b64": _array_to_png_b64(result["gradcam_heatmap"]),
        "gradcam_overlay_b64": _array_to_png_b64(result["gradcam_overlay"]),
        "attribution_note": "Grad-CAM shows mathematical model attention, not proof of biological reasoning.",
    }
