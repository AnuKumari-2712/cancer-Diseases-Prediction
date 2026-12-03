# predict.py
# Loads the trained model and runs inference on a single image.
# Also loads the optimal decision threshold saved during training.

import logging
from pathlib import Path
from typing import Dict, Any, Union, Optional
import json
import sys

import numpy as np
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger(__name__)

_CACHED_MODEL = None
_CACHED_MODEL_PATH = None
_CACHED_THRESHOLD = None


class ImageValidationError(Exception):
    """Image is missing, empty, corrupted or not an image format."""
    pass


class ModelNotFoundError(Exception):
    """Model file doesn't exist yet - need to run training first."""
    pass


def load_optimal_threshold(models_dir: str = "models") -> float:
    """
    Reads the threshold we computed on the validation set during training.
    Falls back to 0.5 if the file isn't there yet.
    """
    global _CACHED_THRESHOLD
    if _CACHED_THRESHOLD is not None:
        return _CACHED_THRESHOLD

    cfg = Path(models_dir) / "threshold_config.json"
    if cfg.exists():
        try:
            with open(cfg) as f:
                data = json.load(f)
            t = float(data.get("optimal_threshold", 0.5))
            logger.info("Loaded threshold %.3f (method: %s)", t, data.get("method", "?"))
            _CACHED_THRESHOLD = t
            return t
        except Exception as e:
            logger.warning("Couldn't load threshold config: %s — using 0.5", e)

    _CACHED_THRESHOLD = 0.5
    return 0.5


def select_best_model_path(models_dir: str = "models") -> str:
    """
    Selects the best trained model artifact based on validation metrics recorded
    in models/experiments.json, falling back to models/cancer_cnn.keras.
    """
    base = Path(models_dir)
    exp_file = base / "experiments.json"
    default_model = base / "cancer_cnn.keras"
    if exp_file.exists():
        try:
            with open(exp_file, "r", encoding="utf-8") as f:
                exps = json.load(f)
            best_exp = None
            best_auc = -1.0
            for exp in exps:
                if exp.get("status") not in ("active", "completed"):
                    continue
                val_auc = (exp.get("metrics") or {}).get("val_roc_auc", (exp.get("metrics") or {}).get("roc_auc", 0.0))
                model_file = exp.get("model_file")
                if model_file and (base / model_file).exists() and val_auc > best_auc:
                    best_auc = val_auc
                    best_exp = base / model_file
            if best_exp is not None:
                return str(best_exp)
        except Exception as exc:
            logger.warning("Failed to select best model from experiments.json: %s", exc)
    return str(default_model)


def load_classification_model(model_path: Optional[str] = None):
    """Loads and caches the trained model. Raises ModelNotFoundError if missing."""
    global _CACHED_MODEL, _CACHED_MODEL_PATH

    if model_path is None:
        model_path = select_best_model_path("models")

    p = Path(model_path)
    if not p.exists():
        raise ModelNotFoundError(
            f"No model at '{model_path}'. Run 'python src/train.py' first."
        )

    if _CACHED_MODEL is not None and _CACHED_MODEL_PATH == str(p.resolve()):
        return _CACHED_MODEL

    import tensorflow as tf
    logger.info("Loading model from %s", p)
    _CACHED_MODEL      = tf.keras.models.load_model(str(p), compile=False)
    _CACHED_MODEL_PATH = str(p.resolve())
    return _CACHED_MODEL


def validate_image_input(image_input: Union[str, Path, bytes, Any]) -> Image.Image:
    """
    Validates an image before passing it to the model.
    Checks: file exists, non-empty, valid format, not corrupted, minimum size.
    """
    try:
        if isinstance(image_input, (str, Path)):
            p = Path(image_input)
            if not p.exists():
                raise ImageValidationError(f"File not found: {p}")
            if p.stat().st_size == 0:
                raise ImageValidationError(f"File is empty: {p}")
            with open(p, "rb") as f:
                if not f.read(32):
                    raise ImageValidationError(f"Empty header: {p}")
            pil_img = Image.open(p)

        elif hasattr(image_input, "read"):
            image_input.seek(0)
            data = image_input.read()
            if not data:
                raise ImageValidationError("Uploaded file is empty.")
            import io
            pil_img = Image.open(io.BytesIO(data))

        elif isinstance(image_input, bytes):
            if not image_input:
                raise ImageValidationError("Empty bytes.")
            import io
            pil_img = Image.open(io.BytesIO(image_input))

        elif isinstance(image_input, Image.Image):
            pil_img = image_input

        else:
            raise ImageValidationError(f"Unsupported input type: {type(image_input)}")

        pil_img.verify()

        # re-open after verify (PIL closes it internally)
        if isinstance(image_input, (str, Path)):
            pil_img = Image.open(image_input)
        elif hasattr(image_input, "seek"):
            image_input.seek(0)
            pil_img = Image.open(image_input)
        elif isinstance(image_input, bytes):
            import io
            pil_img = Image.open(io.BytesIO(image_input))

        w, h = pil_img.size
        if w < 16 or h < 16:
            raise ImageValidationError(f"Image too small ({w}×{h}). Need at least 16×16.")

        return pil_img

    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise ImageValidationError(f"Corrupted or invalid image: {e}") from e


def preprocess_for_inference(pil_img: Image.Image, target_size=(160, 160)) -> np.ndarray:
    """Resize and normalize a PIL image to a float32 tensor for the model."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    resized = pil_img.resize(target_size, Image.Resampling.LANCZOS)
    arr = np.array(resized, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_cancer(
    image_input: Union[str, Path, bytes, Any],
    model_path: str = "models/cancer_cnn.keras",
    threshold: Optional[float] = None,
    include_gradcam: bool = False,
) -> Dict[str, Any]:
    """
    End-to-end prediction on a single image.
    - Validates the image
    - Runs model forward pass (no mock/hardcoded predictions)
    - Loads optimal threshold from config (or uses provided value)
    - Optionally runs Grad-CAM for visualization
    """
    pil_img = validate_image_input(image_input)
    orig_size   = pil_img.size
    orig_format = pil_img.format or "RGB"

    tensor = preprocess_for_inference(pil_img)

    model = load_classification_model(model_path)
    raw   = model.predict(tensor, verbose=0)
    mal_prob = float(raw[0][0])
    ben_prob = 1.0 - mal_prob

    # use training-time optimal threshold unless overridden
    models_dir = str(Path(model_path).parent)
    if threshold is None:
        threshold = load_optimal_threshold(models_dir)

    is_mal = mal_prob >= threshold
    pred   = "Malignant" if is_mal else "Benign"
    conf   = mal_prob if is_mal else ben_prob

    # risk label relative to threshold
    if mal_prob >= threshold + 0.20:
        risk = "High Probability of Malignancy"
    elif mal_prob >= threshold:
        risk = "Moderate Suspicion of Malignancy"
    elif mal_prob >= max(0.20, threshold - 0.15):
        risk = "Borderline / Low Suspicion"
    else:
        risk = "Low Probability of Malignancy (Likely Benign)"

    result = {
        "prediction":            pred,
        "is_malignant":          bool(is_mal),
        "confidence":            round(conf, 4),
        "confidence_percentage": f"{conf * 100:.2f}%",
        "malignant_probability": round(mal_prob, 4),
        "benign_probability":    round(ben_prob, 4),
        "threshold_used":        round(threshold, 4),
        "risk_level":            risk,
        "original_dimensions":   f"{orig_size[0]} x {orig_size[1]}",
        "format":                orig_format,
        "model_architecture":    "Custom CNN v2 (Trained from Scratch)",
        "disclaimer":            "FOR RESEARCH & EDUCATIONAL USE ONLY. NOT A MEDICAL DIAGNOSIS.",
    }

    if include_gradcam:
        try:
            from src.gradcam import compute_gradcam_heatmap, generate_gradcam_overlay
            heatmap = compute_gradcam_heatmap(model, tensor)
            colored, overlay = generate_gradcam_overlay(pil_img, heatmap)
            result["gradcam_heatmap"]   = colored
            result["gradcam_overlay"]   = overlay
            result["gradcam_available"] = True
        except Exception as ex:
            logger.warning("Grad-CAM failed: %s", ex)
            result["gradcam_available"] = False
            result["gradcam_error"]     = str(ex)

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",     required=True)
    parser.add_argument("--model",     default="models/cancer_cnn.keras")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--gradcam",   action="store_true")
    args = parser.parse_args()

    out = predict_cancer(args.image, model_path=args.model,
                         threshold=args.threshold, include_gradcam=args.gradcam)
    print("\n--- Prediction ---")
    for k, v in out.items():
        if k not in ("gradcam_heatmap", "gradcam_overlay"):
            print(f"{k}: {v}")
    if out.get("gradcam_available"):
        print("Grad-CAM: generated successfully.")
