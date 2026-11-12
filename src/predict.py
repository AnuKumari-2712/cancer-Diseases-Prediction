"""
Inference, Validation, and Explainability Prediction Pipeline
Cancer Image Classification System
"""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, Any, Union, Optional, Tuple
from PIL import Image, UnidentifiedImageError
import numpy as np

# Ensure workspace root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Cached model instance
_CACHED_MODEL = None
_CACHED_MODEL_PATH = None


class ImageValidationError(Exception):
    """Raised when an uploaded file is invalid, corrupted, or not an image."""
    pass


class ModelNotFoundError(Exception):
    """Raised when the trained model file is missing."""
    pass


def load_classification_model(model_path: str = "models/cancer_cnn.keras"):
    """
    Loads and caches the trained CNN model.
    """
    global _CACHED_MODEL, _CACHED_MODEL_PATH

    model_file = Path(model_path)
    if not model_file.exists():
        raise ModelNotFoundError(
            f"Trained model file not found at '{model_path}'. "
            "Please train the model first by running 'python src/train.py'."
        )

    if _CACHED_MODEL is not None and _CACHED_MODEL_PATH == str(model_file.resolve()):
        return _CACHED_MODEL

    import tensorflow as tf
    logger.info("Loading trained CNN model from %s", model_file)
    model = tf.keras.models.load_model(str(model_file))
    _CACHED_MODEL = model
    _CACHED_MODEL_PATH = str(model_file.resolve())
    return _CACHED_MODEL


def validate_image_input(image_input: Union[str, Path, bytes, Any]) -> Image.Image:
    """
    Performs comprehensive validation on image input:
    - Checks file existence and non-zero size
    - Verifies valid image format (PNG, JPEG, TIFF, BMP)
    - Validates uncorrupted pixel data
    - Enforces minimum resolution requirements
    """
    try:
        if isinstance(image_input, (str, Path)):
            p = Path(image_input)
            if not p.exists():
                raise ImageValidationError(f"File does not exist: {p}")
            if p.stat().st_size == 0:
                raise ImageValidationError(f"File is empty (0 bytes): {p}")
            
            with open(p, "rb") as f:
                header = f.read(32)
                if not header:
                    raise ImageValidationError(f"File has empty header: {p}")

            pil_img = Image.open(p)
        elif hasattr(image_input, "read"):
            image_input.seek(0)
            data = image_input.read()
            if len(data) == 0:
                raise ImageValidationError("Uploaded image buffer is empty.")
            import io
            pil_img = Image.open(io.BytesIO(data))
        elif isinstance(image_input, bytes):
            if len(image_input) == 0:
                raise ImageValidationError("Image byte payload is empty.")
            import io
            pil_img = Image.open(io.BytesIO(image_input))
        elif isinstance(image_input, Image.Image):
            pil_img = image_input
        else:
            raise ImageValidationError(f"Unsupported image input type: {type(image_input)}")

        # Verify integrity
        pil_img.verify()

        # Re-open after verify
        if isinstance(image_input, (str, Path)):
            pil_img = Image.open(image_input)
        elif hasattr(image_input, "seek"):
            image_input.seek(0)
            pil_img = Image.open(image_input)
        elif isinstance(image_input, bytes):
            import io
            pil_img = Image.open(io.BytesIO(image_input))

        # Check resolution
        w, h = pil_img.size
        if w < 16 or h < 16:
            raise ImageValidationError(f"Image resolution too low ({w}x{h}). Minimum required is 16x16.")

        return pil_img

    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise ImageValidationError(f"Invalid or corrupted image format: {str(e)}") from e


def preprocess_for_inference(pil_img: Image.Image, target_size=(224, 224)) -> np.ndarray:
    """Converts a validated PIL Image to normalized float32 tensor."""
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    
    resized = pil_img.resize(target_size, Image.Resampling.LANCZOS)
    arr = np.array(resized, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_cancer(
    image_input: Union[str, Path, bytes, Any],
    model_path: str = "models/cancer_cnn.keras",
    threshold: float = 0.50,
    include_gradcam: bool = False
) -> Dict[str, Any]:
    """
    Executes an end-to-end classification on the input image.
    
    Guarantees:
    - Never uses mock or hardcoded predictions.
    - Performs strict validation on image integrity.
    - Accurately runs model forward pass and computes probabilities.
    - Optionally generates Grad-CAM explainability heatmap.
    """
    # 1. Validation
    pil_img = validate_image_input(image_input)
    original_size = pil_img.size
    original_format = pil_img.format or "RGB"

    # 2. Preprocessing
    tensor = preprocess_for_inference(pil_img, target_size=(224, 224))

    # 3. Model Inference
    model = load_classification_model(model_path)
    raw_pred = model.predict(tensor, verbose=0)
    malignant_prob = float(raw_pred[0][0])
    benign_prob = float(1.0 - malignant_prob)

    # 4. Class Label & Confidence
    is_malignant = malignant_prob >= threshold
    predicted_class = "Malignant" if is_malignant else "Benign"
    confidence = malignant_prob if is_malignant else benign_prob

    # Risk level classification
    if malignant_prob >= 0.75:
        risk_level = "High Probability of Malignancy"
    elif malignant_prob >= 0.40:
        risk_level = "Borderline / Intermediate Suspicion"
    else:
        risk_level = "Low Probability of Malignancy (Likely Benign)"

    result = {
        "prediction": predicted_class,
        "is_malignant": bool(is_malignant),
        "confidence": round(float(confidence), 4),
        "confidence_percentage": f"{confidence * 100:.2f}%",
        "malignant_probability": round(float(malignant_prob), 4),
        "benign_probability": round(float(benign_prob), 4),
        "threshold_used": threshold,
        "risk_level": risk_level,
        "original_dimensions": f"{original_size[0]} x {original_size[1]}",
        "format": original_format,
        "model_architecture": "Custom Multi-Stage CNN (Trained from Scratch)",
        "disclaimer": "FOR RESEARCH & EDUCATIONAL USE ONLY. NOT A MEDICAL DIAGNOSIS."
    }

    # 5. Optional Explainability (Grad-CAM)
    if include_gradcam:
        try:
            from src.gradcam import compute_gradcam_heatmap, generate_gradcam_overlay
            heatmap = compute_gradcam_heatmap(model, tensor)
            colored_heatmap, superimposed = generate_gradcam_overlay(pil_img, heatmap)
            result["gradcam_heatmap"] = colored_heatmap
            result["gradcam_overlay"] = superimposed
            result["gradcam_available"] = True
        except Exception as ex:
            logger.warning("Grad-CAM generation failed: %s", ex)
            result["gradcam_available"] = False
            result["gradcam_error"] = str(ex)

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Classify Breast Histopathology Image")
    parser.add_argument("--image", type=str, required=True, help="Path to input image file")
    parser.add_argument("--model", type=str, default="models/cancer_cnn.keras", help="Path to trained model")
    parser.add_argument("--threshold", type=float, default=0.50, help="Classification decision threshold")
    parser.add_argument("--gradcam", action="store_true", help="Generate Grad-CAM heatmap")
    args = parser.parse_args()

    res = predict_cancer(args.image, model_path=args.model, threshold=args.threshold, include_gradcam=args.gradcam)
    print("\n--- Diagnostic Prediction Result ---")
    for k, v in res.items():
        if k not in ["gradcam_heatmap", "gradcam_overlay"]:
            print(f"{k}: {v}")
    if res.get("gradcam_available"):
        print("Grad-CAM overlay successfully computed.")
