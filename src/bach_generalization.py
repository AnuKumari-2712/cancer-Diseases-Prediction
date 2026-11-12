"""
Independent BACH (BreAst Cancer Histology - ICIAR 2018) Generalization Module
Validates cross-dataset model transferability and domain shift without leaking
external test data into training.

Dataset Reference:
Aresta, G. et al., "BACH: Grand Challenge on BreAst Cancer Histology images",
Medical Image Analysis, 2019.
URL: https://iciar2018-challenge.grand-challenge.org/
"""

import os
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Label Mapping from 4-class BACH to Binary BreaKHis
BACH_LABEL_MAP = {
    "normal": 0,    # Non-cancerous -> Benign
    "benign": 0,    # Non-cancerous -> Benign
    "insitu": 1,    # In Situ Carcinoma -> Malignant
    "invasive": 1   # Invasive Carcinoma -> Malignant
}


def check_bach_availability(bach_dir: str = "dataset/bach") -> Dict[str, Any]:
    """
    Checks if the external BACH dataset has been downloaded and organized.
    Expected folder structure:
      bach/
        ├── normal/
        ├── benign/
        ├── insitu/
        └── invasive/
    """
    p = Path(bach_dir)
    status = {
        "available": False,
        "path": str(p),
        "categories_found": {},
        "total_images": 0,
        "instructions": (
            "BACH (ICIAR 2018) is an independent benchmark for breast histology. "
            "To evaluate cross-center generalization, place the dataset into 'dataset/bach/' "
            "with subfolders: 'normal', 'benign', 'insitu', 'invasive'."
        )
    }

    if not p.exists():
        return status

    total = 0
    for cat in ["normal", "benign", "insitu", "invasive"]:
        cat_folder = p / cat
        if cat_folder.exists():
            cnt = len(list(cat_folder.glob("*.tif")) + list(cat_folder.glob("*.png")) + list(cat_folder.glob("*.jpg")))
            status["categories_found"][cat] = cnt
            total += cnt
        else:
            status["categories_found"][cat] = 0

    status["total_images"] = total
    status["available"] = total > 0
    return status


def evaluate_bach_generalization(
    model_path: str = "models/cancer_cnn.keras",
    bach_dir: str = "dataset/bach"
) -> Dict[str, Any]:
    """
    Evaluates the BreaKHis-trained model on the independent BACH benchmark
    to measure domain shift (staining variations, scanner differences).
    Strictly held-out: never mixed with training data.
    """
    from src.predict import load_classification_model, preprocess_for_inference

    bach_info = check_bach_availability(bach_dir)
    if not bach_info["available"]:
        return {
            "status": "dataset_missing",
            "message": bach_info["instructions"],
            "bach_info": bach_info
        }

    model = load_classification_model(model_path)
    base_path = Path(bach_dir)

    records = []
    y_true = []
    y_pred_probs = []

    for cat_name, binary_label in BACH_LABEL_MAP.items():
        folder = base_path / cat_name
        if not folder.exists():
            continue

        for ext in ["*.tif", "*.tiff", "*.png", "*.jpg", "*.jpeg"]:
            for img_path in folder.glob(ext):
                try:
                    with Image.open(img_path) as pil_img:
                        tensor = preprocess_for_inference(pil_img)
                    
                    prob = float(model.predict(tensor, verbose=0)[0][0])
                    y_true.append(binary_label)
                    y_pred_probs.append(prob)
                    records.append({
                        "file": img_path.name,
                        "original_class": cat_name,
                        "binary_ground_truth": binary_label,
                        "malignant_probability": prob,
                        "predicted_binary": int(prob >= 0.50)
                    })
                except Exception as ex:
                    logger.warning("Failed to evaluate BACH image %s: %s", img_path.name, ex)

    if len(y_true) == 0:
        return {"status": "no_valid_images", "message": "No valid BACH images could be processed."}

    y_true = np.array(y_true)
    y_pred_probs = np.array(y_pred_probs)
    y_pred = (y_pred_probs >= 0.50).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    acc = float((tp + tn) / len(y_true))
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "status": "success",
        "total_bach_images": len(y_true),
        "accuracy": round(acc, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "domain_shift_analysis": (
            "BACH images were acquired with a different microscope and H&E staining protocol "
            "than BreaKHis. Performance differentials directly reflect cross-institution staining domain shift."
        )
    }

