"""
Data Preprocessing and Dataset Preparation Module
Cancer Image Classification System (BreaKHis / Breast Histopathology)
"""

import os
import glob
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Optional

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_IMG_SIZE = (224, 224)
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def extract_patient_id(filename: str) -> str:
    """
    Extracts the patient / biopsy sample ID from standard BreaKHis filename format.
    Example: 'SOB_B_A-14-22549AB-100-001.png' -> 'SOB_B_A-14-22549AB'
    Falls back to base filename without suffix if pattern differs.
    """
    base_name = Path(filename).stem
    parts = base_name.split("-")
    if len(parts) >= 3:
        # Reconstruct standard BreaKHis biopsy ID (e.g. SOB_B_A-14-22549AB)
        return "-".join(parts[:-2])
    return base_name


def scan_and_validate_dataset(dataset_dir: str) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Scans the dataset directory for benign and malignant subdirectories,
    verifies image integrity, filters out corrupted files, and returns
    a validated metadata DataFrame.
    """
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path '{dataset_dir}' does not exist.")

    records = []
    stats = {"total_found": 0, "valid_images": 0, "corrupted_or_unreadable": 0, "benign": 0, "malignant": 0}

    classes = {"benign": 0, "malignant": 1}

    for class_name, label_idx in classes.items():
        class_folder = dataset_path / class_name
        if not class_folder.exists():
            logger.warning("Class directory not found: %s", class_folder)
            continue

        for ext in SUPPORTED_EXTENSIONS:
            for file_path in class_folder.rglob(f"*{ext}"):
                stats["total_found"] += 1
                try:
                    # Check file size
                    if file_path.stat().st_size == 0:
                        stats["corrupted_or_unreadable"] += 1
                        continue

                    # Verify image header and integrity
                    with Image.open(file_path) as img:
                        img.verify()

                    # Re-open to read dimensions and mode safely
                    with Image.open(file_path) as img:
                        width, height = img.size
                        channels = len(img.getbands())

                    patient_id = extract_patient_id(file_path.name)

                    records.append({
                        "file_path": str(file_path.resolve()),
                        "filename": file_path.name,
                        "class_name": class_name,
                        "label": label_idx,
                        "patient_id": patient_id,
                        "width": width,
                        "height": height,
                        "channels": channels
                    })
                    stats["valid_images"] += 1
                    stats[class_name] += 1

                except (UnidentifiedImageError, OSError, Exception) as exc:
                    logger.warning("Corrupted image identified and skipped: %s (%s)", file_path.name, exc)
                    stats["corrupted_or_unreadable"] += 1

    df = pd.DataFrame(records)
    logger.info("Dataset scan complete: %d valid images, %d corrupted/skipped.", stats["valid_images"], stats["corrupted_or_unreadable"])
    return df, stats


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits dataset into train, validation, and test sets.
    If distinct patient IDs exist (e.g. BreaKHis format), splits by patient
    to prevent cross-split data leakage. Otherwise, performs stratified split.
    """
    if len(df) == 0:
        raise ValueError("Cannot split an empty dataset DataFrame.")

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-4, "Ratios must sum to 1.0"

    unique_patients = df["patient_id"].nunique()

    # Check if patient-level grouping is feasible
    if unique_patients > 10 and unique_patients < len(df):
        logger.info("Performing patient-level split across %d unique patients to prevent data leakage.", unique_patients)
        patient_df = df.groupby("patient_id")["label"].agg(lambda x: x.iloc[0]).reset_index()

        train_patients, test_val_patients = train_test_split(
            patient_df,
            test_size=(val_ratio + test_ratio),
            stratify=patient_df["label"],
            random_state=random_state
        )

        relative_test_ratio = test_ratio / (val_ratio + test_ratio)
        val_patients, test_patients = train_test_split(
            test_val_patients,
            test_size=relative_test_ratio,
            stratify=test_val_patients["label"],
            random_state=random_state
        )

        train_df = df[df["patient_id"].isin(train_patients["patient_id"])].copy()
        val_df = df[df["patient_id"].isin(val_patients["patient_id"])].copy()
        test_df = df[df["patient_id"].isin(test_patients["patient_id"])].copy()

    else:
        logger.info("Performing stratified image-level split across %d images.", len(df))
        train_df, test_val_df = train_test_split(
            df,
            test_size=(val_ratio + test_ratio),
            stratify=df["label"],
            random_state=random_state
        )

        relative_test_ratio = test_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(
            test_val_df,
            test_size=relative_test_ratio,
            stratify=test_val_df["label"],
            random_state=random_state
        )

    # Reset indices
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    logger.info("Split complete: Train=%d, Val=%d, Test=%d", len(train_df), len(val_df), len(test_df))
    return train_df, val_df, test_df


def load_and_preprocess_single_image(
    image_path_or_bytes,
    target_size: Tuple[int, int] = DEFAULT_IMG_SIZE
) -> np.ndarray:
    """
    Loads, validates, resizes, and normalizes a single image for model prediction.
    Output array shape: (1, height, width, 3), float32 in range [0.0, 1.0].
    """
    try:
        if isinstance(image_path_or_bytes, (str, Path)):
            p = Path(image_path_or_bytes)
            if not p.exists():
                raise FileNotFoundError(f"Image file does not exist: {image_path_or_bytes}")
            if p.stat().st_size == 0:
                raise ValueError(f"Image file is empty (0 bytes): {image_path_or_bytes}")
            img = Image.open(p)
        else:
            img = Image.open(image_path_or_bytes)

        # Convert to RGB (handles RGBA, grayscale, or palette images)
        if img.mode != "RGB":
            img = img.convert("RGB")

        # Resize with high-quality Lanczos resampling
        img = img.resize(target_size, Image.Resampling.LANCZOS)
        img_array = np.array(img, dtype=np.float32)

        # Normalization [0, 1]
        img_array = img_array / 255.0

        # Add batch dimension: (1, 224, 224, 3)
        img_tensor = np.expand_dims(img_array, axis=0)
        return img_tensor

    except Exception as e:
        logger.error("Failed to load and preprocess image: %s", str(e))
        raise

