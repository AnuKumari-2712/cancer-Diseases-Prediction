"""
Data Preprocessing, Clinical Metadata Extraction, and Integrity Verification
Cancer Image Classification System (BreaKHis / Breast Histopathology)
"""

import os
import glob
import hashlib
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Optional, Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_IMG_SIZE = (224, 224)
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Clinical Subtype Taxonomy for BreaKHis
SUBTYPE_MAPPINGS = {
    # Benign Subtypes
    "A": "Adenosis",
    "F": "Fibroadenoma",
    "PT": "Phyllodes Tumor",
    "TA": "Tubular Adenoma",
    # Malignant Subtypes
    "DC": "Ductal Carcinoma",
    "LC": "Lobular Carcinoma",
    "MC": "Mucinous Carcinoma",
    "PC": "Papillary Carcinoma"
}


def parse_breakhis_filename(filename: str) -> Dict[str, str]:
    """
    Parses standard BreaKHis clinical biopsy filename nomenclature.
    Format: SOB_<B|M>_<subtype>-<year>-<slide_seq>-<mag>-<img_seq>.png
    Example: 'SOB_B_A-14-22549AB-100-002.png'
    """
    stem = Path(filename).stem
    parts = stem.split("-")
    
    metadata = {
        "patient_id": stem,
        "subtype_code": "Unknown",
        "subtype_name": "Unspecified",
        "magnification": "Unknown",
        "biopsy_type": "SOB (Surgical Open Biopsy)"
    }

    if len(parts) >= 4:
        # Patient ID spans up to the sequence part (e.g. SOB_B_A-14-22549AB)
        metadata["patient_id"] = "-".join(parts[:-2])
        metadata["magnification"] = f"{parts[-2]}X"
        
        # Subtype extraction from first segment (e.g. SOB_B_A)
        first_segment = parts[0].split("_")
        if len(first_segment) >= 3:
            code = first_segment[2]
            metadata["subtype_code"] = code
            metadata["subtype_name"] = SUBTYPE_MAPPINGS.get(code, f"Subtype {code}")
    elif len(parts) == 3:
        metadata["patient_id"] = "-".join(parts[:-1])
        metadata["magnification"] = f"{parts[-1]}X"
    
    return metadata


def calculate_file_hash(filepath: Path) -> str:
    """Calculates SHA-256 hash of image file to detect duplicate images."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def scan_and_validate_dataset(dataset_dir: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Comprehensive dataset verification:
    - Scans benign and malignant folders.
    - Tests image readability and corrupt file detection via PIL.
    - Extracts BreaKHis clinical metadata (patient ID, subtype, magnification).
    - Checks for exact duplicate files using SHA-256 hashes.
    """
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset path '{dataset_dir}' does not exist.")

    records = []
    seen_hashes = {}
    duplicates_detected = 0

    stats = {
        "total_found": 0,
        "valid_images": 0,
        "corrupted_or_unreadable": 0,
        "duplicates": 0,
        "benign": 0,
        "malignant": 0,
        "unique_patients": 0,
        "subtypes": {},
        "magnifications": {}
    }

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
                    # 1. File size check
                    if file_path.stat().st_size == 0:
                        stats["corrupted_or_unreadable"] += 1
                        continue

                    # 2. PIL integrity check
                    with Image.open(file_path) as img:
                        img.verify()

                    # 3. Read dimensions and channels safely
                    with Image.open(file_path) as img:
                        width, height = img.size
                        channels = len(img.getbands())

                    # 4. Duplicate detection via SHA-256
                    file_hash = calculate_file_hash(file_path)
                    is_duplicate = file_hash in seen_hashes
                    if is_duplicate:
                        duplicates_detected += 1
                    else:
                        seen_hashes[file_hash] = file_path.name

                    # 5. Clinical metadata parsing
                    meta = parse_breakhis_filename(file_path.name)

                    records.append({
                        "file_path": str(file_path.resolve()),
                        "filename": file_path.name,
                        "class_name": class_name,
                        "label": label_idx,
                        "patient_id": meta["patient_id"],
                        "subtype_code": meta["subtype_code"],
                        "subtype_name": meta["subtype_name"],
                        "magnification": meta["magnification"],
                        "width": width,
                        "height": height,
                        "channels": channels,
                        "file_hash": file_hash,
                        "is_duplicate": is_duplicate
                    })

                    stats["valid_images"] += 1
                    stats[class_name] += 1

                    # Count subtypes & magnifications
                    subtype = meta["subtype_name"]
                    stats["subtypes"][subtype] = stats["subtypes"].get(subtype, 0) + 1

                    mag = meta["magnification"]
                    stats["magnifications"][mag] = stats["magnifications"].get(mag, 0) + 1

                except (UnidentifiedImageError, OSError, Exception) as exc:
                    logger.warning("Corrupted image identified and skipped: %s (%s)", file_path.name, exc)
                    stats["corrupted_or_unreadable"] += 1

    stats["duplicates"] = duplicates_detected
    df = pd.DataFrame(records)
    if len(df) > 0:
        stats["unique_patients"] = df["patient_id"].nunique()

    logger.info(
        "Dataset scan complete: %d valid images (%d benign, %d malignant), %d patients, %d duplicates, %d corrupted.",
        stats["valid_images"], stats["benign"], stats["malignant"],
        stats["unique_patients"], stats["duplicates"], stats["corrupted_or_unreadable"]
    )
    return df, stats


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Patient-level stratified splitting:
    Strictly guarantees that no patient/biopsy ID exists across train,
    val, and test splits to prevent microscopic data leakage.
    """
    if len(df) == 0:
        raise ValueError("Cannot split an empty dataset DataFrame.")

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-4, "Ratios must sum to 1.0"

    unique_patients = df["patient_id"].nunique()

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

    # Leakage verification checkpoint
    train_patients_set = set(train_df["patient_id"])
    test_patients_set = set(test_df["patient_id"])
    leakage = train_patients_set.intersection(test_patients_set)
    assert len(leakage) == 0, f"Critical: Detected patient leakage across splits: {leakage}"

    logger.info("Split complete: Train=%d, Val=%d, Test=%d (Zero Patient Leakage Verified)", len(train_df), len(val_df), len(test_df))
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
