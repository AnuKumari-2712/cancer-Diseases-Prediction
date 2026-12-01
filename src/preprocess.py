# preprocess.py
# Handles dataset scanning, metadata parsing, image validation and patient-level splits.
# BreaKHis filenames contain patient ID, magnification, subtype etc. - all parsed here.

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

logger = logging.getLogger(__name__)

# 160x160 is good enough for histopathology features and much faster on CPU than 224x224
DEFAULT_IMG_SIZE = (160, 160)   # CPU-optimized: 160x160 is 2x faster than 224x224
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# BreaKHis subtype codes (from the paper)
SUBTYPE_MAPPINGS = {
    "A":  "Adenosis",
    "F":  "Fibroadenoma",
    "PT": "Phyllodes Tumor",
    "TA": "Tubular Adenoma",
    "DC": "Ductal Carcinoma",
    "LC": "Lobular Carcinoma",
    "MC": "Mucinous Carcinoma",
    "PC": "Papillary Carcinoma",
}


def parse_breakhis_filename(filename: str) -> Dict[str, str]:
    """
    Extracts patient ID, magnification, and subtype from a BreaKHis filename.
    Format: SOB_<B|M>_<subtype>-<year>-<slide>-<mag>-<img>.png
    Example: SOB_B_A-14-22549AB-100-002.png
    """
    stem = Path(filename).stem
    parts = stem.split("-")

    meta = {
        "patient_id":   stem,
        "subtype_code": "Unknown",
        "subtype_name": "Unspecified",
        "magnification": "Unknown",
        "biopsy_type":  "SOB (Surgical Open Biopsy)",
    }

    if len(parts) >= 4:
        meta["patient_id"]   = "-".join(parts[:-2])
        meta["magnification"] = f"{parts[-2]}X"

        seg = parts[0].split("_")
        if len(seg) >= 3:
            code = seg[2]
            meta["subtype_code"] = code
            meta["subtype_name"] = SUBTYPE_MAPPINGS.get(code, f"Subtype {code}")

    elif len(parts) == 3:
        meta["patient_id"]   = "-".join(parts[:-1])
        meta["magnification"] = f"{parts[-1]}X"

    return meta


def calculate_file_hash(filepath: Path) -> str:
    """SHA-256 of the file - used to find duplicate images."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def scan_and_validate_dataset(dataset_dir: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Walks the dataset folder, validates each image, extracts metadata,
    and returns a DataFrame + summary stats dict.
    Skips corrupted or zero-byte files and flags duplicates.
    """
    base = Path(dataset_dir)
    if not base.exists():
        raise FileNotFoundError(f"Dataset not found at: {dataset_dir}")

    records = []
    seen_hashes: Dict[str, str] = {}
    dup_count = 0

    stats: Dict[str, Any] = {
        "total_found": 0,
        "valid_images": 0,
        "corrupted_or_unreadable": 0,
        "duplicates": 0,
        "benign": 0,
        "malignant": 0,
        "unique_patients": 0,
        "subtypes": {},
        "magnifications": {},
    }

    classes = {"benign": 0, "malignant": 1}

    for class_name, label in classes.items():
        folder = base / class_name
        if not folder.exists():
            logger.warning("Missing class folder: %s", folder)
            continue

        for ext in SUPPORTED_EXTENSIONS:
            for fp in folder.rglob(f"*{ext}"):
                stats["total_found"] += 1
                try:
                    if fp.stat().st_size == 0:
                        stats["corrupted_or_unreadable"] += 1
                        continue

                    # integrity check
                    with Image.open(fp) as img:
                        img.verify()

                    with Image.open(fp) as img:
                        w, h = img.size
                        channels = len(img.getbands())

                    fhash = calculate_file_hash(fp)
                    is_dup = fhash in seen_hashes
                    if is_dup:
                        dup_count += 1
                    else:
                        seen_hashes[fhash] = fp.name

                    meta = parse_breakhis_filename(fp.name)

                    records.append({
                        "file_path":   str(fp.resolve()),
                        "filename":    fp.name,
                        "class_name":  class_name,
                        "label":       label,
                        "patient_id":  meta["patient_id"],
                        "subtype_code": meta["subtype_code"],
                        "subtype_name": meta["subtype_name"],
                        "magnification": meta["magnification"],
                        "width":       w,
                        "height":      h,
                        "channels":    channels,
                        "file_hash":   fhash,
                        "is_duplicate": is_dup,
                    })

                    stats["valid_images"] += 1
                    stats[class_name]     += 1

                    sub = meta["subtype_name"]
                    stats["subtypes"][sub] = stats["subtypes"].get(sub, 0) + 1

                    mag = meta["magnification"]
                    stats["magnifications"][mag] = stats["magnifications"].get(mag, 0) + 1

                except (UnidentifiedImageError, OSError, Exception) as e:
                    logger.warning("Skipping bad image: %s — %s", fp.name, e)
                    stats["corrupted_or_unreadable"] += 1

    stats["duplicates"] = dup_count
    df = pd.DataFrame(records)
    if len(df) > 0:
        stats["unique_patients"] = df["patient_id"].nunique()

    logger.info(
        "Dataset: %d valid (%d benign, %d malignant), %d patients, %d dupes, %d corrupted",
        stats["valid_images"], stats["benign"], stats["malignant"],
        stats["unique_patients"], stats["duplicates"], stats["corrupted_or_unreadable"],
    )
    return df, stats


def split_dataset(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio:   float = 0.15,
    test_ratio:  float = 0.15,
    random_state: int  = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Patient-level stratified split - no patient appears in more than one split.
    This is critical for histopathology because multiple slides from the same patient
    look very similar and would cause data leakage if split at image level.
    """
    if len(df) == 0:
        raise ValueError("Empty DataFrame - nothing to split.")

    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-4, "Ratios must sum to 1.0"

    n_patients = df["patient_id"].nunique()

    if n_patients > 10 and n_patients < len(df):
        logger.info("Patient-level split across %d patients.", n_patients)

        # one row per patient, with their label
        per_patient = df.groupby("patient_id")["label"].agg(lambda x: x.iloc[0]).reset_index()

        train_pts, rest = train_test_split(
            per_patient,
            test_size=(val_ratio + test_ratio),
            stratify=per_patient["label"],
            random_state=random_state,
        )

        rel_test = test_ratio / (val_ratio + test_ratio)
        val_pts, test_pts = train_test_split(
            rest,
            test_size=rel_test,
            stratify=rest["label"],
            random_state=random_state,
        )

        train_df = df[df["patient_id"].isin(train_pts["patient_id"])].copy()
        val_df   = df[df["patient_id"].isin(val_pts["patient_id"])].copy()
        test_df  = df[df["patient_id"].isin(test_pts["patient_id"])].copy()

    else:
        logger.info("Image-level stratified split (%d images).", len(df))
        train_df, rest = train_test_split(df, test_size=(val_ratio + test_ratio),
                                          stratify=df["label"], random_state=random_state)
        rel_test = test_ratio / (val_ratio + test_ratio)
        val_df, test_df = train_test_split(rest, test_size=rel_test,
                                           stratify=rest["label"], random_state=random_state)

    train_df = train_df.reset_index(drop=True)
    val_df   = val_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    # make sure there's no patient overlap between train and test
    overlap = set(train_df["patient_id"]) & set(test_df["patient_id"])
    assert len(overlap) == 0, f"Patient leakage detected: {overlap}"

    logger.info("Split done: Train=%d, Val=%d, Test=%d (zero leakage verified)",
                len(train_df), len(val_df), len(test_df))
    return train_df, val_df, test_df


def load_and_preprocess_single_image(
    image_path_or_bytes,
    target_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
) -> np.ndarray:
    """
    Loads a single image for inference.
    Returns shape (1, H, W, 3), float32 in [0, 1].
    Handles file paths, file objects and PIL images.
    """
    try:
        if isinstance(image_path_or_bytes, (str, Path)):
            p = Path(image_path_or_bytes)
            if not p.exists():
                raise FileNotFoundError(f"Image not found: {p}")
            if p.stat().st_size == 0:
                raise ValueError(f"Empty file: {p}")
            img = Image.open(p)
        else:
            img = Image.open(image_path_or_bytes)

        if img.mode != "RGB":
            img = img.convert("RGB")

        img = img.resize(target_size, Image.Resampling.LANCZOS)
        arr = np.array(img, dtype=np.float32) / 255.0
        return np.expand_dims(arr, axis=0)

    except Exception as e:
        logger.error("Failed to load image: %s", e)
        raise
