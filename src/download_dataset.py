"""
BreaKHis Real Histopathology Dataset Downloader & Extractor
Downloads authentic microscopic breast cancer biopsy images from BreaKHis benchmark.
"""

import os
import io
import logging
from pathlib import Path
import pandas as pd
from PIL import Image

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATASET_URLS = [
    # Validation split (~78 MB, 146 authentic images)
    "https://huggingface.co/datasets/samydgr2/breakhis-100x/resolve/main/data/validation-00000-of-00001.parquet",
    # Test split (~332 MB, 625 authentic images)
    "https://huggingface.co/datasets/samydgr2/breakhis-100x/resolve/main/data/test-00000-of-00001.parquet"
]


def download_and_extract_breakhis(output_dir: str = "dataset", max_images_per_class: int = None):
    """
    Downloads BreaKHis parquet splits and writes real PNG slides to:
      - output_dir/benign/
      - output_dir/malignant/
    """
    base_dir = Path(output_dir)
    benign_dir = base_dir / "benign"
    malignant_dir = base_dir / "malignant"

    benign_dir.mkdir(parents=True, exist_ok=True)
    malignant_dir.mkdir(parents=True, exist_ok=True)

    counts = {"benign": 0, "malignant": 0, "skipped_or_corrupt": 0}

    for url_idx, url in enumerate(DATASET_URLS, 1):
        logger.info("Fetching BreaKHis benchmark partition %d/%d from: %s", url_idx, len(DATASET_URLS), url)
        try:
            df = pd.read_parquet(url)
            logger.info("Loaded parquet with %d images. Extracting to disk...", len(df))

            for idx, row in df.iterrows():
                try:
                    img_dict = row["image"]
                    raw_bytes = img_dict.get("bytes")
                    filename = img_dict.get("path")
                    label = int(row["label"])

                    if not raw_bytes or len(raw_bytes) == 0:
                        counts["skipped_or_corrupt"] += 1
                        continue

                    class_name = "malignant" if label == 1 else "benign"
                    target_folder = malignant_dir if label == 1 else benign_dir

                    if max_images_per_class and counts[class_name] >= max_images_per_class:
                        continue

                    # If filename not given, synthesize from label & idx
                    if not filename:
                        filename = f"breakhis_{class_name}_{url_idx}_{idx:04d}.png"

                    out_path = target_folder / filename

                    # Verify image before saving
                    with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                        pil_img.verify()

                    # Write bytes to disk
                    with open(out_path, "wb") as f:
                        f.write(raw_bytes)

                    counts[class_name] += 1

                except Exception as ex:
                    counts["skipped_or_corrupt"] += 1
                    logger.debug("Skipped slide %s: %s", idx, ex)

        except Exception as e:
            logger.error("Failed to load partition %s: %s", url, e)
            raise

    logger.info("=" * 60)
    logger.info("BreaKHis Dataset Extraction Completed:")
    logger.info("  Benign slides saved:    %d", counts["benign"])
    logger.info("  Malignant slides saved: %d", counts["malignant"])
    logger.info("  Total valid slides:     %d", counts["benign"] + counts["malignant"])
    logger.info("  Corrupt / skipped:      %d", counts["skipped_or_corrupt"])
    logger.info("=" * 60)
    return counts


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download and extract BreaKHis real dataset")
    parser.add_argument("--output_dir", type=str, default="dataset", help="Dataset directory")
    parser.add_argument("--limit_per_class", type=int, default=None, help="Optional image limit per class")
    args = parser.parse_args()

    download_and_extract_breakhis(output_dir=args.output_dir, max_images_per_class=args.limit_per_class)

