"""
Automated Test Suite for Cancer Image Classification System
Comprehensive verification covering robustness, data leakage, Grad-CAM, and clinical metadata.
"""

import os
import sys
import unittest
from pathlib import Path
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import (
    predict_cancer,
    validate_image_input,
    ImageValidationError,
    ModelNotFoundError,
    load_classification_model
)
from src.preprocess import (
    scan_and_validate_dataset,
    split_dataset,
    parse_breakhis_filename,
    calculate_file_hash
)
from src.gradcam import compute_gradcam_heatmap, generate_gradcam_overlay


class TestCancerClassificationSystem(unittest.TestCase):
    """Rigorous tests covering clinical AI robustness scenarios."""

    @classmethod
    def setUpClass(cls):
        cls.models_dir = PROJECT_ROOT / "models"
        cls.dataset_dir = PROJECT_ROOT / "dataset"
        cls.test_artifacts_dir = PROJECT_ROOT / "tests" / "test_data"
        cls.test_artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Corrupted file
        cls.corrupted_file = cls.test_artifacts_dir / "corrupted_sample.png"
        with open(cls.corrupted_file, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)

        # Unsupported text file
        cls.text_file = cls.test_artifacts_dir / "unsupported_doc.txt"
        with open(cls.text_file, "w") as f:
            f.write("This is a plain text file, not a histopathology slide.")

        # Empty 0-byte file
        cls.empty_file = cls.test_artifacts_dir / "empty_file.png"
        with open(cls.empty_file, "wb") as f:
            pass

        # Large image file
        cls.large_image_file = cls.test_artifacts_dir / "large_slide.png"
        if not cls.large_image_file.exists():
            large_img = Image.fromarray(np.random.randint(100, 200, (1500, 1500, 3), dtype=np.uint8))
            large_img.save(cls.large_image_file)

        # Real samples
        cls.sample_benign = next((cls.dataset_dir / "benign").glob("*.png"), None)
        cls.sample_malignant = next((cls.dataset_dir / "malignant").glob("*.png"), None)

    # 1. Valid Image Prediction
    def test_01_valid_image_prediction(self):
        self.assertIsNotNone(self.sample_benign, "Benign dataset slide required")
        model_path = self.models_dir / "cancer_cnn.keras"
        if not model_path.exists():
            self.skipTest("Trained model not yet present on disk")

        result = predict_cancer(self.sample_benign, model_path=str(model_path))
        self.assertIn(result["prediction"], ["Benign", "Malignant"])
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertAlmostEqual(result["malignant_probability"] + result["benign_probability"], 1.0, places=2)
        self.assertIn("FOR RESEARCH & EDUCATIONAL USE ONLY", result["disclaimer"])

    # 2. Unsupported file
    def test_02_unsupported_file_format(self):
        with self.assertRaises(ImageValidationError):
            validate_image_input(self.text_file)

    # 3. Corrupted image
    def test_03_corrupted_image_handling(self):
        with self.assertRaises(ImageValidationError):
            validate_image_input(self.corrupted_file)

    # 4. Empty file
    def test_04_empty_file_handling(self):
        with self.assertRaises(ImageValidationError):
            validate_image_input(self.empty_file)

    # 5. Large image
    def test_05_very_large_image_handling(self):
        validated_img = validate_image_input(self.large_image_file)
        self.assertGreaterEqual(validated_img.size[0], 1000)
        self.assertGreaterEqual(validated_img.size[1], 1000)

    # 6. Missing model
    def test_06_missing_model_file(self):
        with self.assertRaises(ModelNotFoundError):
            predict_cancer(self.sample_benign, model_path="models/non_existent_model_file.keras")

    # 7. Determinism
    def test_07_deterministic_reproducibility(self):
        model_path = self.models_dir / "cancer_cnn.keras"
        if not model_path.exists():
            self.skipTest("Trained model not yet present on disk")

        res1 = predict_cancer(self.sample_benign, model_path=str(model_path))
        res2 = predict_cancer(self.sample_benign, model_path=str(model_path))
        self.assertEqual(res1["prediction"], res2["prediction"])
        self.assertEqual(res1["malignant_probability"], res2["malignant_probability"])

    # 8. Zero Patient Leakage
    def test_08_dataset_split_no_leakage(self):
        df, stats = scan_and_validate_dataset(str(self.dataset_dir))
        self.assertGreater(stats["valid_images"], 0)
        train_df, val_df, test_df = split_dataset(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
        train_patients = set(train_df["patient_id"])
        test_patients = set(test_df["patient_id"])
        overlap = train_patients.intersection(test_patients)
        self.assertEqual(len(overlap), 0, f"Detected patient leakage across splits: {overlap}")

    # 9. Grad-CAM generation and shape consistency
    def test_09_gradcam_generation(self):
        model_path = self.models_dir / "cancer_cnn.keras"
        if not model_path.exists():
            self.skipTest("Trained model not yet present on disk")

        result = predict_cancer(self.sample_benign, model_path=str(model_path), include_gradcam=True)
        self.assertTrue(result.get("gradcam_available"), "Grad-CAM should be successfully computed")
        self.assertIn("gradcam_heatmap", result)
        self.assertIn("gradcam_overlay", result)
        self.assertEqual(result["gradcam_overlay"].shape[2], 3)

    # 10. BreaKHis Metadata Parsing
    def test_10_breakhis_metadata_parsing(self):
        sample_name = "SOB_B_A-14-22549AB-100-002.png"
        meta = parse_breakhis_filename(sample_name)
        self.assertEqual(meta["patient_id"], "SOB_B_A-14-22549AB")
        self.assertEqual(meta["subtype_name"], "Adenosis")
        self.assertEqual(meta["magnification"], "100X")


if __name__ == "__main__":
    unittest.main(verbosity=2)
