"""
Automated Test Suite for Cancer Image Classification System
Validates Step 9: Complete Project Testing Requirements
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
from src.preprocess import scan_and_validate_dataset, split_dataset


class TestCancerClassificationSystem(unittest.TestCase):
    """Rigorous tests covering all 8 validation scenarios."""

    @classmethod
    def setUpClass(cls):
        cls.models_dir = PROJECT_ROOT / "models"
        cls.dataset_dir = PROJECT_ROOT / "dataset"
        cls.test_artifacts_dir = PROJECT_ROOT / "tests" / "test_data"
        cls.test_artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Create corrupted image file (truncated bytes)
        cls.corrupted_file = cls.test_artifacts_dir / "corrupted_sample.png"
        with open(cls.corrupted_file, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + b"\x00" * 20)  # Incomplete PNG chunk

        # Create unsupported text file disguised as image
        cls.text_file = cls.test_artifacts_dir / "unsupported_doc.txt"
        with open(cls.text_file, "w") as f:
            f.write("This is a plain text file, not a histopathology slide.")

        # Create 0-byte file
        cls.empty_file = cls.test_artifacts_dir / "empty_file.png"
        with open(cls.empty_file, "wb") as f:
            pass

        # Create very large valid test image
        cls.large_image_file = cls.test_artifacts_dir / "large_slide.png"
        large_img = Image.fromarray(np.random.randint(100, 200, (2000, 2000, 3), dtype=np.uint8))
        large_img.save(cls.large_image_file)

        # Locate an authentic sample image from dataset
        cls.sample_benign = next((cls.dataset_dir / "benign").glob("*.png"), None)
        cls.sample_malignant = next((cls.dataset_dir / "malignant").glob("*.png"), None)

    # ----------------------------------------------------
    # Test 1: Valid image prediction
    # ----------------------------------------------------
    def test_01_valid_image_prediction(self):
        """Expected: Model returns structured prediction without mock data."""
        self.assertIsNotNone(self.sample_benign, "Benign dataset slide required")
        model_path = self.models_dir / "cancer_cnn.keras"
        if not model_path.exists():
            self.skipTest("Trained model not yet present on disk")

        result = predict_cancer(self.sample_benign, model_path=str(model_path))
        self.assertIn(result["prediction"], ["Benign", "Malignant"])
        self.assertGreaterEqual(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertAlmostEqual(
            result["malignant_probability"] + result["benign_probability"], 1.0, places=2
        )
        self.assertIn("FOR RESEARCH & EDUCATIONAL USE ONLY", result["disclaimer"])

    # ----------------------------------------------------
    # Test 2: Unsupported file format
    # ----------------------------------------------------
    def test_02_unsupported_file_format(self):
        """Expected: Clear validation error raised on non-image file."""
        with self.assertRaises(ImageValidationError):
            validate_image_input(self.text_file)

    # ----------------------------------------------------
    # Test 3: Corrupted image handling
    # ----------------------------------------------------
    def test_03_corrupted_image_handling(self):
        """Expected: System safely catches corrupted image without crashing."""
        with self.assertRaises(ImageValidationError):
            validate_image_input(self.corrupted_file)

    # ----------------------------------------------------
    # Test 4: Empty (0-byte) file handling
    # ----------------------------------------------------
    def test_04_empty_file_handling(self):
        """Expected: System safely rejects 0-byte file."""
        with self.assertRaises(ImageValidationError):
            validate_image_input(self.empty_file)

    # ----------------------------------------------------
    # Test 5: Very large image safe handling
    # ----------------------------------------------------
    def test_05_very_large_image_handling(self):
        """Expected: High-resolution slide is safely validated and preprocessed."""
        validated_img = validate_image_input(self.large_image_file)
        self.assertEqual(validated_img.size, (2000, 2000))

    # ----------------------------------------------------
    # Test 6: Missing model file
    # ----------------------------------------------------
    def test_06_missing_model_file(self):
        """Expected: Clear ModelNotFoundError when model file is missing."""
        with self.assertRaises(ModelNotFoundError):
            predict_cancer(self.sample_benign, model_path="models/non_existent_model_file.keras")

    # ----------------------------------------------------
    # Test 7: Deterministic reproducibility
    # ----------------------------------------------------
    def test_07_deterministic_reproducibility(self):
        """Expected: Same input produces consistent identical output."""
        model_path = self.models_dir / "cancer_cnn.keras"
        if not model_path.exists():
            self.skipTest("Trained model not yet present on disk")

        res1 = predict_cancer(self.sample_benign, model_path=str(model_path))
        res2 = predict_cancer(self.sample_benign, model_path=str(model_path))

        self.assertEqual(res1["prediction"], res2["prediction"])
        self.assertEqual(res1["malignant_probability"], res2["malignant_probability"])
        self.assertEqual(res1["benign_probability"], res2["benign_probability"])

    # ----------------------------------------------------
    # Test 8: Dataset split patient isolation (No Data Leakage)
    # ----------------------------------------------------
    def test_08_dataset_split_no_leakage(self):
        """Expected: Zero patient overlap between training and test sets."""
        df, stats = scan_and_validate_dataset(str(self.dataset_dir))
        self.assertGreater(stats["valid_images"], 0)
        train_df, val_df, test_df = split_dataset(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
        train_patients = set(train_df["patient_id"])
        test_patients = set(test_df["patient_id"])
        overlap = train_patients.intersection(test_patients)
        self.assertEqual(len(overlap), 0, f"Detected patient leakage across splits: {overlap}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

