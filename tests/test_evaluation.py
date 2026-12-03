"""
Unit tests for evaluation rigor:
- 5-fold StratifiedGroupKFold patient-level CV (zero patient overlap)
- Patient-level bootstrap 95% confidence intervals
- Validation-only sensitivity >= 0.90 threshold selection
"""

import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import (
    build_patient_cv_folds,
    patient_bootstrap_ci,
    select_threshold_sensitivity_target,
)
from src.preprocess import scan_and_validate_dataset


class TestEvaluationRigor(unittest.TestCase):
    def test_five_fold_patient_cv_zero_overlap(self):
        df, stats = scan_and_validate_dataset(str(PROJECT_ROOT / "dataset"))
        self.assertGreater(stats["valid_images"], 0)
        folds = build_patient_cv_folds(df, n_splits=5)
        self.assertEqual(len(folds), 5)
        for tr_df, va_df in folds:
            overlap = set(tr_df["patient_id"]) & set(va_df["patient_id"])
            self.assertEqual(len(overlap), 0, f"Patient overlap found in CV fold: {overlap}")

    def test_bootstrap_ci_bounds(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({
            "patient_id": [f"P{i // 3}" for i in range(60)],
            "label": [0 if (i // 3) % 2 == 0 else 1 for i in range(60)],
        })
        probs = np.where(df["label"] == 1, rng.uniform(0.6, 0.95, 60), rng.uniform(0.05, 0.45, 60))
        ci = patient_bootstrap_ci(df, probs, threshold=0.5, n_boot=100)
        for key in ("accuracy", "sensitivity", "specificity", "roc_auc", "pr_auc"):
            self.assertIn(key, ci)
            self.assertLessEqual(ci[key]["ci_low"], ci[key]["value"])
            self.assertLessEqual(ci[key]["value"], ci[key]["ci_high"])

    def test_sensitivity_target_threshold_selection(self):
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_probs = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.5, 0.7, 0.8, 0.85, 0.9])
        res = select_threshold_sensitivity_target(y_true, y_probs, target_sensitivity=0.90)
        self.assertGreaterEqual(res["val_sensitivity"], 0.90)
        self.assertGreater(res["threshold"], 0.0)
        self.assertLess(res["threshold"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
