"""
Evaluation Rigor Module:
- Validation-only threshold selection (Youden's J & Sensitivity >= 0.90 target)
- Patient-level 95% bootstrap confidence intervals
- Calibration curve plot
- Per-magnification metrics breakdown
- 5-fold patient-level StratifiedGroupKFold cross-validation
- Saves structured output to models/results.json
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.predict import load_classification_model, preprocess_for_inference

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def select_threshold_sensitivity_target(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    target_sensitivity: float = 0.90,
) -> Dict[str, float]:
    """
    Chooses the highest decision threshold on validation data that still achieves
    at least `target_sensitivity`, maximizing specificity under the sensitivity constraint.
    """
    if len(np.unique(y_true)) < 2:
        return {"threshold": 0.5, "val_sensitivity": 0.0, "val_specificity": 0.0}

    fpr, tpr, thresholds = roc_curve(y_true, y_probs)
    valid_indices = np.where(tpr >= target_sensitivity)[0]
    if len(valid_indices) == 0:
        # Fallback to highest sensitivity available (lowest finite threshold)
        best_idx = int(np.argmax(tpr))
    else:
        # Among thresholds meeting sensitivity target, pick highest specificity (lowest FPR)
        best_idx = int(valid_indices[np.argmin(fpr[valid_indices])])

    chosen = float(thresholds[best_idx])
    if not np.isfinite(chosen):
        chosen = 0.5
    chosen = float(np.clip(chosen, 0.05, 0.95))
    return {
        "threshold": round(chosen, 4),
        "val_sensitivity": round(float(tpr[best_idx]), 4),
        "val_specificity": round(float(1.0 - fpr[best_idx]), 4),
    }


def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    y_pred = (y_probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float((tp + tn) / len(y_true)) if len(y_true) else 0.0,
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probs)) if len(np.unique(y_true)) > 1 else 0.0,
        "pr_auc": float(average_precision_score(y_true, y_probs)) if len(np.unique(y_true)) > 1 else 0.0,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def patient_bootstrap_ci(
    df: pd.DataFrame,
    y_probs: np.ndarray,
    threshold: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """
    Computes 95% bootstrap confidence intervals by resampling at the patient level
    (preserving intra-patient correlation).
    """
    rng = np.random.default_rng(seed)
    work = df.copy().reset_index(drop=True)
    work["_prob"] = y_probs

    patients = work["patient_id"].unique()
    patient_groups = {pid: work[work["patient_id"] == pid] for pid in patients}

    metric_names = ["accuracy", "sensitivity", "specificity", "precision", "f1", "roc_auc", "pr_auc"]
    samples: Dict[str, List[float]] = {m: [] for m in metric_names}

    for _ in range(n_boot):
        sampled_pids = rng.choice(patients, size=len(patients), replace=True)
        boot_df = pd.concat([patient_groups[pid] for pid in sampled_pids], ignore_index=True)
        yb = boot_df["label"].values.astype(int)
        pb = boot_df["_prob"].values.astype(float)
        if len(np.unique(yb)) < 2:
            continue
        m = compute_metrics_at_threshold(yb, pb, threshold)
        for name in metric_names:
            samples[name].append(m[name])

    point = compute_metrics_at_threshold(work["label"].values.astype(int), y_probs, threshold)
    summary: Dict[str, Dict[str, float]] = {}
    for name in metric_names:
        vals = np.array(samples[name]) if samples[name] else np.array([point[name]])
        summary[name] = {
            "value": round(float(point[name]), 4),
            "ci_low": round(float(np.percentile(vals, 2.5)), 4),
            "ci_high": round(float(np.percentile(vals, 97.5)), 4),
        }
    return summary


def plot_calibration_curve(y_true: np.ndarray, y_probs: np.ndarray, save_path: Path) -> None:
    """Saves a reliability / calibration diagram for predicted probabilities."""
    prob_true, prob_pred = calibration_curve(y_true, y_probs, n_bins=8, strategy="quantile")
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    plt.plot(prob_pred, prob_true, "s-", color="#2563eb", lw=2, label="CNN Sigmoid Output")
    plt.xlabel("Mean Predicted Score")
    plt.ylabel("Fraction of Positives (Malignant)")
    plt.title("Probability Calibration Curve (Test Set)", fontsize=11, fontweight="bold")
    plt.legend(loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def compute_per_magnification_metrics(
    df: pd.DataFrame,
    y_probs: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    work = df.copy().reset_index(drop=True)
    work["_prob"] = y_probs
    results: Dict[str, Any] = {}
    for mag in ["40X", "100X", "200X", "400X"]:
        sub = work[work["magnification"].astype(str).str.upper() == mag]
        if len(sub) == 0:
            results[mag] = {"samples": 0, "available": False}
            continue
        m = compute_metrics_at_threshold(sub["label"].values.astype(int), sub["_prob"].values, threshold)
        results[mag] = {
            "samples": int(len(sub)),
            "patients": int(sub["patient_id"].nunique()),
            "available": True,
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()},
        }
    return results


def build_patient_cv_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Generates `n_splits` patient-isolated folds using StratifiedGroupKFold.
    Asserts zero patient overlap between train and validation folds.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    for train_idx, val_idx in sgkf.split(df, df["label"], groups=df["patient_id"]):
        tr = df.iloc[train_idx].reset_index(drop=True)
        va = df.iloc[val_idx].reset_index(drop=True)
        overlap = set(tr["patient_id"]) & set(va["patient_id"])
        assert len(overlap) == 0, f"Patient overlap in CV fold: {overlap}"
        folds.append((tr, va))
    return folds


def _predict_df(model, df: pd.DataFrame, target_size: Tuple[int, int] = (160, 160)) -> np.ndarray:
    tensors = []
    for _, row in df.iterrows():
        with Image.open(row["file_path"]) as img:
            tensors.append(preprocess_for_inference(img, target_size=target_size)[0])
    arr = np.stack(tensors, axis=0)
    return model.predict(arr, batch_size=32, verbose=0).flatten()


def run_full_evaluation(models_dir: Path = MODELS_DIR, run_cv: bool = False) -> Dict[str, Any]:
    """
    Runs complete evaluation on the saved model & splits and writes models/results.json.
    Threshold selection uses ONLY val_split.csv; test_split.csv is used strictly for final reporting.
    """
    val_df = pd.read_csv(models_dir / "val_split.csv")
    test_df = pd.read_csv(models_dir / "test_split.csv")
    model = load_classification_model(str(models_dir / "cancer_cnn.keras"))
    input_shape = tuple(model.input_shape[1:3])

    val_probs = _predict_df(model, val_df, target_size=input_shape)
    test_probs = _predict_df(model, test_df, target_size=input_shape)
    val_true = val_df["label"].values.astype(int)
    test_true = test_df["label"].values.astype(int)

    # 1. Validation-only threshold selection (Sensitivity >= 0.90 target vs Youden's J)
    sens_sel = select_threshold_sensitivity_target(val_true, val_probs, target_sensitivity=0.90)
    fpr_v, tpr_v, thr_v = roc_curve(val_true, val_probs)
    youden_thr = float(np.clip(thr_v[np.argmax(tpr_v - fpr_v)], 0.05, 0.95))

    # 2. Test metrics + 95% patient-level bootstrap CIs at both thresholds
    ci_youden = patient_bootstrap_ci(test_df, test_probs, threshold=youden_thr, n_boot=1000)
    ci_sens90 = patient_bootstrap_ci(test_df, test_probs, threshold=sens_sel["threshold"], n_boot=1000)

    # 3. Calibration curve plot
    plot_calibration_curve(test_true, test_probs, models_dir / "calibration_curve.png")

    # 4. Per-magnification metrics
    per_mag = compute_per_magnification_metrics(test_df, test_probs, threshold=youden_thr)

    results: Dict[str, Any] = {
        "model_path": "models/cancer_cnn.keras",
        "input_size": list(input_shape),
        "test_samples": int(len(test_df)),
        "test_patients": int(test_df["patient_id"].nunique()),
        "threshold_selection_on_val": {
            "youdens_j_threshold": round(youden_thr, 4),
            "sensitivity_target_090": sens_sel,
        },
        "test_metrics_youden_ci95": ci_youden,
        "test_metrics_sensitivity90_ci95": ci_sens90,
        "per_magnification": per_mag,
        "cross_validation": {"available": False, "note": "Run with --cv to execute 5-fold patient CV."},
    }

    if run_cv:
        from src.preprocess import scan_and_validate_dataset
        from src.train import build_improved_cnn, create_tf_dataset
        full_df, _ = scan_and_validate_dataset(str(PROJECT_ROOT / "dataset"))
        folds = build_patient_cv_folds(full_df, n_splits=5)
        fold_aucs, fold_accs = [], []
        for idx, (tr_f, va_f) in enumerate(folds, 1):
            logger.info("Running 5-fold CV fold %d/5 (Train=%d, Val=%d)...", idx, len(tr_f), len(va_f))
            tr_ds = create_tf_dataset(tr_f, batch_size=32, img_size=input_shape, is_training=True)
            m_cv = build_improved_cnn(input_shape=(input_shape[0], input_shape[1], 3), learning_rate=1e-3)
            nb = (tr_f["label"] == 0).sum()
            nm = (tr_f["label"] == 1).sum()
            cw = {0: float(len(tr_f) / (2.0 * nb)), 1: float(len(tr_f) / (2.0 * nm))}
            m_cv.fit(tr_ds, epochs=6, class_weight=cw, verbose=0)
            vp = _predict_df(m_cv, va_f, target_size=input_shape)
            vt = va_f["label"].values.astype(int)
            fold_aucs.append(float(roc_auc_score(vt, vp)))
            fold_accs.append(float(accuracy_score(vt, (vp >= 0.5).astype(int))))
        results["cross_validation"] = {
            "available": True,
            "n_splits": 5,
            "epochs_per_fold": 6,
            "fold_roc_aucs": [round(x, 4) for x in fold_aucs],
            "mean_roc_auc": round(float(np.mean(fold_aucs)), 4),
            "std_roc_auc": round(float(np.std(fold_aucs)), 4),
            "mean_accuracy": round(float(np.mean(fold_accs)), 4),
            "std_accuracy": round(float(np.std(fold_accs)), 4),
        }

    with open(models_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved evaluation results to %s", models_dir / "results.json")
    return results


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", action="store_true", help="Also run 5-fold patient-level StratifiedGroupKFold CV")
    args = parser.parse_args()
    run_full_evaluation(run_cv=args.cv)
