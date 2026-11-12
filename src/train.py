"""
CNN Architecture Experiments, Balanced Training Pipeline, and Comprehensive Evaluation
Cancer Image Classification System (Trained Strictly from Scratch - No Pretrained Weights)
"""

import os
import sys
import json
import random
import argparse
import logging
from pathlib import Path
from typing import Tuple, Dict, Any, Optional

# Ensure workspace root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    f1_score
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Enforce reproducible random seeds
def set_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.random.set_seed(seed)

set_seeds(42)

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

from src.preprocess import scan_and_validate_dataset, split_dataset, DEFAULT_IMG_SIZE


# --------------------------------------------------------------------------
# Multi-Architecture Definitions (All Randomly Initialized - Scratch Only)
# --------------------------------------------------------------------------

def build_baseline_cnn(input_shape: Tuple[int, int, int] = (224, 224, 3), learning_rate: float = 1e-4) -> tf.keras.Model:
    """3-Stage Baseline CNN with MaxPooling and Dropout."""
    model = models.Sequential(name="Baseline_ConvNet_Scratch")
    model.add(layers.Input(shape=input_shape))
    
    # Block 1
    model.add(layers.Conv2D(32, (3, 3), padding="same", activation="relu", kernel_initializer="he_normal"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.20))
    
    # Block 2
    model.add(layers.Conv2D(64, (3, 3), padding="same", activation="relu", kernel_initializer="he_normal"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Block 3
    model.add(layers.Conv2D(128, (3, 3), padding="same", activation="relu", kernel_initializer="he_normal"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.30))
    
    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation="relu", kernel_initializer="he_normal"))
    model.add(layers.Dropout(0.40))
    model.add(layers.Dense(1, activation="sigmoid"))
    
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model


def build_multistage_cnn(input_shape: Tuple[int, int, int] = (224, 224, 3), learning_rate: float = 1e-4) -> tf.keras.Model:
    """
    Primary Multi-Stage Deep CNN with BatchNormalization, GlobalAveragePooling,
    and Grad-CAM compatibility (trained strictly from scratch).
    """
    model = models.Sequential(name="MultiStage_Histopathology_CNN")
    model.add(layers.Input(shape=input_shape))

    # Stage 1: Cellular boundaries and texture
    model.add(layers.Conv2D(32, (3, 3), padding="same", kernel_initializer="he_normal", name="conv1_1"))
    model.add(layers.BatchNormalization(name="bn1_1"))
    model.add(layers.Activation("relu", name="relu1_1"))
    model.add(layers.Conv2D(32, (3, 3), padding="same", kernel_initializer="he_normal", name="conv1_2"))
    model.add(layers.BatchNormalization(name="bn1_2"))
    model.add(layers.Activation("relu", name="relu1_2"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name="pool1"))
    model.add(layers.Dropout(0.20, name="drop1"))

    # Stage 2: Nuclear morphology & chromatin density
    model.add(layers.Conv2D(64, (3, 3), padding="same", kernel_initializer="he_normal", name="conv2_1"))
    model.add(layers.BatchNormalization(name="bn2_1"))
    model.add(layers.Activation("relu", name="relu2_1"))
    model.add(layers.Conv2D(64, (3, 3), padding="same", kernel_initializer="he_normal", name="conv2_2"))
    model.add(layers.BatchNormalization(name="bn2_2"))
    model.add(layers.Activation("relu", name="relu2_2"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name="pool2"))
    model.add(layers.Dropout(0.25, name="drop2"))

    # Stage 3: Glandular & tubular tissue pattern
    model.add(layers.Conv2D(128, (3, 3), padding="same", kernel_initializer="he_normal", name="conv3_1"))
    model.add(layers.BatchNormalization(name="bn3_1"))
    model.add(layers.Activation("relu", name="relu3_1"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name="pool3"))
    model.add(layers.Dropout(0.30, name="drop3"))

    # Stage 4: High-level architectural representation
    model.add(layers.Conv2D(256, (3, 3), padding="same", kernel_initializer="he_normal", name="conv4_1"))
    model.add(layers.BatchNormalization(name="bn4_1"))
    model.add(layers.Activation("relu", name="relu4_1"))
    model.add(layers.GlobalAveragePooling2D(name="gap"))

    # Classification Head
    model.add(layers.Dense(128, kernel_initializer="he_normal", name="dense1"))
    model.add(layers.BatchNormalization(name="bn_dense"))
    model.add(layers.Activation("relu", name="relu_dense"))
    model.add(layers.Dropout(0.40, name="drop_dense"))
    model.add(layers.Dense(1, activation="sigmoid", name="output_sigmoid"))

    optimizer = optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )
    return model


def build_residual_scratch_cnn(input_shape: Tuple[int, int, int] = (224, 224, 3), learning_rate: float = 1e-4) -> tf.keras.Model:
    """Custom Residual Network built strictly from scratch (no ImageNet weights)."""
    inputs = layers.Input(shape=input_shape)
    
    x = layers.Conv2D(32, (3, 3), padding="same", kernel_initializer="he_normal")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    
    # Residual Block 1
    res = x
    x = layers.Conv2D(32, (3, 3), padding="same", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, (3, 3), padding="same", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.add([x, res])
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # Residual Block 2
    res = layers.Conv2D(64, (1, 1), padding="same")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3, 3), padding="same", kernel_initializer="he_normal")(x)
    x = layers.BatchNormalization()(x)
    x = layers.add([x, res])
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.GlobalAveragePooling2D(name="conv_res_final")(x)
    x = layers.Dense(64, activation="relu", kernel_initializer="he_normal")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name="Residual_ConvNet_Scratch")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
    )
    return model


# --------------------------------------------------------------------------
# Dataset Pipeline
# --------------------------------------------------------------------------

def _parse_image(file_path: tf.Tensor, label: tf.Tensor, img_size: Tuple[int, int]):
    raw = tf.io.read_file(file_path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, img_size)
    img = tf.cast(img, tf.float32) / 255.0
    img.set_shape([img_size[0], img_size[1], 3])
    label.set_shape([])
    return img, label


def create_tf_dataset(
    df: pd.DataFrame,
    batch_size: int = 16,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
    is_training: bool = False,
    shuffle_buffer: int = 1000
) -> tf.data.Dataset:
    file_paths = df["file_path"].values
    labels = df["label"].values.astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))

    if is_training:
        ds = ds.shuffle(buffer_size=min(len(df), shuffle_buffer))

    ds = ds.map(lambda p, l: _parse_image(p, l, img_size), num_parallel_calls=tf.data.AUTOTUNE)

    if is_training:
        data_augmentation = tf.keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10)
        ], name="train_augmentation")

        ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds


# --------------------------------------------------------------------------
# Training & Experiment Workflow
# --------------------------------------------------------------------------

def train_model(
    dataset_dir: str = "dataset",
    models_dir: str = "models",
    epochs: int = 14,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    architecture: str = "multistage"
) -> Dict[str, Any]:
    """
    Executes reproducible, balanced training for scratch CNN:
    1. Scans authentic BreaKHis slides with metadata.
    2. Performs patient-level stratified splitting (Zero leakage).
    3. Computes balanced class weights to address 70/30 class imbalance.
    4. Trains CNN with EarlyStopping, Checkpoint, and ReduceLROnPlateau.
    5. Evaluates model on untouched test set with ROC and PR curves.
    """
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    best_model_path = models_path / "cancer_cnn.keras"

    # Step 1: Scan and validate
    df, stats = scan_and_validate_dataset(dataset_dir)
    if stats["valid_images"] == 0:
        raise RuntimeError("No valid images found in dataset directory.")

    # Step 2: Patient-level split
    train_df, val_df, test_df = split_dataset(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    train_df.to_csv(models_path / "train_split.csv", index=False)
    val_df.to_csv(models_path / "val_split.csv", index=False)
    test_df.to_csv(models_path / "test_split.csv", index=False)

    # Step 3: Compute Balanced Class Weights
    num_benign = (train_df["label"] == 0).sum()
    num_malignant = (train_df["label"] == 1).sum()
    total_train = len(train_df)
    weight_benign = total_train / (2.0 * num_benign)
    weight_malignant = total_train / (2.0 * num_malignant)
    class_weights = {0: float(weight_benign), 1: float(weight_malignant)}
    logger.info("Class weights computed: Benign(0)=%.3f, Malignant(1)=%.3f", weight_benign, weight_malignant)

    # Step 4: Create tf.data pipelines
    train_ds = create_tf_dataset(train_df, batch_size=batch_size, is_training=True)
    val_ds = create_tf_dataset(val_df, batch_size=batch_size, is_training=False)

    # Step 5: Instantiate Architecture
    if architecture == "baseline":
        model = build_baseline_cnn(learning_rate=learning_rate)
    elif architecture == "residual":
        model = build_residual_scratch_cnn(learning_rate=learning_rate)
    else:
        model = build_multistage_cnn(learning_rate=learning_rate)

    model.summary(print_fn=logger.info)

    # Callbacks
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    )
    checkpoint = callbacks.ModelCheckpoint(
        filepath=str(best_model_path),
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )

    logger.info("Starting CNN training for %d epochs with balanced class weights...", epochs)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=[early_stop, checkpoint, reduce_lr]
    )

    # Save training curves
    plot_and_save_training_curves(history.history, models_path / "training_curves.png")
    with open(models_path / "training_history.json", "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    # Step 6: Test Set Evaluation & Curves
    logger.info("Evaluating model on independent held-out test set...")
    test_metrics = evaluate_held_out_test(model, test_df, models_path)

    return {
        "status": "success",
        "best_model_path": str(best_model_path),
        "history": history.history,
        "test_metrics": test_metrics,
        "class_weights": class_weights
    }


def evaluate_held_out_test(model: tf.keras.Model, test_df: pd.DataFrame, output_dir: Path) -> Dict[str, Any]:
    """
    Evaluates on independent test set and generates:
    - ROC Curve with AUC score
    - Precision-Recall Curve with Average Precision (AP)
    - Confusion Matrix Heatmap
    - Specificity, Sensitivity/Recall, Precision, Accuracy, F1-Score
    - False Negatives and False Positives breakdown
    """
    test_ds = create_tf_dataset(test_df, batch_size=16, is_training=False)
    test_x = test_ds.map(lambda x, y: x)

    y_pred_probs = model.predict(test_x, verbose=1).flatten()
    y_true = test_df["label"].values.astype(int)

    # Decision Threshold
    optimal_threshold = 0.50
    y_pred = (y_pred_probs >= optimal_threshold).astype(int)

    # Metrics
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    accuracy = float((tp + tn) / len(y_true)) if len(y_true) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(2 * (precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    auc = float(roc_auc_score(y_true, y_pred_probs)) if len(np.unique(y_true)) > 1 else 0.0
    ap = float(average_precision_score(y_true, y_pred_probs)) if len(np.unique(y_true)) > 1 else 0.0

    eval_results = {
        "test_samples": int(len(y_true)),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall_sensitivity": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "average_precision": round(ap, 4),
        "optimal_threshold": optimal_threshold,
        "true_negatives_benign": int(tn),
        "false_positives": int(fp),
        "false_negatives_malignant_missed": int(fn),
        "true_positives_malignant": int(tp),
        "oncology_risk_note": (
            f"Evaluated on {len(y_true)} untouched biopsy slices across independent patients. "
            f"False Negatives ({fn}) represent missed carcinomas. Specificity ({specificity*100:.1f}%) "
            f"measures accurate recognition of benign tissue."
        )
    }

    # Save metrics JSON
    with open(output_dir / "evaluation_metrics.json", "w") as f:
        json.dump(eval_results, f, indent=2)

    # 1. Confusion Matrix Plot
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign (Pred)", "Malignant (Pred)"],
        yticklabels=["Benign (True)", "Malignant (True)"]
    )
    plt.title(f"Test Set Confusion Matrix (Threshold = {optimal_threshold})", fontsize=11, fontweight="bold")
    plt.ylabel("True Diagnosis")
    plt.xlabel("Model Classification")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    # 2. ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#1f77b4", lw=2.5, label=f"Scratch CNN (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1.5, label="Random Chance")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity / Recall)")
    plt.title("Receiver Operating Characteristic (ROC) Curve", fontsize=11, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=300)
    plt.close()

    # 3. Precision-Recall Curve Plot
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_pred_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(rec_curve, prec_curve, color="#2ca02c", lw=2.5, label=f"PR Curve (AP = {ap:.3f})")
    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision (Positive Predictive Value)")
    plt.title("Precision-Recall Curve", fontsize=11, fontweight="bold")
    plt.legend(loc="lower left")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / "pr_curve.png", dpi=300)
    plt.close()

    logger.info(
        "Test Evaluation Complete: Acc=%.4f, Sens=%.4f, Spec=%.4f, AUC=%.4f, FN=%d, FP=%d",
        accuracy, recall, specificity, auc, fn, fp
    )
    return eval_results


def plot_and_save_training_curves(history: Dict[str, list], save_path: Path):
    epochs_range = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs_range, history["loss"], label="Training Loss", color="#1f77b4", lw=2)
    if "val_loss" in history:
        axes[0].plot(epochs_range, history["val_loss"], label="Validation Loss", color="#ff7f0e", lw=2)
    axes[0].set_title("Cross-Entropy Loss vs. Epochs", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(epochs_range, history["accuracy"], label="Training Accuracy", color="#2ca02c", lw=2)
    if "val_accuracy" in history:
        axes[1].plot(epochs_range, history["val_accuracy"], label="Validation Accuracy", color="#d62728", lw=2)
    axes[1].set_title("Classification Accuracy vs. Epochs", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(loc="lower right")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info("Training curves saved to %s", save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Breast Cancer CNN from Scratch")
    parser.add_argument("--dataset_dir", type=str, default="dataset", help="Path to dataset directory")
    parser.add_argument("--models_dir", type=str, default="models", help="Directory to save models and metrics")
    parser.add_argument("--epochs", type=int, default=14, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate")
    parser.add_argument("--arch", type=str, default="multistage", choices=["multistage", "baseline", "residual"], help="CNN architecture")
    args = parser.parse_args()

    train_model(
        dataset_dir=args.dataset_dir,
        models_dir=args.models_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        architecture=args.arch
    )
