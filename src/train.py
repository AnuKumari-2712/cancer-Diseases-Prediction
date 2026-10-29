"""
CNN Model Architecture, Training Pipeline, and Test Set Evaluation
Cancer Image Classification System (Trained From Scratch - No Pretrained Weights)
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Tuple, Dict, Any

# Ensure workspace root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Lazy imports for TensorFlow to allow preprocessing imports without TF overhead
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks

from src.preprocess import scan_and_validate_dataset, split_dataset, DEFAULT_IMG_SIZE


def build_scratch_cnn(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    learning_rate: float = 1e-4
) -> tf.keras.Model:
    """
    Builds a custom multi-stage Convolutional Neural Network trained strictly from scratch.
    Rule: NO pretrained weights (VGG, ResNet, etc.) are used; weights are randomly initialized.
    
    Architecture:
    - Input: (224, 224, 3)
    - Stage 1: 2x Conv2D(32, 3x3) + BatchNorm + ReLU + MaxPool(2x2) + Dropout(0.20)
    - Stage 2: 2x Conv2D(64, 3x3) + BatchNorm + ReLU + MaxPool(2x2) + Dropout(0.25)
    - Stage 3: Conv2D(128, 3x3) + BatchNorm + ReLU + MaxPool(2x2) + Dropout(0.30)
    - Stage 4: Conv2D(256, 3x3) + BatchNorm + ReLU + GlobalAveragePooling2D
    - Classification Head: Dense(128) + BatchNorm + ReLU + Dropout(0.40) + Dense(1, sigmoid)
    """
    model = models.Sequential(name="Cancer_Histopathology_CNN_Scratch")

    # Input Layer
    model.add(layers.Input(shape=input_shape))

    # Stage 1: Low-level texture & edge feature extraction
    model.add(layers.Conv2D(32, (3, 3), padding="same", kernel_initializer="he_normal", name="conv1_1"))
    model.add(layers.BatchNormalization(name="bn1_1"))
    model.add(layers.Activation("relu", name="relu1_1"))
    model.add(layers.Conv2D(32, (3, 3), padding="same", kernel_initializer="he_normal", name="conv1_2"))
    model.add(layers.BatchNormalization(name="bn1_2"))
    model.add(layers.Activation("relu", name="relu1_2"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name="pool1"))
    model.add(layers.Dropout(0.20, name="drop1"))

    # Stage 2: Mid-level cellular morphology features
    model.add(layers.Conv2D(64, (3, 3), padding="same", kernel_initializer="he_normal", name="conv2_1"))
    model.add(layers.BatchNormalization(name="bn2_1"))
    model.add(layers.Activation("relu", name="relu2_1"))
    model.add(layers.Conv2D(64, (3, 3), padding="same", kernel_initializer="he_normal", name="conv2_2"))
    model.add(layers.BatchNormalization(name="bn2_2"))
    model.add(layers.Activation("relu", name="relu2_2"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name="pool2"))
    model.add(layers.Dropout(0.25, name="drop2"))

    # Stage 3: Higher-level tissue architectural patterns
    model.add(layers.Conv2D(128, (3, 3), padding="same", kernel_initializer="he_normal", name="conv3_1"))
    model.add(layers.BatchNormalization(name="bn3_1"))
    model.add(layers.Activation("relu", name="relu3_1"))
    model.add(layers.MaxPooling2D(pool_size=(2, 2), name="pool3"))
    model.add(layers.Dropout(0.30, name="drop3"))

    # Stage 4: Deep feature representation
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


def _parse_image(file_path: tf.Tensor, label: tf.Tensor, img_size: Tuple[int, int]):
    """Parses and rescales an image tensor."""
    raw = tf.io.read_file(file_path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, img_size)
    img = tf.cast(img, tf.float32) / 255.0
    img.set_shape([img_size[0], img_size[1], 3])
    label.set_shape([])
    return img, label


def create_tf_dataset(
    df: pd.DataFrame,
    batch_size: int = 32,
    img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
    is_training: bool = False,
    shuffle_buffer: int = 1000
) -> tf.data.Dataset:
    """Builds an optimized tf.data.Dataset pipeline with parallel loading and augmentation."""
    file_paths = df["file_path"].values
    labels = df["label"].values.astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices((file_paths, labels))

    if is_training:
        ds = ds.shuffle(buffer_size=min(len(df), shuffle_buffer))

    ds = ds.map(
        lambda p, l: _parse_image(p, l, img_size),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    if is_training:
        # Augmentation pipeline applied exclusively to training set
        data_augmentation = tf.keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10)
        ], name="train_augmentation")

        ds = ds.map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    ds = ds.batch(batch_size).prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds


def train_model(
    dataset_dir: str = "dataset",
    models_dir: str = "models",
    epochs: int = 25,
    batch_size: int = 32,
    learning_rate: float = 1e-4
) -> Dict[str, Any]:
    """
    Executes the complete training workflow:
    1. Scans and validates dataset.
    2. Splits dataset into train (70%), validation (15%), and test (15%).
    3. Builds CNN model from scratch (no pretrained weights).
    4. Trains with EarlyStopping and ModelCheckpoint.
    5. Evaluates on independent held-out test set.
    6. Saves model artifacts, training curves, and confusion matrix.
    """
    models_path = Path(models_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    best_model_path = models_path / "cancer_cnn.keras"

    # Step 1: Scan and validate
    df, stats = scan_and_validate_dataset(dataset_dir)
    if stats["valid_images"] == 0:
        raise RuntimeError("No valid images found in dataset directory.")

    # Step 2: Split
    train_df, val_df, test_df = split_dataset(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    
    # Save splits for reproducibility and independent test evaluation
    train_df.to_csv(models_path / "train_split.csv", index=False)
    val_df.to_csv(models_path / "val_split.csv", index=False)
    test_df.to_csv(models_path / "test_split.csv", index=False)

    # Step 3: Create Datasets
    train_ds = create_tf_dataset(train_df, batch_size=batch_size, is_training=True)
    val_ds = create_tf_dataset(val_df, batch_size=batch_size, is_training=False)
    test_ds = create_tf_dataset(test_df, batch_size=batch_size, is_training=False)

    # Step 4: Build Model from Scratch
    model = build_scratch_cnn(learning_rate=learning_rate)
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

    logger.info("Starting CNN training for %d epochs...", epochs)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[early_stop, checkpoint, reduce_lr]
    )

    # Save training history curves
    plot_and_save_training_curves(history.history, models_path / "training_curves.png")
    with open(models_path / "training_history.json", "w") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    # Step 5: Test Set Evaluation
    logger.info("Evaluating best model on independent held-out test set...")
    test_metrics = evaluate_held_out_test(model, test_df, models_path)

    return {
        "status": "success",
        "best_model_path": str(best_model_path),
        "history": history.history,
        "test_metrics": test_metrics
    }


def evaluate_held_out_test(model: tf.keras.Model, test_df: pd.DataFrame, output_dir: Path) -> Dict[str, Any]:
    """
    Evaluates the model on the untouched test set and computes:
    - Accuracy, Precision, Recall (Sensitivity), F1-Score, ROC-AUC
    - Confusion Matrix (TN, FP, FN, TP)
    - Detailed False Negative count (critical in oncology)
    """
    test_ds = create_tf_dataset(test_df, batch_size=32, is_training=False)
    test_x = test_ds.map(lambda x, y: x)
    
    # Predict probabilities on test set
    y_pred_probs = model.predict(test_x, verbose=1)
    y_pred = (y_pred_probs >= 0.5).astype(int).flatten()
    y_true = test_df["label"].values.astype(int)

    # Calculate metrics
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    accuracy = float((tp + tn) / len(y_true)) if len(y_true) > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    f1 = float(2 * (precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    auc = float(roc_auc_score(y_true, y_pred_probs)) if len(np.unique(y_true)) > 1 else 0.0

    eval_results = {
        "test_samples": int(len(y_true)),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall_sensitivity": round(recall, 4),
        "specificity": round(specificity, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "true_negatives_benign": int(tn),
        "false_positives": int(fp),
        "false_negatives_malignant_missed": int(fn),
        "true_positives_malignant": int(tp),
        "oncology_risk_note": (
            f"False Negatives ({fn}) represent cancerous cases classified as benign. "
            "In clinical workflows, minimizing False Negatives is prioritized."
        )
    }

    # Save metrics JSON
    with open(output_dir / "evaluation_metrics.json", "w") as f:
        json.dump(eval_results, f, indent=2)

    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Benign (Pred)", "Malignant (Pred)"],
        yticklabels=["Benign (True)", "Malignant (True)"]
    )
    plt.title("Untouched Test Set Confusion Matrix")
    plt.ylabel("True Class")
    plt.xlabel("Predicted Class")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    logger.info("Test Evaluation: Accuracy=%.4f, Precision=%.4f, Recall=%.4f, FN=%d", accuracy, precision, recall, fn)
    return eval_results


def plot_and_save_training_curves(history: Dict[str, list], save_path: Path):
    """Plots and saves loss and accuracy curves over epochs."""
    epochs_range = range(1, len(history["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    axes[0].plot(epochs_range, history["loss"], label="Training Loss", color="#1f77b4", lw=2)
    if "val_loss" in history:
        axes[0].plot(epochs_range, history["val_loss"], label="Validation Loss", color="#ff7f0e", lw=2)
    axes[0].set_title("Cross-Entropy Loss vs. Epochs", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    # Accuracy curve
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
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Adam learning rate")
    args = parser.parse_args()

    train_model(
        dataset_dir=args.dataset_dir,
        models_dir=args.models_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )

