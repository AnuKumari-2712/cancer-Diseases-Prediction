"""
Notebook generator for Cancer Image Classification System
Generates the 4 required Jupyter notebooks:
1. 01_data_exploration.ipynb
2. 02_preprocessing.ipynb
3. 03_model_training.ipynb
4. 04_model_evaluation.ipynb
"""

import json
from pathlib import Path


def make_cell(cell_type: str, source: str):
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": [line + "\n" for line in source.strip().split("\n")]
    }


def make_code_cell(source: str):
    cell = make_cell("code", source)
    cell["execution_count"] = None
    cell["outputs"] = []
    return cell


def make_markdown_cell(source: str):
    return make_cell("markdown", source)


def create_all_notebooks(output_dir: str = "notebooks"):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------
    # Notebook 1: Data Exploration (EDA)
    # ----------------------------------------------------
    nb1 = {
        "cells": [
            make_markdown_cell("""# 🔬 01. Dataset Exploration (EDA) - Breast Histopathology
## Breast Cancer Image Classification Using Deep Learning (CNN)
**Dataset:** BreaKHis (Breast Cancer Histopathological Image Database)
**Classes:** 
- `Benign`: Non-cancerous breast tissue (Adenoma, Fibroadenoma, etc.)
- `Malignant`: Cancerous breast tissue (Ductal Carcinoma, Lobular Carcinoma, etc.)

---
### Objectives:
1. Scan and inspect the dataset directory structure.
2. Count total images, verify benign vs. malignant distribution.
3. Check image dimensions, channels, and file integrity (detect corrupted files).
4. Visualize representative sample biopsy slides with their true diagnoses."""),
            make_code_cell("""import os
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Setup paths
DATASET_DIR = Path("../dataset")
print(f"Dataset root: {DATASET_DIR.resolve()}")
print(f"Directory exists: {DATASET_DIR.exists()}")"""),
            make_code_cell("""# Scan files and check distributions
from src.preprocess import scan_and_validate_dataset

df, stats = scan_and_validate_dataset(str(DATASET_DIR))
print("--- Dataset Scan Summary ---")
for k, v in stats.items():
    print(f"  {k}: {v}")

df.head(10)"""),
            make_code_cell("""# Class distribution bar chart
class_counts = df['class_name'].value_counts()

plt.figure(figsize=(7, 4))
bars = plt.bar(class_counts.index, class_counts.values, color=['#2ca02c', '#d62728'], width=0.5)
plt.title("BreaKHis Class Distribution (Benign vs Malignant)", fontsize=13, fontweight='bold')
plt.xlabel("Class", fontsize=11)
plt.ylabel("Number of Images", fontsize=11)
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 5, f"{yval} ({yval/len(df)*100:.1f}%)", ha='center', va='bottom', fontweight='bold')
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()"""),
            make_markdown_cell("""### Visualizing Real Microscopic Biopsy Slides"""),
            make_code_cell("""# Display sample images from both classes
fig, axes = plt.subplots(2, 4, figsize=(16, 8))

benign_samples = df[df['class_name'] == 'benign'].head(4)
malignant_samples = df[df['class_name'] == 'malignant'].head(4)

for i, (_, row) in enumerate(benign_samples.iterrows()):
    img = Image.open(row['file_path'])
    axes[0, i].imshow(img)
    axes[0, i].set_title(f"BENIGN\\n{row['filename'][-20:]}\\n{row['width']}x{row['height']}", color='green', fontsize=9)
    axes[0, i].axis('off')

for i, (_, row) in enumerate(malignant_samples.iterrows()):
    img = Image.open(row['file_path'])
    axes[1, i].imshow(img)
    axes[1, i].set_title(f"MALIGNANT\\n{row['filename'][-20:]}\\n{row['width']}x{row['height']}", color='red', fontsize=9)
    axes[1, i].axis('off')

plt.suptitle("BreaKHis Microscopic Biopsy Sample Slides", fontsize=15, fontweight='bold')
plt.tight_layout()
plt.show()""")
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4,
        "nbformat_minor": 2
    }

    # ----------------------------------------------------
    # Notebook 2: Preprocessing
    # ----------------------------------------------------
    nb2 = {
        "cells": [
            make_markdown_cell("""# 📐 02. Image Preprocessing & Dataset Splitting
## Breast Cancer Image Classification Using Deep Learning (CNN)

---
### Objectives:
1. Verify image resolution resizing to fixed dimensions (224 × 224 × 3).
2. Normalize pixel values from `[0, 255]` to `[0.0, 1.0]`.
3. Perform patient-level stratified splitting into Train (70%), Validation (15%), and Test (15%) to avoid data leakage.
4. Implement and visualize data augmentation applied to the training set."""),
            make_code_cell("""import sys
sys.path.append("..")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import Image

from src.preprocess import scan_and_validate_dataset, split_dataset, load_and_preprocess_single_image

DATASET_DIR = Path("../dataset")
df, stats = scan_and_validate_dataset(str(DATASET_DIR))
print(f"Total validated samples: {len(df)}")"""),
            make_code_cell("""# Split dataset (70% train, 15% val, 15% test)
train_df, val_df, test_df = split_dataset(df, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)

print(f"Training set:   {len(train_df)} samples ({len(train_df)/len(df)*100:.1f}%)")
print(f"Validation set: {len(val_df)} samples ({len(val_df)/len(df)*100:.1f}%)")
print(f"Test set:       {len(test_df)} samples ({len(test_df)/len(df)*100:.1f}%)")

# Check class balance across splits
print("\\nTrain split classes:\\n", train_df['class_name'].value_counts())
print("\\nTest split classes:\\n", test_df['class_name'].value_counts())"""),
            make_markdown_cell("""### Preprocessing & Normalization Check"""),
            make_code_cell("""# Test single image preprocessing pipeline
sample_path = train_df.iloc[0]['file_path']
processed_tensor = load_and_preprocess_single_image(sample_path, target_size=(224, 224))

print("Processed tensor shape:", processed_tensor.shape)
print("Data type:             ", processed_tensor.dtype)
print("Min pixel value:       ", np.min(processed_tensor))
print("Max pixel value:       ", np.max(processed_tensor))
print("Mean pixel value:      ", np.mean(processed_tensor))

assert processed_tensor.shape == (1, 224, 224, 3)
assert 0.0 <= np.min(processed_tensor) and np.max(processed_tensor) <= 1.0
print("✅ Verification checkpoint passed: shape and pixel ranges match CNN requirements!")"""),
            make_markdown_cell("""### Data Augmentation Visualization"""),
            make_code_cell("""# Visualize training data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomContrast(0.10)
])

fig, axes = plt.subplots(1, 5, figsize=(18, 4))
axes[0].imshow(processed_tensor[0])
axes[0].set_title("Original (224x224)", fontweight='bold')
axes[0].axis('off')

for i in range(1, 5):
    augmented = data_augmentation(processed_tensor, training=True)
    axes[i].imshow(augmented[0].numpy())
    axes[i].set_title(f"Augmented Variation {i}")
    axes[i].axis('off')

plt.suptitle("Training Set Data Augmentation Pipeline", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()""")
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4,
        "nbformat_minor": 2
    }

    # ----------------------------------------------------
    # Notebook 3: Model Training
    # ----------------------------------------------------
    nb3 = {
        "cells": [
            make_markdown_cell("""# 🧠 03. CNN Architecture & Model Training from Scratch
## Breast Cancer Image Classification Using Deep Learning (CNN)
**Strict Requirement:** NO Pretrained Weights (VGG, ResNet, etc.). All weights are initialized randomly using `he_normal` and trained end-to-end on real histopathology images.

---
### Objectives:
1. Build custom multi-stage Convolutional Neural Network.
2. Compile with binary cross-entropy loss and Adam optimizer.
3. Configure Early Stopping and Model Checkpointing.
4. Train the model and plot learning curves."""),
            make_code_cell("""import sys
sys.path.append("..")
from pathlib import Path
import json
import matplotlib.pyplot as plt
import tensorflow as tf

from src.train import build_scratch_cnn, train_model

print("TensorFlow Version:", tf.__version__)
print("GPU Available:     ", tf.config.list_physical_devices('GPU'))"""),
            make_markdown_cell("""### Custom CNN Model Architecture Inspection"""),
            make_code_cell("""# Instantiate model and review architecture
model = build_scratch_cnn(input_shape=(224, 224, 3), learning_rate=1e-4)
model.summary()"""),
            make_markdown_cell("""### Execute Training Pipeline"""),
            make_code_cell("""# Run training with EarlyStopping and Checkpointing
# Note: Can be executed via script: `python src/train.py --epochs 25`
results = train_model(
    dataset_dir="../dataset",
    models_dir="../models",
    epochs=15,
    batch_size=32,
    learning_rate=1e-4
)

print("Training finished with status:", results["status"])
print("Best model saved at:         ", results["best_model_path"])"""),
            make_markdown_cell("""### Plot Training & Validation Curves"""),
            make_code_cell("""# Load and plot history curves
history_path = Path("../models/training_history.json")
with open(history_path, "r") as f:
    history = json.load(f)

epochs = range(1, len(history['loss']) + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Loss
ax1.plot(epochs, history['loss'], 'b-', label='Training Loss', lw=2)
ax1.plot(epochs, history['val_loss'], 'r--', label='Validation Loss', lw=2)
ax1.set_title("Loss vs Epochs", fontsize=12, fontweight='bold')
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Binary Crossentropy Loss")
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.5)

# Accuracy
ax1_acc = history['accuracy']
val_acc = history['val_accuracy']
ax2.plot(epochs, ax1_acc, 'g-', label='Training Accuracy', lw=2)
ax2.plot(epochs, val_acc, 'm--', label='Validation Accuracy', lw=2)
ax2.set_title("Accuracy vs Epochs", fontsize=12, fontweight='bold')
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.show()""")
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4,
        "nbformat_minor": 2
    }

    # ----------------------------------------------------
    # Notebook 4: Evaluation & Prediction
    # ----------------------------------------------------
    nb4 = {
        "cells": [
            make_markdown_cell("""# 📊 04. Model Evaluation & Clinical Prediction Module
## Breast Cancer Image Classification Using Deep Learning (CNN)

---
### Objectives:
1. Evaluate best checkpoint on untouched test set.
2. Analyze Confusion Matrix, Precision, Recall/Sensitivity, Specificity, and F1-Score.
3. Critically analyze **False Negatives** (oncology safety).
4. Run live inference predictions on unseen biopsy images."""),
            make_code_cell("""import sys
sys.path.append("..")
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from src.predict import predict_cancer, load_classification_model"""),
            make_markdown_cell("""### Review Untouched Test Set Metrics"""),
            make_code_cell("""metrics_path = Path("../models/evaluation_metrics.json")
if metrics_path.exists():
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    for k, v in metrics.items():
        print(f"  {k}: {v}")
else:
    print("Metrics file not found. Ensure training has completed.")"""),
            make_markdown_cell("""### Confusion Matrix Visualization"""),
            make_code_cell("""cm_img_path = Path("../models/confusion_matrix.png")
if cm_img_path.exists():
    img = Image.open(cm_img_path)
    plt.figure(figsize=(7, 6))
    plt.imshow(img)
    plt.axis('off')
    plt.title("Untouched Test Set Confusion Matrix", fontsize=13, fontweight='bold')
    plt.show()"""),
            make_markdown_cell("""### Live Prediction Function Execution"""),
            make_code_cell("""# Test inference on test samples
test_split_path = Path("../models/test_split.csv")
if test_split_path.exists():
    test_df = pd.read_csv(test_split_path)
    sample_row = test_df.iloc[0]
    sample_file = sample_row['file_path']
    actual_label = sample_row['class_name']

    result = predict_cancer(sample_file, model_path="../models/cancer_cnn.keras", threshold=0.50)

    print(f"Actual Diagnosis:    {actual_label.upper()}")
    print(f"Model Prediction:    {result['prediction'].upper()}")
    print(f"Confidence:          {result['confidence_percentage']}")
    print(f"Malignant Prob:      {result['malignant_probability']}")
    print(f"Risk Assessment:     {result['risk_level']}")
    print(f"Disclaimer:          {result['disclaimer']}")"""),
            make_markdown_cell("""### Medical Disclaimer
> ⚠️ **CLINICAL NOTE:** This system is an educational and scientific demonstration. It is not approved by regulatory bodies (e.g. FDA, CE) for clinical diagnostic decision-making.""")
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.11"}},
        "nbformat": 4,
        "nbformat_minor": 2
    }

    # Save all 4 notebooks
    notebooks = {
        "01_data_exploration.ipynb": nb1,
        "02_preprocessing.ipynb": nb2,
        "03_model_training.ipynb": nb3,
        "04_model_evaluation.ipynb": nb4
    }

    for name, nb in notebooks.items():
        fp = out_path / name
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)
        print(f"Created notebook: {fp}")


if __name__ == "__main__":
    create_all_notebooks()

