"""
Explainable AI (XAI) Module: Grad-CAM for Breast Cancer Histopathology
Generates Class Activation Maps (CAM) to identify microscopic cellular
regions influencing CNN classification decisions.

NOTE: Visualizations represent mathematical model attribution (where the
network attends), NOT direct proof of biological reasoning or clinical diagnosis.
"""

import os
import logging
from typing import Tuple, Optional, Union
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
import tensorflow as tf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def find_last_conv_layer_index(model: tf.keras.Model) -> int:
    """
    Locates the layer index of the final Conv2D layer in the model hierarchy.
    """
    for i in range(len(model.layers) - 1, -1, -1):
        if isinstance(model.layers[i], tf.keras.layers.Conv2D):
            return i
    raise ValueError("No Conv2D layer found in model architecture.")


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    img_array: np.ndarray,
    target_layer_idx: Optional[int] = None
) -> np.ndarray:
    """
    Computes a Grad-CAM heatmap for a single preprocessed image tensor (1, H, W, 3).
    Compatible with Keras 3 and Sequential/Functional architectures.
    
    Args:
        model: Trained Keras CNN model.
        img_array: Preprocessed image tensor, shape (1, 224, 224, 3) normalized in [0, 1].
        target_layer_idx: Layer index of target Conv2D layer (auto-detected if None).
        
    Returns:
        2D numpy array (H, W) float32 in [0, 1] representing activation intensity.
    """
    if target_layer_idx is None:
        target_layer_idx = find_last_conv_layer_index(model)

    x = tf.convert_to_tensor(img_array, dtype=tf.float32)

    with tf.GradientTape() as tape:
        # Forward pass up to target conv layer
        cur = x
        for layer in model.layers[:target_layer_idx + 1]:
            cur = layer(cur)
        conv_output = cur
        tape.watch(conv_output)

        # Forward pass from target conv layer to final output
        for layer in model.layers[target_layer_idx + 1:]:
            cur = layer(cur)
        
        # Binary target score (sigmoid output)
        score = cur[0][0]

    grads = tape.gradient(score, conv_output)
    if grads is None:
        logger.warning("Gradients are None; returning neutral heatmap.")
        return np.zeros((img_array.shape[1], img_array.shape[2]), dtype=np.float32)

    # Global Average Pooling of gradients across spatial dimensions
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    # Weight the channels of the feature map
    conv_output_0 = conv_output[0]
    heatmap = conv_output_0 @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # Apply ReLU: only positive contributions
    heatmap = tf.maximum(heatmap, 0.0)

    # Normalize between 0.0 and 1.0
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 1e-8:
        heatmap = heatmap / max_val
    else:
        heatmap = tf.zeros_like(heatmap)

    return heatmap.numpy()


def generate_gradcam_overlay(
    original_image: Union[str, Path, Image.Image, np.ndarray],
    heatmap: np.ndarray,
    alpha: float = 0.45,
    colormap: int = cv2.COLORMAP_JET
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Superimposes the Grad-CAM heatmap over the original microscopic biopsy slide.
    
    Args:
        original_image: Path, PIL Image, or RGB uint8 numpy array.
        heatmap: 2D float32 array in [0, 1] from compute_gradcam_heatmap.
        alpha: Blending weight (0.0 = only original image, 1.0 = only heatmap).
        colormap: OpenCV colormap constant (default: cv2.COLORMAP_JET).
        
    Returns:
        Tuple of (colored_heatmap_rgb, superimposed_image_rgb) as uint8 numpy arrays.
    """
    if isinstance(original_image, (str, Path)):
        img = Image.open(original_image).convert("RGB")
        img_np = np.array(img, dtype=np.uint8)
    elif isinstance(original_image, Image.Image):
        img_np = np.array(original_image.convert("RGB"), dtype=np.uint8)
    else:
        img_np = original_image.astype(np.uint8)

    h, w = img_np.shape[:2]

    # Resize heatmap to match original image dimensions
    resized_heatmap = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LANCZOS4)

    # Rescale to 0-255 uint8
    heatmap_uint8 = np.uint8(255 * np.clip(resized_heatmap, 0.0, 1.0))

    # Apply color map
    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    # Superimpose heatmap onto original image
    superimposed_rgb = np.clip((1.0 - alpha) * img_np + alpha * colored_rgb, 0, 255).astype(np.uint8)

    return colored_rgb, superimposed_rgb
