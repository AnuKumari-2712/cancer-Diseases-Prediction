"""
Grad-CAM implementation for visualizing what parts of a slide the model focused on.
Useful for sanity-checking predictions - red regions = where the network paid attention.
Not a clinical tool, just helps understand model behavior.
"""

import logging
from typing import Tuple, Optional, Union
from pathlib import Path

import numpy as np
import cv2
from PIL import Image
import tensorflow as tf

logger = logging.getLogger(__name__)


def find_last_conv_layer(model: tf.keras.Model) -> int:
    # walk backwards to find the last Conv2D or SeparableConv2D - that's usually the most informative
    conv_types = (tf.keras.layers.Conv2D, tf.keras.layers.SeparableConv2D)
    for i in range(len(model.layers) - 1, -1, -1):
        if isinstance(model.layers[i], conv_types):
            return i
    raise ValueError("No Conv2D layer found in this model.")


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    img_array: np.ndarray,
    target_layer_idx: Optional[int] = None
) -> np.ndarray:
    """
    Runs Grad-CAM on a single image. Returns a 2D heatmap normalized to [0, 1].
    img_array should be shape (1, H, W, 3), float32, values in [0, 1].
    Works with Sequential models in Keras 3 by manually forwarding through layers.
    """
    if target_layer_idx is None:
        target_layer_idx = find_last_conv_layer(model)

    x = tf.convert_to_tensor(img_array, dtype=tf.float32)

    with tf.GradientTape() as tape:
        # forward pass up to the target conv layer
        cur = x
        for layer in model.layers[:target_layer_idx + 1]:
            cur = layer(cur)
        conv_out = cur
        tape.watch(conv_out)

        # continue forward to the output
        for layer in model.layers[target_layer_idx + 1:]:
            cur = layer(cur)

        # Target the predicted class: P(malignant) if >= 0.5, else P(benign) = 1 - P(malignant)
        prob = cur[0][0]
        score = tf.where(prob >= 0.5, prob, 1.0 - prob)

    grads = tape.gradient(score, conv_out)
    if grads is None:
        logger.warning("Grad-CAM: gradients came back None, returning blank heatmap.")
        return np.zeros((img_array.shape[1], img_array.shape[2]), dtype=np.float32)

    # average gradients over spatial dims to get per-channel importance
    pooled = tf.reduce_mean(grads, axis=(0, 1, 2))

    # weight the feature maps
    heatmap = conv_out[0] @ pooled[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    # relu: only care about positive activations
    heatmap = tf.maximum(heatmap, 0.0)

    # normalize to [0, 1]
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
    Blends the Grad-CAM heatmap on top of the original slide image.
    Returns (colored_heatmap_rgb, blended_overlay_rgb) as uint8 arrays.
    alpha controls how much of the heatmap shows through (0=original only, 1=heatmap only).
    """
    if isinstance(original_image, (str, Path)):
        img_np = np.array(Image.open(original_image).convert("RGB"), dtype=np.uint8)
    elif isinstance(original_image, Image.Image):
        img_np = np.array(original_image.convert("RGB"), dtype=np.uint8)
    else:
        img_np = original_image.astype(np.uint8)

    h, w = img_np.shape[:2]

    # resize heatmap to match original image
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LANCZOS4)
    heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0.0, 1.0))

    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    blended = np.clip((1.0 - alpha) * img_np + alpha * colored_rgb, 0, 255).astype(np.uint8)

    return colored_rgb, blended
