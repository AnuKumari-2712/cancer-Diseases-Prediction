"""
Optional TFLite Export Utility
Converts models/cancer_cnn.keras to models/cancer_cnn.tflite for low-memory inference.
"""

import logging
from pathlib import Path
import tensorflow as tf

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def export_to_tflite(
    keras_path: str = "models/cancer_cnn.keras",
    tflite_path: str = "models/cancer_cnn.tflite",
    quantize: bool = True,
) -> Path:
    src = Path(keras_path)
    dst = Path(tflite_path)
    if not src.exists():
        raise FileNotFoundError(f"Keras model not found: {src}")

    model = tf.keras.models.load_model(str(src), compile=False)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_bytes = converter.convert()
    dst.write_bytes(tflite_bytes)
    logger.info(
        "Exported TFLite model: %s (%.2f KB vs Keras %.2f KB)",
        dst,
        dst.stat().st_size / 1024,
        src.stat().st_size / 1024,
    )
    return dst


if __name__ == "__main__":
    export_to_tflite()
