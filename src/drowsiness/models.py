"""Model and scaler loading, inference helpers, and health check."""

from __future__ import annotations

import logging
import os
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from drowsiness.config import (
    CNN_IMG_SIZE,
    CNN_MODEL_PATH,
    FACE_LANDMARKER_PATH,
    LSTM_MODEL_PATH,
    LSTM_NUM_FEATURES,
    SCALER_MEAN_PATH,
    SCALER_SCALE_PATH,
    SEQ_LEN,
)

logger = logging.getLogger(__name__)


@dataclass
class ModelBundle:
    """Container for loaded Keras models and feature scaler arrays."""

    lstm_model: Any
    cnn_model: Any
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray


_bundle: ModelBundle | None = None


def load_models() -> ModelBundle:
    """Load CNN, LSTM, and scaler parameters once and cache them."""
    global _bundle
    if _bundle is not None:
        return _bundle

    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

    for path in (
        LSTM_MODEL_PATH,
        CNN_MODEL_PATH,
        SCALER_MEAN_PATH,
        SCALER_SCALE_PATH,
        FACE_LANDMARKER_PATH,
    ):
        if not path.exists():
            raise FileNotFoundError(f"Required model asset not found: {path}")

    import tensorflow as tf  # Lazy import so module import stays lightweight

    logger.info("Loading models from %s", CNN_MODEL_PATH.parent)
    lstm_model = tf.keras.models.load_model(str(LSTM_MODEL_PATH), compile=False)
    cnn_model = tf.keras.models.load_model(str(CNN_MODEL_PATH), compile=False)
    scaler_mean = np.load(str(SCALER_MEAN_PATH))
    scaler_scale = np.load(str(SCALER_SCALE_PATH))

    expected_cnn_shape = (None, CNN_IMG_SIZE[0], CNN_IMG_SIZE[1], 1)
    if tuple(cnn_model.input_shape) != expected_cnn_shape:
        logger.warning(
            "CNN input shape %s differs from configured %s",
            cnn_model.input_shape,
            expected_cnn_shape,
        )

    _bundle = ModelBundle(
        lstm_model=lstm_model,
        cnn_model=cnn_model,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
    )
    logger.info("All models loaded successfully")
    return _bundle


def predict_cnn_roi(roi_tensor: np.ndarray | None, bundle: ModelBundle | None = None) -> float:
    """Run CNN eye-state prediction on a preprocessed (1, H, W, 1) tensor."""
    if roi_tensor is None:
        return 1.0
    models = bundle or load_models()
    return float(models.cnn_model.predict(roi_tensor, verbose=0)[0][0])


def predict_fatigue(
    seq_buf: deque | list[list[float]], bundle: ModelBundle | None = None
) -> tuple[int, float]:
    """Run LSTM fatigue classification on the latest SEQ_LEN feature frames."""
    if len(seq_buf) < SEQ_LEN:
        return 0, 1.0
    models = bundle or load_models()
    seq = np.array(list(seq_buf)[-SEQ_LEN:], dtype=np.float64)
    seq = (seq - models.scaler_mean) / models.scaler_scale
    seq = seq.reshape(1, SEQ_LEN, LSTM_NUM_FEATURES)
    prob = models.lstm_model.predict(seq, verbose=0)[0]
    return int(np.argmax(prob)), float(np.max(prob))


def run_health_check() -> None:
    """Load all models and run one dummy inference through CNN and LSTM."""
    bundle = load_models()

    dummy_eye = np.zeros((1, CNN_IMG_SIZE[0], CNN_IMG_SIZE[1], 1), dtype=np.float32)
    cnn_out = predict_cnn_roi(dummy_eye, bundle=bundle)

    dummy_seq = [
        [0.3, 0.2, 0.0, 10.0] for _ in range(SEQ_LEN)
    ]
    lstm_label, lstm_conf = predict_fatigue(dummy_seq, bundle=bundle)

    print(
        f"OK - CNN({CNN_IMG_SIZE[0]}x{CNN_IMG_SIZE[1]}): {cnn_out:.4f}, "
        f"LSTM({SEQ_LEN}x{LSTM_NUM_FEATURES}): label={lstm_label} conf={lstm_conf:.4f}, "
        f"Landmarker: {FACE_LANDMARKER_PATH.name}"
    )
