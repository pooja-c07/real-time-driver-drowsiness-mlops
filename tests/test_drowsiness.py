"""Unit tests for drowsiness detection (no webcam, GPU, or MediaPipe required)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from drowsiness.config import (
    CNN_IMG_SIZE,
    FRAME_THRESHOLD,
    LSTM_NUM_FEATURES,
    SCALER_MEAN_PATH,
    SCALER_SCALE_PATH,
    SEQ_LEN,
)
from drowsiness.features import (
    LEFT_EYE,
    MOUTH_BOTTOM,
    MOUTH_LEFT,
    MOUTH_RIGHT,
    MOUTH_TOP,
    RIGHT_EYE,
    extract_eye_roi,
    eye_aspect_ratio,
    get_alert_level,
    get_alert_reason,
    get_score,
    mouth_aspect_ratio,
)
from drowsiness.models import load_models, predict_cnn_roi, predict_fatigue


@dataclass
class _FakeLandmark:
    x: float
    y: float


def _make_landmarks() -> list[_FakeLandmark]:
    return [_FakeLandmark(0.5, 0.5) for _ in range(478)]


def test_eye_aspect_ratio_open_vs_closed() -> None:
    lm = _make_landmarks()
    w, h = 100, 100

    # Open eye: horizontal = 0.20, vertical = 0.08 -> EAR = 0.40
    open_pts = {
        LEFT_EYE[0]: (0.20, 0.50),
        LEFT_EYE[1]: (0.27, 0.46),
        LEFT_EYE[2]: (0.33, 0.46),
        LEFT_EYE[3]: (0.40, 0.50),
        LEFT_EYE[4]: (0.33, 0.54),
        LEFT_EYE[5]: (0.27, 0.54),
    }
    for idx, (x, y) in open_pts.items():
        lm[idx] = _FakeLandmark(x, y)
    ear_open = eye_aspect_ratio(lm, LEFT_EYE, w, h)
    assert ear_open == pytest.approx(0.40, abs=1e-4)

    # Closed eye: vertical = 0.01 -> EAR = 0.05
    closed_pts = {
        RIGHT_EYE[0]: (0.60, 0.50),
        RIGHT_EYE[1]: (0.67, 0.495),
        RIGHT_EYE[2]: (0.73, 0.495),
        RIGHT_EYE[3]: (0.80, 0.50),
        RIGHT_EYE[4]: (0.73, 0.505),
        RIGHT_EYE[5]: (0.67, 0.505),
    }
    for idx, (x, y) in closed_pts.items():
        lm[idx] = _FakeLandmark(x, y)
    ear_closed = eye_aspect_ratio(lm, RIGHT_EYE, w, h)
    assert ear_closed == pytest.approx(0.05, abs=1e-4)
    assert ear_open > ear_closed


def test_mouth_aspect_ratio_closed_vs_yawn() -> None:
    lm = _make_landmarks()
    w, h = 100, 100
    lm[MOUTH_LEFT] = _FakeLandmark(0.40, 0.70)
    lm[MOUTH_RIGHT] = _FakeLandmark(0.60, 0.70)

    # Closed mouth: vertical = 0.02, horiz = 0.20 -> MAR = 0.10
    lm[MOUTH_TOP] = _FakeLandmark(0.50, 0.69)
    lm[MOUTH_BOTTOM] = _FakeLandmark(0.50, 0.71)
    assert mouth_aspect_ratio(lm, w, h) == pytest.approx(0.10, abs=1e-4)

    # Yawning mouth: vertical = 0.14, horiz = 0.20 -> MAR = 0.70
    lm[MOUTH_TOP] = _FakeLandmark(0.50, 0.63)
    lm[MOUTH_BOTTOM] = _FakeLandmark(0.50, 0.77)
    assert mouth_aspect_ratio(lm, w, h) == pytest.approx(0.70, abs=1e-4)


def test_scoring_and_alert_levels() -> None:
    assert get_score(0, 0, False, 1.0) == 0
    assert get_score(FRAME_THRESHOLD, 0, False, 1.0) == 40
    assert get_score(FRAME_THRESHOLD, 3, True, 0.0) == 100

    assert get_alert_level(0, 0) == 0
    assert get_alert_level(30, 0) == 1
    assert get_alert_level(60, 0) == 2
    assert get_alert_level(20, 1) == 2
    assert get_alert_level(80, 0) == 3
    assert get_alert_level(10, 2) == 3

    assert get_alert_reason(True, 0, False, 0, 10) == "Eyes closed too long"
    assert get_alert_reason(False, 3, False, 0, 10) == "Too many yawns"
    assert get_alert_reason(False, 0, True, 0, 10) == "Head nodding"
    assert get_alert_reason(False, 0, False, 2, 10) == "Severe fatigue"
    assert get_alert_reason(False, 0, False, 0, 35) == "Drowsiness building"
    assert get_alert_reason(False, 0, False, 0, 10) == "None"


def test_extract_eye_roi_shape() -> None:
    lm = _make_landmarks()
    for i, idx in enumerate(LEFT_EYE + RIGHT_EYE):
        lm[idx] = _FakeLandmark(0.3 + 0.02 * i, 0.4 + 0.01 * (i % 3))
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    roi = extract_eye_roi(frame, lm, 320, 240)
    assert roi is not None
    assert roi.shape == (1, CNN_IMG_SIZE[0], CNN_IMG_SIZE[1], 1)
    assert roi.min() >= 0.0 and roi.max() <= 1.0


def test_scaler_files_and_shapes() -> None:
    mean = np.load(SCALER_MEAN_PATH)
    scale = np.load(SCALER_SCALE_PATH)
    assert mean.shape == (LSTM_NUM_FEATURES,)
    assert scale.shape == (LSTM_NUM_FEATURES,)
    assert np.all(scale > 0)


def test_models_load_and_dummy_predict() -> None:
    bundle = load_models()
    assert tuple(bundle.cnn_model.input_shape) == (None, CNN_IMG_SIZE[0], CNN_IMG_SIZE[1], 1)
    assert tuple(bundle.lstm_model.input_shape) == (None, SEQ_LEN, LSTM_NUM_FEATURES)

    dummy_eye = np.zeros((1, CNN_IMG_SIZE[0], CNN_IMG_SIZE[1], 1), dtype=np.float32)
    cnn_pred = predict_cnn_roi(dummy_eye, bundle=bundle)
    assert 0.0 <= cnn_pred <= 1.0

    # Short sequence returns default (0, 1.0)
    assert predict_fatigue([[0.3, 0.2, 0.0, 10.0]], bundle=bundle) == (0, 1.0)

    # Full sequence returns valid class 0..2 and probability
    full_seq = [[0.3, 0.2, 0.0, 10.0] for _ in range(SEQ_LEN)]
    label, conf = predict_fatigue(full_seq, bundle=bundle)
    assert label in (0, 1, 2)
    assert 0.0 <= conf <= 1.0
