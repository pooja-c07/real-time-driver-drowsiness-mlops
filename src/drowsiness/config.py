"""Configuration constants, paths, and optional environment overrides."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parents[2]
MODELS_DIR: Path = Path(os.getenv("DROWSINESS_MODELS_DIR", str(BASE_DIR / "models")))

CNN_MODEL_PATH: Path = Path(
    os.getenv("DROWSINESS_CNN_MODEL", str(MODELS_DIR / "best_eye_model.h5"))
)
LSTM_MODEL_PATH: Path = Path(
    os.getenv("DROWSINESS_LSTM_MODEL", str(MODELS_DIR / "fatigue_lstm_model.keras"))
)
SCALER_MEAN_PATH: Path = Path(
    os.getenv("DROWSINESS_SCALER_MEAN", str(MODELS_DIR / "scaler_mean.npy"))
)
SCALER_SCALE_PATH: Path = Path(
    os.getenv("DROWSINESS_SCALER_SCALE", str(MODELS_DIR / "scaler_scale.npy"))
)
FACE_LANDMARKER_PATH: Path = Path(
    os.getenv("DROWSINESS_FACE_LANDMARKER", str(MODELS_DIR / "face_landmarker.task"))
)

PROFILES_FILE: Path = Path(
    os.getenv("DROWSINESS_PROFILES_FILE", str(BASE_DIR / "drivers.json"))
)
LOGS_DIR: Path = Path(os.getenv("DROWSINESS_LOGS_DIR", str(BASE_DIR)))

CAMERA_INDEX: int = int(os.getenv("DROWSINESS_CAMERA_INDEX", "0"))
DISABLE_VOICE: bool = os.getenv("DROWSINESS_DISABLE_VOICE", "0").strip().lower() in {
    "1",
    "true",
    "yes",
}

# Detection thresholds (preserved from original working system)
EAR_THRESHOLD: float = 0.25
FRAME_THRESHOLD: int = 20
MAR_THRESHOLD: float = 0.5
YAWN_THRESHOLD: int = 15
PITCH_THRESHOLD: float = 15.0
BEEP_COOLDOWN: float = 2.0

# Model parameters
SEQ_LEN: int = 30
LSTM_NUM_FEATURES: int = 4
CNN_IMG_SIZE: tuple[int, int] = (64, 64)
FATIGUE_LABELS: dict[int, str] = {
    0: "Alert",
    1: "Mild Fatigue",
    2: "Severe Fatigue",
}
