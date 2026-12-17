"""Headless FastAPI inference service for drowsiness detection."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Annotated, Any

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field, field_validator

from drowsiness.config import (
    CNN_IMG_SIZE,
    FATIGUE_LABELS,
    LSTM_NUM_FEATURES,
    SEQ_LEN,
)
from drowsiness.models import ModelBundle, load_models, predict_cnn_roi, predict_fatigue

MODEL_VERSION: str = os.getenv("DROWSINESS_MODEL_VERSION", "1.0.0")


def _configure_api_logger() -> logging.Logger:
    """Configure structured JSON logging to RotatingFileHandler (1MB x 3) and stdout."""
    log_dir = Path(os.getenv("LOG_DIR", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "api.log"

    api_logger = logging.getLogger("drowsiness.api")
    api_logger.setLevel(logging.INFO)
    api_logger.propagate = False

    if not api_logger.handlers:
        formatter = logging.Formatter("%(message)s")
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        api_logger.addHandler(file_handler)
        api_logger.addHandler(stream_handler)

    return api_logger


api_logger = _configure_api_logger()


class _MetricsState:
    """In-memory request and latency tracker for /metrics."""

    def __init__(self) -> None:
        self.request_count: int = 0
        self.error_count: int = 0
        self.latencies_ms: deque[float] = deque(maxlen=1000)

    def record(self, latency_ms: float, status_code: int) -> None:
        self.request_count += 1
        if status_code >= 400:
            self.error_count += 1
        self.latencies_ms.append(latency_ms)

    def snapshot(self) -> dict[str, Any]:
        if not self.latencies_ms:
            avg_ms = 0.0
            p95_ms = 0.0
        else:
            arr = np.array(self.latencies_ms, dtype=np.float64)
            avg_ms = float(np.mean(arr))
            p95_ms = float(np.percentile(arr, 95))
        return {
            "request_count": self.request_count,
            "error_count": self.error_count,
            "avg_latency_ms": round(avg_ms, 3),
            "p95_latency_ms": round(p95_ms, 3),
            "model_version": MODEL_VERSION,
        }


metrics_state = _MetricsState()
_model_bundle: ModelBundle | None = None


def _get_bundle() -> ModelBundle:
    """Return cached ModelBundle, loading lazily if not yet initialized."""
    global _model_bundle
    if _model_bundle is None:
        _model_bundle = load_models()
    return _model_bundle


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load models once on startup unless lazy loading is enabled."""
    lazy = os.getenv("DROWSINESS_LAZY_LOAD", "0").strip().lower() in {"1", "true", "yes"}
    if not lazy:
        _get_bundle()
    yield


app = FastAPI(
    title="Cognitive-Aware Driver Drowsiness API",
    version=MODEL_VERSION,
    lifespan=lifespan,
)


@app.middleware("http")
async def _log_and_measure_requests(request: Request, call_next):
    """Measure endpoint latency, update metrics, and emit structured JSON logs."""
    start = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        metrics_state.record(latency_ms, status_code)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": request.url.path,
            "method": request.method,
            "latency_ms": latency_ms,
            "status": status_code,
            "model_version": MODEL_VERSION,
        }
        api_logger.info(json.dumps(record))


class SequenceRequest(BaseModel):
    """30x4 sequence payload for LSTM fatigue classification."""

    sequence: list[list[float]] = Field(
        ...,
        description="30 frames of 4 features: [EAR, MAR, pitch, score]",
    )

    @field_validator("sequence")
    @classmethod
    def _validate_shape(cls, value: list[list[float]]) -> list[list[float]]:
        if len(value) != SEQ_LEN:
            raise ValueError(f"Expected {SEQ_LEN} frames, got {len(value)}")
        for idx, frame in enumerate(value):
            if len(frame) != LSTM_NUM_FEATURES:
                raise ValueError(
                    f"Frame {idx} must have {LSTM_NUM_FEATURES} features, got {len(frame)}"
                )
        arr = np.asarray(value, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("Sequence contains NaN or infinite values")
        return value


class SequenceResponse(BaseModel):
    """LSTM fatigue prediction response."""

    label: int
    label_name: str
    confidence: float
    latency_ms: float
    model_version: str


class EyeResponse(BaseModel):
    """CNN eye-state prediction response."""

    state: str
    prob: float
    latency_ms: float
    model_version: str


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness and model readiness endpoint."""
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "models_loaded": _model_bundle is not None,
    }


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    """Return request count, error count, avg/p95 latency, and model version."""
    return metrics_state.snapshot()


@app.post("/predict/sequence", response_model=SequenceResponse)
def predict_sequence(payload: SequenceRequest) -> SequenceResponse:
    """Run LSTM fatigue classification on a 30x4 feature sequence."""
    start = time.perf_counter()
    bundle = _get_bundle()
    label, confidence = predict_fatigue(payload.sequence, bundle=bundle)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
    return SequenceResponse(
        label=label,
        label_name=FATIGUE_LABELS.get(label, "Unknown"),
        confidence=round(confidence, 6),
        latency_ms=latency_ms,
        model_version=MODEL_VERSION,
    )


@app.post("/predict/eye", response_model=EyeResponse)
async def predict_eye(file: Annotated[UploadFile, File(...)]) -> EyeResponse:
    """Run CNN open/closed eye classification on an uploaded image."""
    start = time.perf_counter()
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=422, detail="Empty image upload")

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        raise HTTPException(status_code=422, detail="Invalid or unreadable image file")

    resized = cv2.resize(img, CNN_IMG_SIZE, interpolation=cv2.INTER_AREA)
    tensor = (resized.astype(np.float32) / 255.0).reshape(
        1, CNN_IMG_SIZE[0], CNN_IMG_SIZE[1], 1
    )

    bundle = _get_bundle()
    prob = predict_cnn_roi(tensor, bundle=bundle)
    state = "open" if prob >= 0.5 else "closed"
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

    return EyeResponse(
        state=state,
        prob=round(prob, 6),
        latency_ms=latency_ms,
        model_version=MODEL_VERSION,
    )
