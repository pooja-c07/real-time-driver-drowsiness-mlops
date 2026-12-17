"""Unit and integration tests for the FastAPI inference service."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from drowsiness.api import app
from drowsiness.config import CNN_IMG_SIZE, LSTM_NUM_FEATURES, SEQ_LEN


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    img = np.full((height, width), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True
    assert "model_version" in body


def test_predict_sequence_valid(client: TestClient) -> None:
    seq = [[0.3, 0.2, 0.0, 10.0] for _ in range(SEQ_LEN)]
    resp = client.post("/predict/sequence", json={"sequence": seq})
    assert resp.status_code == 200
    body = resp.json()
    assert body["label"] in (0, 1, 2)
    assert isinstance(body["label_name"], str)
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["latency_ms"] >= 0.0


def test_predict_sequence_bad_shape_returns_422(client: TestClient) -> None:
    # Wrong frame count
    bad_len = [[0.3, 0.2, 0.0, 10.0] for _ in range(5)]
    resp1 = client.post("/predict/sequence", json={"sequence": bad_len})
    assert resp1.status_code == 422

    # Wrong feature count
    bad_feat = [[0.3, 0.2] for _ in range(SEQ_LEN)]
    resp2 = client.post("/predict/sequence", json={"sequence": bad_feat})
    assert resp2.status_code == 422


def test_predict_eye_valid_image(client: TestClient) -> None:
    png_bytes = _make_png_bytes(CNN_IMG_SIZE[0], CNN_IMG_SIZE[1])
    resp = client.post(
        "/predict/eye",
        files={"file": ("eye.png", png_bytes, "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["state"] in {"open", "closed"}
    assert 0.0 <= body["prob"] <= 1.0
    assert body["latency_ms"] >= 0.0


def test_predict_eye_invalid_image_returns_422(client: TestClient) -> None:
    resp = client.post(
        "/predict/eye",
        files={"file": ("bad.png", b"not-a-valid-image", "image/png")},
    )
    assert resp.status_code == 422


def test_prediction_consistency_integration(client: TestClient) -> None:
    seq = [[0.25, 0.35, 5.0, 35.0] for _ in range(SEQ_LEN)]
    assert len(seq[0]) == LSTM_NUM_FEATURES
    first = client.post("/predict/sequence", json={"sequence": seq}).json()
    second = client.post("/predict/sequence", json={"sequence": seq}).json()
    assert first["label"] == second["label"]
    assert first["label_name"] == second["label_name"]
    assert first["confidence"] == pytest.approx(second["confidence"], abs=1e-6)


def test_metrics_endpoint(client: TestClient) -> None:
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_count"] >= 1
    assert "error_count" in body
    assert body["avg_latency_ms"] >= 0.0
    assert body["p95_latency_ms"] >= 0.0
    assert "model_version" in body
