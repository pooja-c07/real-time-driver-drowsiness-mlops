"""Pure feature extraction, scoring, and alert-level functions."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from drowsiness.config import CNN_IMG_SIZE, FRAME_THRESHOLD

# MediaPipe FaceLandmarker landmark indices
LEFT_EYE: list[int] = [362, 385, 387, 263, 373, 380]
RIGHT_EYE: list[int] = [33, 160, 158, 133, 153, 144]
MOUTH_TOP: int = 13
MOUTH_BOTTOM: int = 14
MOUTH_LEFT: int = 78
MOUTH_RIGHT: int = 308
NOSE_TIP: int = 4
CHIN: int = 152
L_EYE_CORNER: int = 263
R_EYE_CORNER: int = 33
L_MOUTH: int = 287
R_MOUTH: int = 57


def eye_aspect_ratio(
    landmarks: Sequence, indices: Sequence[int], w: int, h: int
) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 facial landmarks."""
    pts = [(landmarks[i].x * w, landmarks[i].y * h) for i in indices]
    vert_a = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
    vert_b = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
    horiz = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
    return float((vert_a + vert_b) / (2.0 * horiz)) if horiz > 0 else 0.3


def mouth_aspect_ratio(landmarks: Sequence, w: int, h: int) -> float:
    """Compute Mouth Aspect Ratio (MAR) from mouth landmarks."""
    top = np.array([landmarks[MOUTH_TOP].x * w, landmarks[MOUTH_TOP].y * h])
    bot = np.array([landmarks[MOUTH_BOTTOM].x * w, landmarks[MOUTH_BOTTOM].y * h])
    left = np.array([landmarks[MOUTH_LEFT].x * w, landmarks[MOUTH_LEFT].y * h])
    right = np.array([landmarks[MOUTH_RIGHT].x * w, landmarks[MOUTH_RIGHT].y * h])
    vert = np.linalg.norm(top - bot)
    horiz = np.linalg.norm(left - right)
    return float(vert / horiz) if horiz > 0 else 0.2


def get_head_pose(landmarks: Sequence, w: int, h: int) -> tuple[float, float]:
    """Estimate head pitch and yaw angles in degrees using solvePnP."""
    img_pts = np.array(
        [
            [landmarks[NOSE_TIP].x * w, landmarks[NOSE_TIP].y * h],
            [landmarks[CHIN].x * w, landmarks[CHIN].y * h],
            [landmarks[L_EYE_CORNER].x * w, landmarks[L_EYE_CORNER].y * h],
            [landmarks[R_EYE_CORNER].x * w, landmarks[R_EYE_CORNER].y * h],
            [landmarks[L_MOUTH].x * w, landmarks[L_MOUTH].y * h],
            [landmarks[R_MOUTH].x * w, landmarks[R_MOUTH].y * h],
        ],
        dtype=np.float64,
    )
    model_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, -63.6, -12.5],
            [-43.3, 32.7, -26.0],
            [43.3, 32.7, -26.0],
            [-28.9, -28.9, -24.1],
            [28.9, -28.9, -24.1],
        ],
        dtype=np.float64,
    )
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(
        model_pts,
        img_pts,
        cam,
        np.zeros((4, 1)),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not ok:
        return 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    return float(angles[0]), float(angles[1])


def extract_eye_roi(
    frame: np.ndarray,
    landmarks: Sequence,
    w: int,
    h: int,
    target_size: tuple[int, int] = CNN_IMG_SIZE,
) -> np.ndarray | None:
    """Crop, grayscale, resize, and normalize the eye region for CNN inference."""
    xs = [int(landmarks[i].x * w) for i in LEFT_EYE + RIGHT_EYE]
    ys = [int(landmarks[i].y * h) for i in LEFT_EYE + RIGHT_EYE]
    x1, y1 = max(0, min(xs) - 15), max(0, min(ys) - 15)
    x2, y2 = min(w, max(xs) + 15), min(h, max(ys) + 15)
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, target_size)
    return resized.reshape(1, target_size[0], target_size[1], 1) / 255.0


def get_score(
    frame_counter: int,
    yawn_count: int,
    head_nod: bool,
    cnn_pred: float,
    frame_threshold: int = FRAME_THRESHOLD,
) -> int:
    """Compute composite drowsiness score in [0, 100]."""
    raw = (
        min(frame_counter / frame_threshold * 40, 40)
        + min(yawn_count * 10, 25)
        + (15 if head_nod else 0)
        + max(0.0, (0.5 - cnn_pred) * 40)
    )
    return int(min(raw, 100))


def get_alert_level(score: int, fatigue_label: int) -> int:
    """Map drowsiness score and LSTM fatigue label to alert level (0-3)."""
    if score >= 80 or fatigue_label == 2:
        return 3
    if score >= 60 or fatigue_label == 1:
        return 2
    if score >= 30:
        return 1
    return 0


def get_alert_reason(
    drowsy_active: bool,
    yawn_count: int,
    head_nod: bool,
    fatigue_label: int,
    score: int,
) -> str:
    """Return human-readable reason for the current alert state."""
    if drowsy_active:
        return "Eyes closed too long"
    if yawn_count >= 3:
        return "Too many yawns"
    if head_nod:
        return "Head nodding"
    if fatigue_label == 2:
        return "Severe fatigue"
    if score >= 30:
        return "Drowsiness building"
    return "None"
