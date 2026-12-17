"""Shared MLflow tracking and Model Registry helpers."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import mlflow
import yaml
from mlflow.tracking import MlflowClient
from tensorflow.keras.callbacks import Callback

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT_NAME = "drowsiness-detection"


def setup(
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    tracking_uri: str | None = None,
) -> str:
    """Configure MLflow tracking URI from env or default and set the experiment."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    return uri


def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dictionaries using dot-separated keys for MLflow params."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten_dict(value, full_key))
        else:
            flat[full_key] = value
    return flat


def log_params_from_yaml(yaml_path: str | Path) -> dict[str, Any]:
    """Load parameters from a YAML file, flatten them, and log to the active run."""
    path = Path(yaml_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    flat = _flatten_dict(raw)
    if flat:
        mlflow.log_params(flat)
    return flat


def get_git_commit_hash() -> str:
    """Return the current short git commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


class KerasMlflowCallback(Callback):
    """Keras callback that logs per-epoch training and validation metrics to MLflow."""

    def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
        if not logs:
            return
        metrics = {
            key: float(val)
            for key, val in logs.items()
            if key in {"loss", "accuracy", "val_loss", "val_accuracy"}
            and val is not None
        }
        if metrics:
            mlflow.log_metrics(metrics, step=epoch)


def register_model(
    run_id: str,
    artifact_path: str,
    model_name: str,
    metric_key: str = "val_accuracy",
) -> str:
    """Register a logged model version and point the 'champion' alias at the best one."""
    model_uri = f"runs:/{run_id}/{artifact_path}"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)

    client = MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")

    best_version = str(mv.version)
    best_score = float("-inf")

    for ver in versions:
        if not ver.run_id:
            continue
        run = client.get_run(ver.run_id)
        score = run.data.metrics.get(metric_key)
        if score is not None and float(score) >= best_score:
            best_score = float(score)
            best_version = str(ver.version)

    client.set_registered_model_alias(model_name, "champion", best_version)
    return best_version
