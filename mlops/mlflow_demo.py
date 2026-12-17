"""Demo script: load the registered champion LSTM model from MLflow and run inference."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mlflow
import mlflow.tensorflow
import numpy as np
from mlflow.tracking import MlflowClient

# Ensure repo root is on sys.path when invoked as `python mlops/mlflow_demo.py`
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mlops.mlflow_utils import setup  # noqa: E402

MODEL_NAME = os.getenv("MLFLOW_LSTM_MODEL_NAME", "drowsiness-lstm")
MODEL_ALIAS = os.getenv("MLFLOW_MODEL_ALIAS", "champion")


def main() -> int:
    """Load champion model, run dummy prediction, and print metadata."""
    tracking_uri = setup()
    client = MlflowClient(tracking_uri=tracking_uri)

    mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    run = client.get_run(mv.run_id)

    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    model = mlflow.tensorflow.load_model(model_uri)

    dummy_seq = np.zeros((1, 30, 4), dtype=np.float32)
    probs = model.predict(dummy_seq, verbose=0)[0]
    pred_class = int(np.argmax(probs))
    confidence = float(np.max(probs))

    print(f"Tracking URI : {tracking_uri}")
    print(f"Model URI    : {model_uri}")
    print(f"Version      : {mv.version}")
    print(f"Run ID       : {mv.run_id}")
    print(f"Run Metrics  : {dict(sorted(run.data.metrics.items()))}")
    print(f"Dummy Output : class={pred_class}, confidence={confidence:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
