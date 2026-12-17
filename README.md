# Cognitive-Aware Real-Time Driver Drowsiness Detection System

[![CI/CD](https://github.com/pooja-c07/real-time-driver-drowsiness-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/pooja-c07/real-time-driver-drowsiness-mlops/actions/workflows/ci.yml)

**Project Type:** **(A)** Full MLOps pipeline on an existing mini project (Tkinter desktop app + MediaPipe FaceLandmarker + 64×64 CNN eye-state classifier + 30×4 LSTM temporal fatigue classifier).

## Architecture & MLOps Controls

```mermaid
flowchart LR
    subgraph DATA["Data & Versioning (Git + params.yaml)"]
        MRL["MRL Eye Dataset"] --> CNN_T["train_cnn_v2.py"]
        SEQ_D["X_train.npy / y_train.npy"] --> ANOVA["feature_anova.py (ANOVA)"]
        SEQ_D --> LSTM_T["generate_training.py"]
    end

    subgraph EXP["Experiment Tracking & Registry (MLflow)"]
        CNN_T --> MLF["mlflow.db + Model Registry"]
        LSTM_T --> MLF
        MLF --> CHAMP["@champion Alias"]
    end

    subgraph CI["CI/CD & Quality (GitHub Actions + ruff + pytest)"]
        CHAMP --> TESTS["pytest + ruff + secret_scan.sh"]
        TESTS --> DOCK["Docker (python:3.12-slim)"]
        DOCK --> DEPLOY["Render / HF Spaces"]
    end

    subgraph SERVE["Inference & Monitoring (FastAPI + Tkinter)"]
        DOCK --> API["src/drowsiness/api.py (/health, /predict/*, /metrics)"]
        API --> LOGS["Rotating logs/api.log + log_summary.py"]
        CHAMP --> TK["src/drowsiness/app.py (Tkinter + Webcam)"]
    end
```

## MLOps Tools & Repository Map

| Area | Tool / Mechanism | Repository Path |
|---|---|---|
| Version Control & Config | Git feature branches + `params.yaml` | `params.yaml`, `.gitignore` |
| Statistical Validation | One-way ANOVA (`scipy`) | `training/feature_anova.py`, `docs/anova_results.csv` |
| Experiment Tracking & Registry | MLflow (SQLite `mlflow.db`, `@champion`) | `mlops/mlflow_utils.py`, `mlops/mlflow_demo.py`, `docs/mlflow_results.csv` |
| Headless Inference API | FastAPI + Uvicorn + Pydantic | `src/drowsiness/api.py`, `requirements-api.txt` |
| Desktop Application | Tkinter + MediaPipe + Pygame | `main.py`, `src/drowsiness/app.py` |
| Testing & Linting | `pytest` + `ruff` | `tests/test_drowsiness.py`, `tests/test_api.py`, `pyproject.toml` |
| Containerization | Docker + Docker Compose | `Dockerfile`, `.dockerignore`, `docker-compose.yml` |
| CI/CD & Secret Scanning | GitHub Actions + `git grep` | `.github/workflows/ci.yml`, `scripts/secret_scan.sh` |
| Monitoring & Load Testing | `RotatingFileHandler` + `/metrics` | `scripts/log_summary.py`, `scripts/load_test.py` |
| Deployment | Render Blueprint + HF Spaces fallback | `render.yaml`, `docs/DEPLOY.md` |

## Quickstart

### 1. Environment & Verification

```powershell
git clone https://github.com/pooja-c07/real-time-driver-drowsiness-mlops.git
cd real-time-driver-drowsiness-mlops
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python main.py --check
pytest -q
ruff check src tests mlops scripts
```

### 2. Run the Tkinter Desktop App (requires webcam)

```bash
python main.py
```

### 3. Run the FastAPI Inference Service

```bash
PYTHONPATH=src uvicorn drowsiness.api:app --host 0.0.0.0 --port 8000
# Docs: http://127.0.0.1:8000/docs
```

### 4. Run with Docker Compose

```bash
docker compose up --build
curl http://127.0.0.1:8000/health
```

### 5. Run MLflow Experiments & UI

```bash
make train-all
python mlops/mlflow_demo.py
make mlflow-ui   # http://127.0.0.1:5000
```

## Dataset & ANOVA Summary

- **CNN (`models/best_eye_model.h5`)**: 64×64 grayscale eye-state classifier trained on the balanced MRL Eye dataset (`dataset/train`, `dataset/val`).
- **LSTM (`models/fatigue_lstm_model.keras`)**: 30×4 temporal classifier trained on `training/X_train.npy` (5,000 sequences) with `StandardScaler` (`models/scaler_mean.npy`, `models/scaler_scale.npy`).
- **ANOVA (`docs/anova_results.csv`, `docs/ANOVA_ANALYSIS.md`)**: One-way ANOVA across Alert / Mild Fatigue / Severe Fatigue showed significant separation for all 4 features (`Score` $\eta^2=0.9944$, `MAR` $\eta^2=0.9898$, `EAR` $\eta^2=0.9882$, `Pitch` $\eta^2=0.9819$).

## Known Limitations

- **Synthetic / overlapping LSTM sequences**: `training/X_train.npy` contains synthetic or overlapping 30-frame sequences, so `100%` test accuracy (`docs/lstm_test_results.json`) is **not** a real-world generalization estimate.
- **Domain & lighting gap**: The CNN was trained on MRL near-infrared eye crops and runs on RGB-to-grayscale webcam frames; low light or reflective eyewear can degrade predictions.
- **Assistive prototype**: Not validated for safety-critical automotive deployment. See [`models/MODEL_CARD.md`](models/MODEL_CARD.md).
