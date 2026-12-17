# 5-Slide Presentation Notes & Rubric Alignment

## Slide 1 — Project Overview, Type & Architecture
- **Bullets**:
  - **Type (A)**: Full MLOps pipeline built around an existing real-time driver drowsiness mini-project (MediaPipe + 64×64 CNN + 30×4 LSTM + Tkinter).
  - End-to-end lifecycle: `params.yaml` versioning -> MLflow tracking & `@champion` registry -> FastAPI service -> Docker -> GitHub Actions CI/CD -> Render/HF Spaces.
  - **Strongest MLOps area**: Reproducible experiment tracking & model registry (`drowsiness-lstm`, `drowsiness-eye-cnn`) paired with automated CI + containerized FastAPI serving.
- **Screenshots**: README architecture diagram + `python main.py --check` output.
- **Speaker Notes**: Explain how we preserved the working Tkinter desktop app while extracting a headless, containerized FastAPI inference service and adding full MLOps governance around both models.

## Slide 2 — Data, Dependencies, Docker & Secret Management
- **Bullets**:
  - **Dataset & ANOVA**: 67,112 train / 16,780 val MRL eye images (CNN) and 5,000 30×4 sequences (LSTM); one-way ANOVA confirms significant class separation ($\eta^2 > 0.98$), with documented limitation that synthetic/overlapping sequences inflate accuracy.
  - **Dependency split**: `requirements.txt` (full dev/training/UI) vs. slim `requirements-api.txt` (headless `opencv-python-headless` + FastAPI + TF).
  - **Docker**: `python:3.12-slim`, non-root `appuser`, `HEALTHCHECK` on `/health`, `docker-compose.yml` with `./logs` volume.
  - **Secrets**: 100% env-var config (`os.getenv`), `.env.example`, zero secrets verified by `scripts/secret_scan.sh` in CI.
- **Screenshots**: `docs/anova_results.csv`, `docker ps` (healthy), `bash scripts/secret_scan.sh` pass.
- **Speaker Notes**: Highlight why `opencv-python-headless` and non-root execution keep the container small and secure, and how `secret_scan.sh` blocks accidental credential commits in CI.

## Slide 3 — Git History, MLflow Tracking & Config Versioning
- **Bullets**:
  - **Git workflow**: Small, meaningful commits across feature branches (`feat/reproducibility`, `fix/consistency`, `feat/mlflow`, `feat/api`, `feat/docker`, `feat/ci`, `docs/readme`) with both contributors in history.
  - **Config versioning**: `params.yaml` controls splits, architecture, and training hyperparameters.
  - **MLflow**: SQLite backend (`mlflow.db`), `drowsiness-detection` experiment, 6+ runs (3 LSTM + 3 CNN) logging per-epoch curves, classification reports, confusion matrices, git commit tags, and `@champion` Model Registry aliases.
- **Screenshots**: `git log --oneline --graph --all`, MLflow UI comparison & Model Registry `@champion`, `mlops/mlflow_demo.py` output.
- **Speaker Notes**: Walk through how `mlflow_utils.py` standardizes experiment setup, logs `params.yaml` + git commit hash, and promotes the highest `val_accuracy` version to `@champion`.

## Slide 4 — Testing & CI/CD Pipeline
- **Bullets**:
  - **Offline test suite (`pytest`)**: 13 unit & API integration tests (EAR/MAR geometry, scoring, scaler shapes, model inference, `/health`, `/predict/sequence`, `/predict/eye`, 422 validation, determinism, `/metrics`) — zero webcam or GPU required.
  - **Linting (`ruff`)**: Enforces style, imports, and bugbear checks across `src`, `tests`, `mlops`, `scripts`.
  - **GitHub Actions (`.github/workflows/ci.yml`)**: `lint-and-test` (secret scan + ruff + pytest + `--check`) -> `docker-build` (build + `curl /health` smoke test) -> `deploy` (Render hook on `main`).
- **Screenshots**: `pytest -q`, `ruff check`, GitHub Actions green workflow run.
- **Speaker Notes**: Emphasize that every PR is gated by offline tests, static analysis, secret scanning, and a live Docker `/health` smoke test before `main` can trigger deployment.

## Slide 5 — Deployment, Monitoring & Lessons Learned
- **Bullets**:
  - **Deployment**: `render.yaml` (`runtime: docker`, `DROWSINESS_LAZY_LOAD=1` for 512 MB free-tier memory) + Hugging Face Spaces Docker fallback (`docs/DEPLOY.md`).
  - **Monitoring**: Structured JSON logs in `logs/api.log` (`RotatingFileHandler` 1 MB × 3) + `/metrics` endpoint + `scripts/load_test.py` & `scripts/log_summary.py` (request count, error rate, avg & p95 latency, model version).
  - **Lessons Learned**:
    1. **Data drift detection**: Real-world webcam lighting/eyewear differs from MRL IR images; production needs input distribution & confidence drift alerts.
    2. **Remote tracking server**: Local `sqlite:///mlflow.db` works for demos, but team-scale MLOps needs a hosted MLflow server + object-store artifacts.
    3. **Real-world evaluation**: Synthetic/overlapping LSTM sequences give 100% test accuracy; held-out subject-disjoint webcam evaluation is essential before production.
- **Screenshots**: `load_test.py` + `log_summary.py` output, `/metrics` JSON, Render/HF deployment status.
- **Speaker Notes**: Connect the monitoring metrics (p95 latency, error rate, model version) to the three concrete next-step improvements.

## Slide 6 — Repository & Run Instructions
- **Repository**: `https://github.com/pooja-c07/real-time-driver-drowsiness-mlops`
- **Quick Commands**:
  - `python main.py --check`
  - `pytest -q && ruff check src tests mlops scripts`
  - `docker compose up --build`
  - `make train-all && make mlflow-ui`
