# 5-Slide Course Evaluation — Screenshot & Evidence Checklist

Run these exact commands and capture screenshots for each slide.

## Slide 1 — Overview & Architecture
- Repo home page on GitHub (`https://github.com/pooja-c07/real-time-driver-drowsiness-mlops`) showing README + Mermaid diagram + CI badge.
- Model check output:
  ```bash
  python main.py --check
  ```

## Slide 2 — Data, Dependencies, Docker & Secret Management
- ANOVA results:
  ```bash
  python training/feature_anova.py
  cat docs/anova_results.csv
  ```
- Docker build, running container & healthcheck:
  ```bash
  docker compose up --build -d
  docker ps
  curl -s http://127.0.0.1:8000/health
  ```
- Secret-management proof (zero hardcoded secrets):
  ```bash
  bash scripts/secret_scan.sh
  ```

## Slide 3 — Git History, MLflow Tracking & Config Versioning
- Branch/merge graph showing both contributors:
  ```bash
  git log --oneline --graph --all -n 20
  ```
- MLflow UI (`http://127.0.0.1:5000`) showing `drowsiness-detection` experiment (6+ runs), metric comparison chart, artifacts, and `drowsiness-lstm` / `drowsiness-eye-cnn` `@champion` alias:
  ```bash
  make mlflow-ui
  ```
- Champion model demo:
  ```bash
  python mlops/mlflow_demo.py
  ```

## Slide 4 — Testing & CI/CD Pipeline
- Offline unit + API tests & linter:
  ```bash
  pytest -q
  ruff check src tests mlops scripts
  ```
- GitHub Actions **Actions** tab showing green `lint-and-test`, `docker-build`, and `deploy` jobs.

## Slide 5 — Deployment, Monitoring & Lessons Learned
- Live API endpoints (`/health`, `/predict/sequence`, `/metrics`):
  ```bash
  curl -s http://127.0.0.1:8000/health
  curl -s -X POST http://127.0.0.1:8000/predict/sequence -H "Content-Type: application/json" -d '{"sequence": [[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0],[0.3,0.2,0.0,10.0]]}'
  curl -s http://127.0.0.1:8000/metrics
  ```
- Load test & structured log summary:
  ```bash
  python scripts/load_test.py --requests 20
  python scripts/log_summary.py
  ```
- Render / Hugging Face Spaces live service dashboard screenshot.
