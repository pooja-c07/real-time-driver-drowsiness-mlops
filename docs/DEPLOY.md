# Deployment Guide (Render & Hugging Face Spaces)

The headless FastAPI inference service (`src/drowsiness/api.py`) is packaged with `Dockerfile` and `requirements-api.txt` for cloud deployment.

## Option 1: Render (Primary — `render.yaml`)

1. Push the repository to GitHub (with `models/` committed so the container has the CNN, LSTM, scaler, and MediaPipe assets).
2. In the Render Dashboard, choose **New + -> Blueprint** and select this repository. Render reads `render.yaml` automatically (`runtime: docker`, `healthCheckPath: /health`).
3. **Free-tier memory note**: Render's free tier has 512 MB RAM, while TensorFlow + both Keras models can approach or exceed that limit during eager startup. `render.yaml` sets `DROWSINESS_LAZY_LOAD=1` so `/health` responds immediately and models load on the first inference request. For sustained production traffic with eager loading, use a Starter (1 GB+) or Standard instance.
4. Copy the service's **Deploy Hook URL** from Render Settings and add it as a GitHub repository secret named `RENDER_DEPLOY_HOOK` so `.github/workflows/ci.yml` triggers automatic deploys on pushes to `main`.

## Option 2: Hugging Face Spaces (Docker Fallback — 16 GB RAM Free)

If Render's 512 MB free tier hits an OOM kill when loading TensorFlow:

1. Create a new **Space** on Hugging Face and select **Docker** as the SDK.
2. Add a `README.md` Space header (or push this repo) with `app_port: 7860` and set `PORT=7860` in Space Variables (or let `Dockerfile` use `$PORT`).
3. Push `Dockerfile`, `requirements-api.txt`, `src/`, and `models/` to the Space remote.
4. Verify `GET /health` and `POST /predict/sequence` via the Space URL.
