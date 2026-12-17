FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    KERAS_HOME=/tmp/.keras \
    LOG_DIR=/app/logs \
    PORT=8000

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/
COPY models/ ./models/

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/logs /tmp/.keras \
    && chown -R appuser:appuser /app /tmp/.keras

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health')" || exit 1

CMD ["sh", "-c", "uvicorn drowsiness.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
