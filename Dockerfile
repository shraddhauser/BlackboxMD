# Hugging Face Space (Docker SDK, CPU basic). Local run:
#   docker build -t blackboxmd . && docker run -p 7860:7860 blackboxmd

# --- frontend build ---
FROM node:20-slim AS frontend
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
# AnalyticsView.jsx imports ../results/metrics_v3_cv.json
COPY results/metrics_v3_cv.json /build/results/metrics_v3_cv.json
RUN npm run build

# --- app ---
FROM python:3.11-slim
# HF Spaces run the container as uid 1000
RUN useradd --create-home --uid 1000 app
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba

RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Checkpoint to serve; must be an asset of the v1.0-weights release (see scripts/download_weights.py).
ARG WEIGHTS=best_densenet121.pth
COPY scripts/download_weights.py scripts/download_weights.py
RUN python scripts/download_weights.py ${WEIGHTS}

COPY server.py ./
COPY xai/ xai/
COPY samples/ samples/
COPY models/calibration.json models/calibration.json
# Only the image the React UI needs; the legacy UI is not part of the demo.
COPY legacy_ui/placeholder.png legacy_ui/placeholder.png
COPY --from=frontend /build/frontend/dist frontend/dist
RUN mkdir -p results && chown -R app:app /app
USER app

EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
