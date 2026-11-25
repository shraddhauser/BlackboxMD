# Hugging Face Space (Docker SDK, CPU basic). Local run:
#   docker build -t blackboxmd . && docker run -p 7860:7860 blackboxmd

# --- frontend build ---
FROM node:20-slim AS frontend
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# --- app ---
FROM python:3.11-slim
# HF Spaces run the container as uid 1000
RUN useradd --create-home --uid 1000 app
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba

COPY requirements.txt ./
RUN pip install --no-cache-dir $(grep -E '^(torch|torchvision)==' requirements.txt) \
        --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Checkpoint to serve (see scripts/download_weights.py). models/calibration.json holds its temperature.
ARG WEIGHTS=densenet121_v2.pth
COPY scripts/download_weights.py scripts/download_weights.py
RUN python scripts/download_weights.py ${WEIGHTS}

COPY server.py ./
COPY xai/ xai/
COPY samples/ samples/
COPY models/calibration.json models/calibration.json
COPY --from=frontend /build/frontend/dist frontend/dist
RUN mkdir -p results && chown -R app:app /app
USER app

EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
