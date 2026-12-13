FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend
# CPU build of PyTorch (switch the index URL for CUDA images, e.g. .../whl/cu124)
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install torch torchvision --index-url ${TORCH_INDEX}
COPY backend/requirements.txt .
RUN pip install -r requirements.txt

COPY backend/ /app/backend/
ENV AUTOINSPECT_YOLO_WEIGHTS=/app/weights/autoinspect-seg.pt \
    AUTOINSPECT_PATCHCORE_BANK=/app/weights/patchcore_bank.pt \
    AUTOINSPECT_STORAGE_DIR=/app/storage \
    YOLO_CONFIG_DIR=/tmp/ultralytics
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs http://localhost:8000/api/v1/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
