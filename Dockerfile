FROM python:3.11-slim-bookworm

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 libgfortran5 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
RUN python -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.10.0+cpu torchvision==0.25.0+cpu \
    && python -m pip install --no-cache-dir transformers==5.25.0

COPY ocr_api.py serve.py ./
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    PADDLE_PDX_CACHE_HOME=/root/.cache/paddlex \
    HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1
EXPOSE 8866
CMD ["sh", "-c", "exec python -m uvicorn serve:create_app --factory --host 0.0.0.0 --port 8866 --no-access-log >> /logs/service.log 2>&1"]
