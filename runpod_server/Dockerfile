FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf_cache \
    PORT=8000 \
    PORT_HEALTH=8000 \
    HEALTH_CHECK_PATH=/ping

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libc6-dev curl \
    && rm -rf /var/lib/apt/lists/*

# PyTorch 2.13.0 + CUDA 13.2 + matching Triton + NATTEN 0.21.7 prebuilt wheel
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cu132 \
        "torch==2.13.0+cu132" \
    && pip install --no-deps \
        "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.7/natten-0.21.7%2Btorch2130cu132-cp312-cp312-linux_x86_64.whl" \
    && pip install \
        "packaging" \
        "accelerate>=0.31.0" \
        "diffusers>=0.41.0" \
        "huggingface-hub>=1.32,<2" \
        "numpy>=1.26" \
        "Pillow>=10.0" \
        "safetensors>=0.8" \
        "transformers>=5.20,<6" \
        "click>=8.1" \
        "loguru>=0.7" \
        "omegaconf>=2.3" \
        "pydantic>=2.0" \
        "fastapi>=0.115" \
        "uvicorn[standard]>=0.30"

WORKDIR /app
COPY pyproject.toml LICENSE README.md ./
COPY src ./src
COPY runpod_server ./runpod_server

RUN pip install --no-deps .

EXPOSE 8000
CMD ["sh", "-c", "uvicorn runpod_server.app:app --host 0.0.0.0 --port ${PORT:-8000}"]
