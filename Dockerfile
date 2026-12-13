FROM python:3.11-slim

# System dependencies for OpenCV headless & video decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000 required by Hugging Face Spaces)
RUN useradd -m -u 1000 user

WORKDIR /app

# Install CPU PyTorch first, then remaining app dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application source
COPY --chown=user:user backend /app/backend
COPY --chown=user:user frontend /app/frontend
COPY --chown=user:user scripts /app/scripts
COPY --chown=user:user run.py /app/run.py

RUN mkdir -p /app/.cache/models /app/.cache/huggingface /app/.cache/ultralytics /app/uploads /app/outputs && \
    chown -R user:user /app

USER user

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    HOST=0.0.0.0 \
    PORT=7860 \
    USE_TF=0 \
    USE_TORCH=1 \
    TRANSFORMERS_NO_ADVISORY_WARNINGS=1 \
    HF_HOME=/app/.cache/huggingface \
    YOLO_CONFIG_DIR=/app/.cache/ultralytics

# Pre-download YuNet, ViT emotion classifier, and YOLOv8n during build for instant startup
RUN python /app/scripts/download_models.py

EXPOSE 7860

CMD ["python", "/app/run.py"]
