FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Runtime/system deps used by OpenCV, OCR, and common scientific packages.
# rust/cargo are required to rebuild chromadb for non-AVX CPUs.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    rustc \
    cargo \
    pkg-config \
    libssl-dev \
    curl \
    protobuf-compiler \
    libprotobuf-dev \
    libglib2.0-0 \
    libgl1 \
    tesseract-ocr \
    fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first to maximize Docker layer caching.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 && \
    pip install -r /tmp/requirements.txt


# Copy backend source.
COPY . /app

RUN chmod +x entrypoint.sh

# Create a group/user matching the host UID/GID (passed at build time).
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} appuser && \
    useradd -u ${UID} -g appuser -m appuser && \
    chown -R appuser:appuser /app

USER appuser

WORKDIR /app
EXPOSE 8000

CMD ["/app/entrypoint.sh"]