# ──────────────────────────────────────────────────────────────────────────────
# Viskotu KYC Micro-API — Production Dockerfile
#
# Build: docker build -t viskotu-kyc-api .
# Run:   docker run -p 8000:8000 -e VALID_API_KEYS=my-secret-key viskotu-kyc-api
# ──────────────────────────────────────────────────────────────────────────────

# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

# Suppress interactive prompts during apt operations
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

# System dependencies required for:
# - OpenCV headless  (libGL, libglib)
# - PaddlePaddle     (libgomp)
# - RetinaFace/MTCNN (libSM, libXext)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libfontconfig1 \
        wget \
        curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /install

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .

# Install Python dependencies into a prefix directory
RUN pip install --upgrade pip setuptools wheel \
    && pip install --prefix=/install/pkg -r requirements.txt

# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    # Python
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONFAULTHANDLER=1 \
    # PaddleOCR - suppress download prompts
    FLAGS_allocator_strategy=auto_growth \
    # DeepFace model cache inside container
    DEEPFACE_HOME=/app/.deepface \
    # Application
    PORT=8000

# Minimal runtime system libs
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libfontconfig1 \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Copy installed Python packages from builder stage
COPY --from=builder /install/pkg /usr/local

# Create non-root application user for security
RUN groupadd --gid 1001 appgroup \
    && useradd --uid 1001 --gid appgroup --shell /bin/bash --create-home appuser

WORKDIR /app

# Copy application source code
COPY --chown=appuser:appgroup . .

# Create writable directories for model caches
RUN mkdir -p /app/.deepface /app/.paddleocr \
    && chown -R appuser:appgroup /app

# ── Optional: Pre-download model weights at build time ──────────────────────
# Uncomment to bake models into the image (larger image, faster cold-start):
# RUN python -c "from deepface import DeepFace; DeepFace.build_model('ArcFace')"
# RUN python -c "from paddleocr import PaddleOCR; PaddleOCR(use_angle_cls=True, lang='en', show_log=False)"

# Drop to non-root user
USER appuser

# Expose API port
EXPOSE 8000

# Health check for Docker / Kubernetes liveness probes
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# ── Entrypoint ────────────────────────────────────────────────────────────────
# - 1 worker  : stateless CPU inference (scale by running multiple containers)
# - timeout   : 120s for heavy inference requests
# - access-log: structured logging suitable for log aggregators
CMD ["uvicorn", "main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--timeout-keep-alive", "30", \
     "--log-level", "info", \
     "--access-log"]
