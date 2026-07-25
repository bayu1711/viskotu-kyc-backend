"""
main.py
-------
FastAPI application entrypoint.

Responsibilities:
- Application lifecycle management (startup model pre-loading)
- CORS configuration
- X-API-Key security middleware
- Router registration
- GET /health endpoint
- Global exception handlers
"""

from __future__ import annotations

import gc
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

import psutil
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import settings
from routers import analyze, ocr, verify
from schemas import ErrorDetail, HealthResponse
from services import face_service, ocr_service

# =========================================================================== #
#  Logging
# =========================================================================== #
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# =========================================================================== #
#  Lifespan — startup & shutdown
# =========================================================================== #

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Async lifespan context manager.

    STARTUP: Pre-load DeepFace model weights and initialise PaddleOCR so the
    first incoming request has no cold-start latency.

    SHUTDOWN: Trigger garbage collection to release memory.
    """
    # ----- STARTUP -----
    logger.info("═══ Viskotu KYC Service starting up ═══")
    logger.info("Pre-loading ML models — this may take a moment on first run …")

    t0 = time.perf_counter()

    # Pre-load DeepFace (ArcFace + FaceNet are most commonly used)
    try:
        face_service.preload_models(["ArcFace", "FaceNet"])
    except Exception as exc:  # noqa: BLE001
        logger.error("DeepFace pre-loading encountered errors: %s", exc)

    # Initialise PaddleOCR
    try:
        ocr_service.init_ocr_engine(
            lang=settings.ocr_lang,
            use_angle_cls=settings.ocr_use_angle_cls,
            use_gpu=settings.ocr_use_gpu,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("PaddleOCR initialisation encountered errors: %s", exc)

    elapsed = time.perf_counter() - t0
    logger.info("Model pre-loading completed in %.2f seconds.", elapsed)
    logger.info("═══ Service ready — listening on %s:%s ═══", settings.host, settings.port)

    yield  # ← Application runs here

    # ----- SHUTDOWN -----
    logger.info("═══ Viskotu KYC Service shutting down ═══")
    gc.collect()
    logger.info("Garbage collection complete. Goodbye.")


# =========================================================================== #
#  FastAPI Application
# =========================================================================== #

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "## Viskotu KYC Micro-API\n\n"
        "A stateless, developer-focused Model-as-a-Service API for:\n"
        "- **Face Verification** — Compare two face images (ID vs Selfie)\n"
        "- **Document OCR** — Extract text from ID cards / invoices\n"
        "- **Facial Analysis** — Detect age, gender, race, emotion\n\n"
        "All images are processed **in-memory only** — zero disk writes, zero PII storage."
    ),
    debug=settings.debug,
    lifespan=lifespan,
    contact={"name": "Viskotu Team", "url": "https://viskotu.com"},
    license_info={"name": "Proprietary"},
    openapi_tags=[
        {
            "name": "Face Verification",
            "description": "Compare two face images using ArcFace, FaceNet, or VGG-Face.",
        },
        {
            "name": "Document OCR",
            "description": "Extract text from document images using PaddleOCR.",
        },
        {
            "name": "Face Analysis",
            "description": "Detect age, gender, race, and emotion from facial images.",
        },
        {"name": "Health", "description": "Service health and readiness checks."},
    ],
)

# =========================================================================== #
#  CORS Middleware
# =========================================================================== #

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# =========================================================================== #
#  X-API-Key Security Middleware
#  ─────────────────────────────
#  Lightweight key-gate middleware.  In production, replace or augment this
#  with an API Gateway (Kong, AWS API GW, Unkey) that performs rate-limiting
#  and per-key billing.
# =========================================================================== #

EXCLUDED_PATHS = {"/health", "/docs", "/redoc", "/openapi.json"}


@app.middleware("http")
async def api_key_middleware(request: Request, call_next):
    """
    Enforce X-API-Key on all routes except health/docs endpoints.
    Returns HTTP 401 if the key is missing or HTTP 403 if invalid.
    """
    if request.url.path in EXCLUDED_PATHS or request.method == "OPTIONS":
        return await call_next(request)

    api_key = request.headers.get(settings.api_key_header)

    if not api_key:
        return JSONResponse(
            status_code=status.HTTP_401_UNAUTHORIZED,
            content={
                "code": "MISSING_API_KEY",
                "message": f"Header '{settings.api_key_header}' is required.",
            },
        )

    if api_key not in settings.api_key_set:
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={
                "code": "INVALID_API_KEY",
                "message": "The provided API key is not valid.",
            },
        )

    return await call_next(request)


# =========================================================================== #
#  Global Exception Handlers
# =========================================================================== #

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Return a consistent JSON error structure for all HTTP exceptions."""
    detail = exc.detail
    if isinstance(detail, dict):
        return JSONResponse(status_code=exc.status_code, content=detail)
    return JSONResponse(
        status_code=exc.status_code,
        content={"code": "HTTP_ERROR", "message": str(detail)},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler — prevents raw stack traces from leaking to clients."""
    logger.error("Unhandled exception on %s %s: %s", request.method, request.url, exc, exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "code": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected internal error occurred. Please try again.",
        },
    )


# =========================================================================== #
#  Router Registration
# =========================================================================== #

app.include_router(verify.router)
app.include_router(ocr.router)
app.include_router(analyze.router)

# =========================================================================== #
#  Health Endpoint
# =========================================================================== #

@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Service Health Check",
    description=(
        "Returns the current health status of the service, process memory usage, "
        "and the load status of each ML model."
    ),
)
async def health_check() -> HealthResponse:
    """
    Lightweight health check suitable for use by load balancers and orchestrators.

    Memory values are measured using ``psutil`` against the current process.
    """
    proc = psutil.Process()
    mem_info = proc.memory_info()

    models_status: dict[str, bool] = {
        **face_service.get_models_loaded(),
        "PaddleOCR": ocr_service.is_engine_loaded(),
    }

    return HealthResponse(
        status="ok",
        version=settings.app_version,
        memory_rss_mb=round(mem_info.rss / (1024 ** 2), 2),
        memory_vms_mb=round(mem_info.vms / (1024 ** 2), 2),
        models_loaded=models_status,
    )


# =========================================================================== #
#  Dev Entry Point
# =========================================================================== #

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="debug" if settings.debug else "info",
        workers=1,  # single worker for stateless CPU inference
    )
