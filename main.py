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

import os
import gc
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

# Fix for PaddleOCR / OpenMP crash on macOS (libc++abi: terminating due to uncaught exception of type std::__1::system_error)
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
os.environ["OMP_NUM_THREADS"] = "1"

import psutil
from fastapi import FastAPI, HTTPException, Request, status, Security, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.security import APIKeyHeader
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles

from config import settings
from routers import analyze, ocr, verify, admin, billing
from schemas import ErrorDetail, HealthResponse
from services import face_service, ocr_service
from database import init_db, get_db, APIKey, SystemConfig
from sqlalchemy.orm import Session
import json

# =========================================================================== #
#  Router Registration
# =========================================================================== #

app.include_router(verify.router, dependencies=[Depends(verify_api_key)])
app.include_router(ocr.router, dependencies=[Depends(verify_api_key)])
app.include_router(analyze.router, dependencies=[Depends(verify_api_key)])
app.include_router(admin.router)
app.include_router(billing.router, prefix="/api/v1")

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
    logger.info("Initializing database...")
    init_db()
    logger.info("Pre-loading ML models — this may take a moment on first run …")

    t0 = time.perf_counter()

    # Pre-load DeepFace (ArcFace is most commonly used) and EasyOCR
    try:
        face_service.preload_models(["ArcFace"])
        ocr_service.get_reader()
    except Exception as exc:  # noqa: BLE001
        logger.error("ML model pre-loading encountered errors: %s", exc)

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
    docs_url=None,  # Disabled to use custom Swagger UI with favicon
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

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", tags=["System"], summary="API Root Homepage")
async def root():
    return {
        "message": "Welcome to the Viskotu KYC Micro-API",
        "docs_url": "/docs",
        "health_url": "/health",
        "status": "online"
    }

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    return FileResponse("static/favicon.ico")

@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=app.title + " - Swagger UI",
        oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
        swagger_js_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js",
        swagger_css_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css",
        swagger_favicon_url="/favicon.ico",
    )

# =========================================================================== #
#  CORS Middleware
# =========================================================================== #

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

limiter = Limiter(key_func=get_remote_address, default_limits=["10/minute"])
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.add_middleware(SlowAPIMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# =========================================================================== #
#  X-API-Key Security Dependency
#  ─────────────────────────────
#  Lightweight key-gate dependency. In production, replace or augment this
#  with an API Gateway (Kong, AWS API GW, Unkey) that performs rate-limiting
#  and per-key billing.
# =========================================================================== #

api_key_header_scheme = APIKeyHeader(name=settings.api_key_header, auto_error=False)

async def verify_api_key(
    api_key: str = Security(api_key_header_scheme),
    db: Session = Depends(get_db)
):
    """
    Enforce X-API-Key on protected routes.
    Raises HTTP 401 if the key is missing or HTTP 403 if invalid.
    """
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "code": "MISSING_API_KEY",
                "message": f"Header '{settings.api_key_header}' is required.",
            },
        )

    db_key = db.query(APIKey).filter(APIKey.key == api_key, APIKey.is_active == True).first()
    
    if not db_key and api_key not in settings.api_key_set:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "INVALID_API_KEY",
                "message": "The provided API key is not valid.",
            },
        )
        
    if db_key:
        db_key.usage_count += 1
        db.commit()
        
    return api_key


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

app.include_router(verify.router, dependencies=[Depends(verify_api_key)])
app.include_router(ocr.router, dependencies=[Depends(verify_api_key)])
app.include_router(analyze.router, dependencies=[Depends(verify_api_key)])
app.include_router(admin.router)

@app.get("/config", tags=["System"])
async def get_public_config(db: Session = Depends(get_db)):
    configs = db.query(SystemConfig).all()
    return {c.key: json.loads(c.value) for c in configs}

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
        "EasyOCR": ocr_service.is_engine_loaded(),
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
