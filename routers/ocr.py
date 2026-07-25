"""
routers/ocr.py
--------------
POST /api/v1/document/ocr
Extracts printed / handwritten text from an ID card or document image.
"""

from __future__ import annotations

import gc
import logging

from fastapi import APIRouter, HTTPException, status

from schemas import OcrRequest, OcrResponse, OcrTextBlock, ErrorDetail
from services.image_utils import load_image, ImageLoadError
from services.ocr_service import run_ocr, OcrServiceError, is_engine_loaded

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/document", tags=["Document OCR"])


@router.post(
    "/ocr",
    response_model=OcrResponse,
    summary="Document OCR",
    description=(
        "Extract all text blocks and their bounding-box coordinates from a "
        "document image (ID card, passport, invoice, etc.) using PaddleOCR. "
        "Supply the image as a Base64 string or public HTTPS URL."
    ),
    responses={
        200: {"description": "OCR result returned successfully"},
        400: {"description": "Invalid or unreadable image", "model": ErrorDetail},
        503: {"description": "OCR engine not initialised", "model": ErrorDetail},
        422: {"description": "Request validation error"},
        500: {"description": "Internal OCR inference error", "model": ErrorDetail},
    },
)
async def document_ocr(payload: OcrRequest) -> OcrResponse:
    """
    Runs PaddleOCR on the supplied document image.

    - **image_base64 / image_url**: Source document image.
    - **language**: PaddleOCR language code (default `en`).

    Returns all detected text blocks with per-block confidence scores and
    the 4-corner bounding box for each text region.
    """

    # ------------------------------------------------------------------ #
    # Guard: ensure the OCR engine is ready
    # ------------------------------------------------------------------ #
    if not is_engine_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "OCR_ENGINE_NOT_READY",
                "message": "PaddleOCR engine is still initialising or failed to load.",
            },
        )

    # ------------------------------------------------------------------ #
    # 1. Load image into memory
    # ------------------------------------------------------------------ #
    try:
        img = await load_image(base64_str=payload.image_base64, url=payload.image_url)
    except ImageLoadError as exc:
        logger.warning("Image load failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "IMAGE_LOAD_ERROR", "message": str(exc)},
        ) from exc

    # ------------------------------------------------------------------ #
    # 2. Run OCR inference
    # ------------------------------------------------------------------ #
    try:
        result = run_ocr(img)
    except OcrServiceError as exc:
        logger.error("OCR service error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "OCR_SERVICE_ERROR", "message": str(exc)},
        ) from exc
    finally:
        try:
            del img
        except NameError:
            pass
        gc.collect()

    logger.info(
        "ocr | blocks=%d | avg_confidence=%.3f",
        result["total_blocks"],
        result["average_confidence"],
    )

    # ------------------------------------------------------------------ #
    # 3. Build typed response
    # ------------------------------------------------------------------ #
    return OcrResponse(
        text_blocks=[OcrTextBlock(**b) for b in result["text_blocks"]],
        full_text=result["full_text"],
        average_confidence=result["average_confidence"],
        total_blocks=result["total_blocks"],
    )
