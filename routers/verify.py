"""
routers/verify.py
-----------------
POST /api/v1/face/verify
Compares two face images and returns a match decision.
"""

from __future__ import annotations

import gc
import logging

from fastapi import APIRouter, HTTPException, status

from schemas import FaceVerifyRequest, FaceVerifyResponse, ErrorDetail
from services.image_utils import load_image, ImageLoadError
from services.face_service import (
    verify_faces,
    FaceNotDetectedError,
    FaceServiceError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/face", tags=["Face Verification"])


@router.post(
    "/verify",
    response_model=FaceVerifyResponse,
    summary="Face Verification",
    description=(
        "Compare two face images (ID photo vs selfie, selfie vs selfie, etc.) "
        "and determine whether they belong to the same person. "
        "Supply images as Base64 strings or public HTTPS URLs."
    ),
    responses={
        200: {"description": "Verification result returned successfully"},
        400: {"description": "Invalid input or face not detected", "model": ErrorDetail},
        422: {"description": "Request validation error"},
        500: {"description": "Internal inference error", "model": ErrorDetail},
    },
)
async def face_verify(payload: FaceVerifyRequest) -> FaceVerifyResponse:
    """
    Compares two facial images using the specified DeepFace model.

    - **img1_base64 / img1_url**: First face (e.g., ID document photo).
    - **img2_base64 / img2_url**: Second face (e.g., live selfie).
    - **model_name**: Recognition backbone — `ArcFace` (default), `FaceNet`, `VGG-Face`, `Facenet512`.
    - **detector_backend**: Detection algorithm — `retinaface` (default), `mtcnn`, `opencv`.
    - **distance_metric**: `cosine` (default), `euclidean`, `euclidean_l2`.
    """

    # ------------------------------------------------------------------ #
    # 1. Load images into memory
    # ------------------------------------------------------------------ #
    try:
        img1 = await load_image(base64_str=payload.img1_base64, url=payload.img1_url)
        img2 = await load_image(base64_str=payload.img2_base64, url=payload.img2_url)
    except ImageLoadError as exc:
        logger.warning("Image load failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "IMAGE_LOAD_ERROR", "message": str(exc)},
        ) from exc

    # ------------------------------------------------------------------ #
    # 2. Run face verification
    # ------------------------------------------------------------------ #
    try:
        result = verify_faces(
            img1=img1,
            img2=img2,
            model_name=payload.model_name,
            detector_backend=payload.detector_backend,
            distance_metric=payload.distance_metric,
        )
    except FaceNotDetectedError as exc:
        logger.info("Face not detected: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "FACE_NOT_DETECTED", "message": str(exc)},
        ) from exc
    except FaceServiceError as exc:
        logger.error("Face service error: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "FACE_SERVICE_ERROR", "message": str(exc)},
        ) from exc
    finally:
        # Explicit cleanup regardless of success/failure path
        try:
            del img1, img2
        except NameError:
            pass
        gc.collect()

    logger.info(
        "verify | model=%s | match=%s | distance=%.4f",
        payload.model_name,
        result["match"],
        result["distance"],
    )

    return FaceVerifyResponse(**result)
