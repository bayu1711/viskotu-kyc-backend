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

from schemas import FaceVerifyRequest, FaceVerifyResponse, FaceVerifyEnsembleRequest, FaceVerifyEnsembleResponse, ErrorDetail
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
            anti_spoofing=payload.anti_spoofing,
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


@router.post(
    "/verify-ensemble",
    response_model=FaceVerifyEnsembleResponse,
    summary="Multi-Model Face Verification",
    description=(
        "Compare two face images against multiple recognition models sequentially. "
        "Returns an aggregated majority vote and individual results for each model."
    ),
    responses={
        200: {"description": "Ensemble verification result returned successfully"},
        400: {"description": "Invalid input or face not detected", "model": ErrorDetail},
        422: {"description": "Request validation error"},
        500: {"description": "Internal inference error", "model": ErrorDetail},
    },
)
async def face_verify_ensemble(payload: FaceVerifyEnsembleRequest) -> FaceVerifyEnsembleResponse:
    import asyncio
    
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
    # 2. Run face verification across multiple models
    # ------------------------------------------------------------------ #
    results: list[FaceVerifyResponse] = []
    
    try:
        loop = asyncio.get_running_loop()
        
        for model_name in payload.models:
            # We run sequentially to avoid overloading RAM or triggering DeepFace C++ crashes
            # run_in_executor allows FastAPI to stay responsive to other requests
            res = await loop.run_in_executor(
                None,
                lambda m=model_name: verify_faces(
                    img1=img1,
                    img2=img2,
                    model_name=m,
                    detector_backend=payload.detector_backend,
                    distance_metric=payload.distance_metric,
                    anti_spoofing=payload.anti_spoofing,
                )
            )
            results.append(FaceVerifyResponse(**res))
            
    except FaceNotDetectedError as exc:
        logger.info("Face not detected during ensemble: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "FACE_NOT_DETECTED", "message": str(exc)},
        ) from exc
    except FaceServiceError as exc:
        logger.error("Face service error during ensemble: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "FACE_SERVICE_ERROR", "message": str(exc)},
        ) from exc
    finally:
        try:
            del img1, img2
        except NameError:
            pass
        gc.collect()

    # ------------------------------------------------------------------ #
    # 3. Aggregate Results
    # ------------------------------------------------------------------ #
    total_models = len(results)
    positive_matches = sum(1 for r in results if r.match)
    
    # Majority vote logic: > 50%
    final_match = positive_matches > (total_models / 2)
    
    # Average similarity
    avg_conf = sum(r.similarity_confidence for r in results) / total_models if total_models > 0 else 0.0

    logger.info(
        "verify-ensemble | models=%s | final_match=%s | positive=%d/%d | avg_conf=%.4f",
        payload.models,
        final_match,
        positive_matches,
        total_models,
        avg_conf,
    )

    return FaceVerifyEnsembleResponse(
        final_match=final_match,
        average_confidence=round(avg_conf, 4),
        total_models_run=total_models,
        positive_matches=positive_matches,
        results=results,
    )
