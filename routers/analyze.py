"""
routers/analyze.py
------------------
POST /api/v1/face/analyze
Returns age, gender, race, and emotion attributes for all detected faces.
"""

from __future__ import annotations

import gc
import logging

from fastapi import APIRouter, HTTPException, status

from schemas import (
    FaceAnalyzeRequest,
    FaceAnalyzeResponse,
    FaceAnalysisResult,
    FaceRegion,
    GenderResult,
    RaceResult,
    EmotionResult,
    ErrorDetail,
)
from services.image_utils import load_image, ImageLoadError
from services.face_service import (
    analyze_face,
    FaceNotDetectedError,
    FaceServiceError,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/face", tags=["Face Analysis"])


@router.post(
    "/analyze",
    response_model=FaceAnalyzeResponse,
    summary="Facial Attribute Analysis",
    description=(
        "Detect and analyse facial attributes — age, gender, race, emotion — "
        "for every face present in the image. "
        "Supply the image as a Base64 string or public HTTPS URL."
    ),
    responses={
        200: {"description": "Analysis result returned successfully"},
        400: {"description": "Invalid image or no face detected", "model": ErrorDetail},
        422: {"description": "Request validation error"},
        500: {"description": "Internal inference error", "model": ErrorDetail},
    },
)
async def face_analyze(payload: FaceAnalyzeRequest) -> FaceAnalyzeResponse:
    """
    Runs DeepFace attribute analysis on the supplied image.

    - **image_base64 / image_url**: Source image.
    - **actions**: Which attributes to extract — any subset of `['age', 'gender', 'race', 'emotion']`.
    - **detector_backend**: Face detection backend (`retinaface` recommended).
    """

    # ------------------------------------------------------------------ #
    # 1. Load image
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
    # 2. Run DeepFace analysis
    # ------------------------------------------------------------------ #
    try:
        raw_results = analyze_face(
            img=img,
            actions=payload.actions,
            detector_backend=payload.detector_backend,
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
        try:
            del img
        except NameError:
            pass
        gc.collect()

    # ------------------------------------------------------------------ #
    # 3. Build typed response
    # ------------------------------------------------------------------ #
    analysis_results: list[FaceAnalysisResult] = []

    for face_data in raw_results:
        region_data = face_data.get("face_region", {})
        region = FaceRegion(
            x=region_data.get("x", 0),
            y=region_data.get("y", 0),
            w=region_data.get("w", 0),
            h=region_data.get("h", 0),
        )

        gender_obj: GenderResult | None = None
        if "gender" in payload.actions and "gender" in face_data:
            g = face_data["gender"]
            gender_obj = GenderResult(
                dominant_gender=g["dominant_gender"],
                scores=g["scores"],
            )

        race_obj: RaceResult | None = None
        if "race" in payload.actions and "race" in face_data:
            r = face_data["race"]
            race_obj = RaceResult(
                dominant_race=r["dominant_race"],
                scores=r["scores"],
            )

        emotion_obj: EmotionResult | None = None
        if "emotion" in payload.actions and "emotion" in face_data:
            e = face_data["emotion"]
            emotion_obj = EmotionResult(
                dominant_emotion=e["dominant_emotion"],
                scores=e["scores"],
            )

        analysis_results.append(
            FaceAnalysisResult(
                face_index=face_data["face_index"],
                face_region=region,
                age=face_data.get("age"),
                gender=gender_obj,
                race=race_obj,
                emotion=emotion_obj,
                is_real=face_data.get("is_real"),
                antispoof_score=face_data.get("antispoof_score"),
            )
        )

    del raw_results
    gc.collect()

    logger.info(
        "analyze | faces=%d | actions=%s",
        len(analysis_results),
        payload.actions,
    )

    return FaceAnalyzeResponse(
        faces_detected=len(analysis_results),
        results=analysis_results,
        actions_performed=payload.actions,
    )
