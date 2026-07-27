"""
services/face_service.py
------------------------
DeepFace wrapper for:
  1. Face Verification   – compare two images
  2. Face Embedding      – extract raw embedding vector
  3. Facial Analysis     – age, gender, race, emotion attributes

All operations are stateless and in-memory.
DeepFace model backends are pre-loaded on startup to eliminate cold-start latency.
"""

from __future__ import annotations

import gc
import logging
from typing import Any, Optional

import cv2
import numpy as np

from config import settings

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Pre-warm tracking
# ------------------------------------------------------------------ #
_models_loaded: dict[str, bool] = {}


def get_models_loaded() -> dict[str, bool]:
    return dict(_models_loaded)


def preload_models(models: list[str] | None = None) -> None:
    """
    Pre-warm DeepFace model weights so the first request has no cold-start.

    DeepFace lazily downloads and caches model weights into ~/.deepface on the
    first use.  Calling ``DeepFace.build_model`` here ensures the weights are
    cached and the in-memory graph is compiled before traffic arrives.

    Parameters
    ----------
    models : list[str], optional
        Model names to preload. Defaults to ArcFace + FaceNet.
    """
    import deepface.DeepFace as df_module  # noqa: PLC0415

    target_models = models or ["ArcFace", "FaceNet"]

    for model_name in target_models:
        try:
            logger.info("Pre-loading DeepFace model: %s …", model_name)
            df_module.build_model(model_name)
            _models_loaded[model_name] = True
            logger.info("✓ Model '%s' loaded.", model_name)
        except Exception as exc:  # noqa: BLE001
            logger.error("✗ Failed to load model '%s': %s", model_name, exc, exc_info=True)
            _models_loaded[model_name] = False


# ------------------------------------------------------------------ #
# Custom Exceptions
# ------------------------------------------------------------------ #

class FaceServiceError(Exception):
    """Generic error from the face service layer."""


class FaceNotDetectedError(FaceServiceError):
    """Raised when a face cannot be detected in the provided image."""


# ------------------------------------------------------------------ #
# Internal Helpers
# ------------------------------------------------------------------ #

def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR (OpenCV default) to RGB (DeepFace default)."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _extract_face_region(region_data: Any) -> dict:
    """Safely extract a face region dict from DeepFace output."""
    try:
        if isinstance(region_data, dict):
            return {
                "x": int(region_data.get("x", 0)),
                "y": int(region_data.get("y", 0)),
                "w": int(region_data.get("w", 0)),
                "h": int(region_data.get("h", 0)),
            }
    except Exception:  # noqa: BLE001
        pass
    return {"x": 0, "y": 0, "w": 0, "h": 0}


# ------------------------------------------------------------------ #
# Public API
# ------------------------------------------------------------------ #

def verify_faces(
    img1: np.ndarray,
    img2: np.ndarray,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
    distance_metric: str = "cosine",
    anti_spoofing: bool = False,
) -> dict:
    """
    Verify whether two face images belong to the same person.

    Parameters
    ----------
    img1, img2 : np.ndarray
        BGR image arrays (from OpenCV / image_utils).
    model_name : str
        Recognition model (ArcFace, FaceNet, VGG-Face …).
    detector_backend : str
        Detection backend (retinaface, mtcnn, opencv …).
    distance_metric : str
        cosine | euclidean | euclidean_l2

    Returns
    -------
    dict
        {match, distance, threshold, similarity_confidence,
         model_used, detector_used, distance_metric}
    """
    import deepface.DeepFace as df  # noqa: PLC0415

    # DeepFace expects RGB numpy arrays
    rgb1 = _bgr_to_rgb(img1)
    rgb2 = _bgr_to_rgb(img2)

    try:
        faces1 = df.extract_faces(img_path=rgb1, detector_backend=detector_backend, enforce_detection=settings.enforce_face_detection, anti_spoofing=anti_spoofing)
        if len(faces1) > 1:
            raise FaceServiceError("Multiple faces detected in Image 1. Please provide an image with exactly one face.")
        
        faces2 = df.extract_faces(img_path=rgb2, detector_backend=detector_backend, enforce_detection=settings.enforce_face_detection, anti_spoofing=anti_spoofing)
        if len(faces2) > 1:
            raise FaceServiceError("Multiple faces detected in Image 2. Please provide an image with exactly one face.")

        is_real = None
        antispoof_score = None
        if anti_spoofing:
            f1_real = faces1[0].get("is_real", True)
            f2_real = faces2[0].get("is_real", True)
            f1_score = faces1[0].get("antispoof_score", 0.0)
            f2_score = faces2[0].get("antispoof_score", 0.0)
            
            is_real = bool(f1_real and f2_real)
            antispoof_score = float(min(f1_score, f2_score))
            
            if not is_real:
                return {
                    "match": False,
                    "distance": 1.0,
                    "threshold": 0.0,
                    "similarity_confidence": 0.0,
                    "model_used": model_name,
                    "detector_used": detector_backend,
                    "distance_metric": distance_metric,
                    "is_real": False,
                    "antispoof_score": round(antispoof_score, 4),
                }

        result = df.verify(
            img1_path=rgb1,
            img2_path=rgb2,
            model_name=model_name,
            detector_backend=detector_backend,
            distance_metric=distance_metric,
            enforce_detection=settings.enforce_face_detection,
            align=True,
            anti_spoofing=anti_spoofing,
        )
    except ValueError as exc:
        if "Spoof detected" in str(exc):
            return {
                "match": False,
                "distance": 1.0,
                "threshold": 0.0,
                "similarity_confidence": 0.0,
                "model_used": model_name,
                "detector_used": detector_backend,
                "distance_metric": distance_metric,
                "is_real": False,
                "antispoof_score": 0.0,
            }
        raise FaceNotDetectedError(f"Face not detected: {exc}") from exc
    except Exception as exc:
        raise FaceServiceError(f"DeepFace verify failed: {exc}") from exc
    finally:
        del rgb1, rgb2, img1, img2
        gc.collect()

    distance: float = float(result.get("distance", 0.0))
    threshold: float = float(result.get("threshold", 0.0))
    matched: bool = bool(result.get("verified", False))

    # Normalise distance to a [0, 1] similarity score
    # For cosine distance: sim = 1 - distance (already in [0, 1])
    # For euclidean: we cap at threshold * 2 for a rough normalisation
    if distance_metric == "cosine":
        similarity = float(np.clip(1.0 - distance, 0.0, 1.0))
    else:
        max_dist = max(threshold * 2, 1e-6)
        similarity = float(np.clip(1.0 - (distance / max_dist), 0.0, 1.0))

    del result
    gc.collect()

    return {
        "match": matched,
        "distance": round(distance, 6),
        "threshold": round(threshold, 6),
        "similarity_confidence": round(similarity, 4),
        "model_used": model_name,
        "detector_used": detector_backend,
        "distance_metric": distance_metric,
        "is_real": is_real,
        "antispoof_score": round(antispoof_score, 4) if antispoof_score is not None else None,
    }


def analyze_face(
    img: np.ndarray,
    actions: list[str] | None = None,
    detector_backend: str = "retinaface",
    anti_spoofing: bool = False,
) -> list[dict]:
    """
    Analyse facial attributes for all faces detected in the image.

    Parameters
    ----------
    img : np.ndarray
        BGR image array.
    actions : list[str]
        Subset of ['age', 'gender', 'race', 'emotion'].
    detector_backend : str
        Detection backend.

    Returns
    -------
    list[dict]
        One dict per detected face with keys for each requested action.
    """
    import deepface.DeepFace as df  # noqa: PLC0415

    if actions is None:
        actions = ["age", "gender", "race", "emotion"]

    rgb = _bgr_to_rgb(img)

    try:
        raw_results = df.analyze(
            img_path=rgb,
            actions=actions,
            detector_backend=detector_backend,
            enforce_detection=settings.enforce_face_detection,
            anti_spoofing=anti_spoofing,
            align=True,
            silent=True,
        )
    except ValueError as exc:
        if "Spoof detected" in str(exc):
            return [{
                "face_index": 0,
                "face_region": {"x": 0, "y": 0, "w": 0, "h": 0},
                "is_real": False,
                "antispoof_score": 0.0,
            }]
        raise FaceNotDetectedError(f"Face not detected: {exc}") from exc
    except Exception as exc:
        raise FaceServiceError(f"DeepFace analyze failed: {exc}") from exc
    finally:
        del rgb, img
        gc.collect()

    # DeepFace returns a list of dicts (one per face)
    if isinstance(raw_results, dict):
        raw_results = [raw_results]

    output: list[dict] = []
    for idx, face_data in enumerate(raw_results):
        entry: dict[str, Any] = {"face_index": idx}

        entry["face_region"] = _extract_face_region(face_data.get("region", {}))

        if "age" in actions:
            entry["age"] = float(face_data.get("age", 0))

        if "gender" in actions:
            gender_raw = face_data.get("gender", {})
            dominant_gender = face_data.get("dominant_gender", "")
            entry["gender"] = {
                "dominant_gender": str(dominant_gender),
                "scores": {k: round(float(v) / 100.0, 4) for k, v in gender_raw.items()}
                if isinstance(gender_raw, dict)
                else {},
            }

        if "race" in actions:
            race_raw = face_data.get("race", {})
            dominant_race = face_data.get("dominant_race", "")
            entry["race"] = {
                "dominant_race": str(dominant_race),
                "scores": {k: round(float(v) / 100.0, 4) for k, v in race_raw.items()}
                if isinstance(race_raw, dict)
                else {},
            }

        if "emotion" in actions:
            emotion_raw = face_data.get("emotion", {})
            dominant_emotion = face_data.get("dominant_emotion", "")
            entry["emotion"] = {
                "dominant_emotion": str(dominant_emotion),
                "scores": {k: round(float(v) / 100.0, 4) for k, v in emotion_raw.items()}
                if isinstance(emotion_raw, dict)
                else {},
            }
            
        if anti_spoofing:
            entry["is_real"] = face_data.get("is_real", True)
            entry["antispoof_score"] = round(float(face_data.get("antispoof_score", 0.0)), 4)

        output.append(entry)

    del raw_results
    gc.collect()

    return output


def get_face_embedding(
    img: np.ndarray,
    model_name: str = "ArcFace",
    detector_backend: str = "retinaface",
) -> list[list[float]]:
    """
    Extract face embedding vector(s) from an image.

    Returns a list of embedding vectors (one per detected face).
    """
    import deepface.DeepFace as df  # noqa: PLC0415

    rgb = _bgr_to_rgb(img)

    try:
        raw = df.represent(
            img_path=rgb,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=settings.enforce_face_detection,
            align=True,
        )
    except ValueError as exc:
        raise FaceNotDetectedError(f"Face not detected: {exc}") from exc
    except Exception as exc:
        raise FaceServiceError(f"DeepFace represent failed: {exc}") from exc
    finally:
        del rgb, img
        gc.collect()

    embeddings = [entry["embedding"] for entry in raw]

    del raw
    gc.collect()

    return embeddings
