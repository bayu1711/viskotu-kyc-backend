"""
services/ocr_service.py
-----------------------
PaddleOCR wrapper — stateless, in-memory text extraction.

The OCR engine is initialised once on application startup and reused across
requests.  Image buffers are passed directly as numpy arrays so no temp files
are created.
"""

from __future__ import annotations

import gc
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Global engine instance (populated during app startup)
_ocr_engine: Optional[object] = None
_ocr_engine_loaded: bool = False


def get_ocr_engine():
    """Return the module-level PaddleOCR engine (must be initialised first)."""
    return _ocr_engine


def is_engine_loaded() -> bool:
    return _ocr_engine_loaded


def init_ocr_engine(lang: str = "en", use_angle_cls: bool = True, use_gpu: bool = False) -> None:
    """
    Initialise the PaddleOCR engine and cache it globally.

    This should be called **once** during application startup so that subsequent
    requests do not pay the model-loading cost.

    Parameters
    ----------
    lang : str
        Language code supported by PaddleOCR (e.g. 'en', 'ch', 'fr').
    use_angle_cls : bool
        Whether to enable text-angle classification (recommended for rotated docs).
    use_gpu : bool
        Whether to run on GPU (requires paddle built with CUDA support).
    """
    global _ocr_engine, _ocr_engine_loaded  # noqa: PLW0603

    try:
        from paddleocr import PaddleOCR  # local import keeps startup optional

        logger.info("Initialising PaddleOCR (lang=%s, use_angle_cls=%s, use_gpu=%s) …", lang, use_angle_cls, use_gpu)
        _ocr_engine = PaddleOCR(
            use_angle_cls=use_angle_cls,
            lang=lang,
            use_gpu=use_gpu,
            show_log=False,
        )
        _ocr_engine_loaded = True
        logger.info("PaddleOCR initialised successfully.")
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to initialise PaddleOCR: %s", exc, exc_info=True)
        _ocr_engine_loaded = False
        raise


class OcrServiceError(Exception):
    """Raised when the OCR engine encounters an unrecoverable error."""


def run_ocr(img_array: np.ndarray) -> dict:
    """
    Run PaddleOCR on a BGR numpy array and return a structured result dict.

    The image is processed entirely in-memory:
    ``img_array`` (BGR uint8) is passed directly to PaddleOCR which accepts
    numpy arrays natively.

    Parameters
    ----------
    img_array : np.ndarray
        BGR image array (H, W, 3).

    Returns
    -------
    dict with keys:
        - ``text_blocks``   : list of dicts {text, confidence, bounding_box}
        - ``full_text``     : concatenated text string
        - ``average_confidence`` : mean confidence across detected blocks
        - ``total_blocks``  : count of detected text blocks
    """
    if not _ocr_engine_loaded or _ocr_engine is None:
        raise OcrServiceError("PaddleOCR engine is not initialised.")

    try:
        # PaddleOCR accepts BGR numpy arrays directly — no file I/O needed.
        raw_results = _ocr_engine.ocr(img_array, cls=True)
    except Exception as exc:
        raise OcrServiceError(f"PaddleOCR inference failed: {exc}") from exc
    finally:
        # Explicit cleanup of the input array reference
        del img_array
        gc.collect()

    # PaddleOCR returns: [ [ [[box], (text, conf)], ... ] ]
    text_blocks: list[dict] = []
    confidences: list[float] = []

    if raw_results and raw_results[0]:
        for line in raw_results[0]:
            if line is None:
                continue
            bounding_box, (text, conf) = line
            # Ensure confidence is in [0, 1]
            conf_clipped = float(np.clip(conf, 0.0, 1.0))
            text_blocks.append(
                {
                    "text": str(text),
                    "confidence": conf_clipped,
                    "bounding_box": [[float(p[0]), float(p[1])] for p in bounding_box],
                }
            )
            confidences.append(conf_clipped)

    full_text = "\n".join(b["text"] for b in text_blocks)
    avg_conf = float(np.mean(confidences)) if confidences else 0.0

    # Free PaddleOCR result buffers
    del raw_results, confidences
    gc.collect()

    return {
        "text_blocks": text_blocks,
        "full_text": full_text,
        "average_confidence": avg_conf,
        "total_blocks": len(text_blocks),
    }
