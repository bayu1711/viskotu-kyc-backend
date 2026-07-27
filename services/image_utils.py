"""
services/image_utils.py
-----------------------
Stateless, in-memory image loading utilities.

No image data is ever written to the local filesystem.
All decoding/resizing happens inside RAM buffers (io.BytesIO → numpy arrays).
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Optional

import cv2
import httpx
import numpy as np

from config import settings

logger = logging.getLogger(__name__)


class ImageLoadError(Exception):
    """Raised when an image cannot be decoded or fetched."""


def _decode_bytes_to_bgr(raw_bytes: bytes) -> np.ndarray:
    """
    Decode a raw byte string into an OpenCV BGR numpy array (uint8).

    Parameters
    ----------
    raw_bytes : bytes
        Raw image bytes (JPEG, PNG, WEBP, BMP …)

    Returns
    -------
    np.ndarray
        BGR image array of shape (H, W, 3).

    Raises
    ------
    ImageLoadError
        If the byte buffer cannot be decoded as a valid image.
    """
    if len(raw_bytes) > settings.max_image_bytes:
        raise ImageLoadError(
            f"Image size {len(raw_bytes):,} bytes exceeds the "
            f"{settings.max_image_bytes:,}-byte limit."
        )

    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    if img is None:
        raise ImageLoadError("cv2.imdecode returned None — the bytes do not represent a valid image.")

    # Max resolution check (16 Megapixels) to prevent OOM attacks
    if img.shape[0] * img.shape[1] > 16_000_000:
        raise ImageLoadError(f"Image resolution {img.shape[1]}x{img.shape[0]} exceeds the 16MP limit.")

    # Downsample large images for performance (Max 1920 on longest edge)
    max_dim = 1920
    h, w = img.shape[:2]
    if h > max_dim or w > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        logger.debug("Resized image from %dx%d to %dx%d", w, h, new_w, new_h)

    return img


def base64_to_bgr(b64_string: str) -> np.ndarray:
    """
    Decode a Base64-encoded image string into an OpenCV BGR array.

    The function gracefully strips the ``data:image/...;base64,`` prefix
    that browsers often prepend when sending images via forms/JS.

    Parameters
    ----------
    b64_string : str
        Base64 string (with or without data-URI prefix).

    Returns
    -------
    np.ndarray
        BGR image array.
    """
    # Strip optional data-URI prefix  e.g. "data:image/jpeg;base64,"
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]

    b64_string = b64_string.strip()

    try:
        raw_bytes = base64.b64decode(b64_string, validate=True)
    except Exception as exc:
        raise ImageLoadError(f"Base64 decoding failed: {exc}") from exc

    return _decode_bytes_to_bgr(raw_bytes)


async def url_to_bgr(url: str) -> np.ndarray:
    """
    Asynchronously fetch an image from a URL and decode it into a BGR array.

    Parameters
    ----------
    url : str
        Public HTTP/HTTPS URL pointing to an image resource.

    Returns
    -------
    np.ndarray
        BGR image array.

    Raises
    ------
    ImageLoadError
        If the HTTP request fails or the response body is not a valid image.
    """
    try:
        async with httpx.AsyncClient(timeout=settings.url_fetch_timeout_seconds) as client:
            response = await client.get(url, follow_redirects=True)
            response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise ImageLoadError(
            f"HTTP {exc.response.status_code} while fetching image from URL: {url}"
        ) from exc
    except httpx.RequestError as exc:
        raise ImageLoadError(f"Network error fetching image from URL '{url}': {exc}") from exc

    return _decode_bytes_to_bgr(response.content)


async def load_image(
    base64_str: Optional[str] = None,
    url: Optional[str] = None,
) -> np.ndarray:
    """
    Unified image loader — accepts either a Base64 string or a URL.

    Exactly one of the two parameters must be supplied.

    Parameters
    ----------
    base64_str : str, optional
        Base64-encoded image data.
    url : str, optional
        Public URL to fetch the image from.

    Returns
    -------
    np.ndarray
        BGR image array ready for OpenCV / DeepFace / PaddleOCR consumption.
    """
    if base64_str:
        return base64_to_bgr(base64_str)
    if url:
        return await url_to_bgr(url)
    raise ImageLoadError("Neither 'base64_str' nor 'url' was provided to load_image().")


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR array to RGB (for DeepFace which expects RGB)."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def encode_bgr_to_bytes(img: np.ndarray, ext: str = ".jpg") -> bytes:
    """
    Encode a BGR numpy array back to JPEG/PNG bytes (in-memory).
    Useful for passing images to libraries that only accept file-like objects.
    """
    success, buf = cv2.imencode(ext, img)
    if not success:
        raise ImageLoadError(f"cv2.imencode failed for extension '{ext}'.")
    return buf.tobytes()
