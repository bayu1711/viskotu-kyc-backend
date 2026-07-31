"""
schemas.py
----------
Pydantic V2 request & response models for all API tasks.
All models are strict where it matters and use Field aliases for clean JSON.
"""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, HttpUrl, model_validator


# =========================================================================== #
#  Shared / Common
# =========================================================================== #

class HealthResponse(BaseModel):
    """Response for GET /health."""
    status: str = Field(..., examples=["ok"])
    version: str
    memory_rss_mb: float = Field(..., description="Resident set size of the process in MB")
    memory_vms_mb: float = Field(..., description="Virtual memory size of the process in MB")
    models_loaded: dict[str, bool] = Field(..., description="Map of model name → load status")


# =========================================================================== #
#  Face Verification  –  POST /api/v1/face/verify
# =========================================================================== #

SUPPORTED_FACE_MODELS = {"ArcFace", "FaceNet", "VGG-Face", "Facenet512", "DeepFace", "OpenFace", "DeepID", "Dlib"}
SUPPORTED_DETECTORS = {"opencv", "ssd", "dlib", "mtcnn", "retinaface", "mediapipe", "yolov8", "yunet", "fastmtcnn"}
SUPPORTED_METRICS = {"cosine", "euclidean", "euclidean_l2"}


class FaceVerifyRequest(BaseModel):
    """
    Compare two face images and determine whether they belong to the same person.
    Supply images either as Base64-encoded strings *or* HTTPS URLs — not both.
    """
    # Image 1
    img1_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded image of face #1 (JPEG/PNG). Mutually exclusive with img1_url.",
    )
    img1_url: Optional[str] = Field(
        default=None,
        description="Public HTTPS URL of face image #1. Mutually exclusive with img1_base64.",
    )

    # Image 2
    img2_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded image of face #2 (JPEG/PNG). Mutually exclusive with img2_url.",
    )
    img2_url: Optional[str] = Field(
        default=None,
        description="Public HTTPS URL of face image #2. Mutually exclusive with img2_base64.",
    )

    model_name: str = Field(
        default="ArcFace",
        description=f"Face recognition model. One of: {sorted(SUPPORTED_FACE_MODELS)}",
    )
    detector_backend: str = Field(
        default="retinaface",
        description=f"Face detection backend. One of: {sorted(SUPPORTED_DETECTORS)}",
    )
    distance_metric: str = Field(
        default="cosine",
        description=f"Distance metric. One of: {sorted(SUPPORTED_METRICS)}",
    )
    anti_spoofing: bool = Field(
        default=False,
        description="If True, performs liveness detection to ensure the image is a real person and not a photo/screen.",
    )

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, v: str) -> str:
        if v not in SUPPORTED_FACE_MODELS:
            raise ValueError(f"model_name must be one of {sorted(SUPPORTED_FACE_MODELS)}, got '{v}'")
        return v

    @field_validator("detector_backend")
    @classmethod
    def validate_detector(cls, v: str) -> str:
        if v not in SUPPORTED_DETECTORS:
            raise ValueError(f"detector_backend must be one of {sorted(SUPPORTED_DETECTORS)}, got '{v}'")
        return v

    @field_validator("distance_metric")
    @classmethod
    def validate_metric(cls, v: str) -> str:
        if v not in SUPPORTED_METRICS:
            raise ValueError(f"distance_metric must be one of {sorted(SUPPORTED_METRICS)}, got '{v}'")
        return v

    @model_validator(mode="after")
    def check_images_provided(self) -> "FaceVerifyRequest":
        has_img1 = bool(self.img1_base64) or bool(self.img1_url)
        has_img2 = bool(self.img2_base64) or bool(self.img2_url)
        if not has_img1:
            raise ValueError("Provide either 'img1_base64' or 'img1_url' for image 1.")
        if not has_img2:
            raise ValueError("Provide either 'img2_base64' or 'img2_url' for image 2.")
        if self.img1_base64 and self.img1_url:
            raise ValueError("Provide only one of 'img1_base64' or 'img1_url', not both.")
        if self.img2_base64 and self.img2_url:
            raise ValueError("Provide only one of 'img2_base64' or 'img2_url', not both.")
        return self


class FaceVerifyResponse(BaseModel):
    """Structured result of a face verification comparison."""
    match: bool = Field(..., description="True if both faces belong to the same person")
    distance: float = Field(..., description="Raw distance value between face embeddings")
    threshold: float = Field(..., description="Model-specific threshold used for the decision")
    similarity_confidence: float = Field(
        ...,
        description="Normalised similarity score in [0, 1]; higher = more similar",
        ge=0.0,
        le=1.0,
    )
    model_used: str
    detector_used: str
    distance_metric: str
    is_real: Optional[bool] = Field(default=None, description="True if the face passed liveness detection (only if anti_spoofing=True)")
    antispoof_score: Optional[float] = Field(default=None, description="Confidence score of the liveness detection")


class FaceVerifyEnsembleRequest(BaseModel):
    """
    Compare two face images against multiple models concurrently and aggregate results.
    """
    img1_base64: Optional[str] = Field(default=None, description="Base64-encoded image of face #1.")
    img1_url: Optional[str] = Field(default=None, description="Public HTTPS URL of face image #1.")
    img2_base64: Optional[str] = Field(default=None, description="Base64-encoded image of face #2.")
    img2_url: Optional[str] = Field(default=None, description="Public HTTPS URL of face image #2.")
    
    models: list[str] = Field(
        default=["ArcFace", "Facenet512", "VGG-Face"],
        description=f"List of recognition models. Subset of: {sorted(SUPPORTED_FACE_MODELS)}"
    )
    detector_backend: str = Field(
        default="retinaface",
        description=f"Face detection backend. One of: {sorted(SUPPORTED_DETECTORS)}"
    )
    distance_metric: str = Field(
        default="cosine",
        description=f"Distance metric. One of: {sorted(SUPPORTED_METRICS)}"
    )
    anti_spoofing: bool = Field(
        default=False,
        description="If True, performs liveness detection to ensure the image is a real person and not a photo/screen.",
    )

    @field_validator("models")
    @classmethod
    def validate_models(cls, v: list[str]) -> list[str]:
        invalid = set(v) - SUPPORTED_FACE_MODELS
        if invalid:
            raise ValueError(f"Invalid models: {invalid}. Allowed: {sorted(SUPPORTED_FACE_MODELS)}")
        if not v:
            raise ValueError("At least one model must be specified.")
        return v

    @field_validator("detector_backend")
    @classmethod
    def validate_detector(cls, v: str) -> str:
        if v not in SUPPORTED_DETECTORS:
            raise ValueError(f"detector_backend must be one of {sorted(SUPPORTED_DETECTORS)}, got '{v}'")
        return v

    @field_validator("distance_metric")
    @classmethod
    def validate_metric(cls, v: str) -> str:
        if v not in SUPPORTED_METRICS:
            raise ValueError(f"distance_metric must be one of {sorted(SUPPORTED_METRICS)}, got '{v}'")
        return v

    @model_validator(mode="after")
    def check_images_provided(self) -> "FaceVerifyEnsembleRequest":
        has_img1 = bool(self.img1_base64) or bool(self.img1_url)
        has_img2 = bool(self.img2_base64) or bool(self.img2_url)
        if not has_img1:
            raise ValueError("Provide either 'img1_base64' or 'img1_url' for image 1.")
        if not has_img2:
            raise ValueError("Provide either 'img2_base64' or 'img2_url' for image 2.")
        if self.img1_base64 and self.img1_url:
            raise ValueError("Provide only one of 'img1_base64' or 'img1_url', not both.")
        if self.img2_base64 and self.img2_url:
            raise ValueError("Provide only one of 'img2_base64' or 'img2_url', not both.")
        return self


class FaceVerifyEnsembleResponse(BaseModel):
    """Structured result of a multi-model ensemble face verification."""
    final_match: bool = Field(..., description="True if the majority of models matched")
    average_confidence: float = Field(..., description="Mean similarity confidence across all models")
    total_models_run: int = Field(..., description="Number of models executed")
    positive_matches: int = Field(..., description="Number of models that voted for a match")
    results: list[FaceVerifyResponse] = Field(..., description="Detailed breakdown of each model's result")


# =========================================================================== #
#  Document OCR  –  POST /api/v1/document/ocr
# =========================================================================== #

class OcrRequest(BaseModel):
    """Extract printed or handwritten text from a document image."""
    image_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded image (JPEG/PNG). Mutually exclusive with image_url.",
    )
    image_url: Optional[str] = Field(
        default=None,
        description="Public HTTPS URL of the document image. Mutually exclusive with image_base64.",
    )
    language: str = Field(
        default="en",
        description="PaddleOCR language code, e.g. 'en', 'ch', 'fr', 'arabic'.",
    )

    @model_validator(mode="after")
    def check_image_provided(self) -> "OcrRequest":
        if not self.image_base64 and not self.image_url:
            raise ValueError("Provide either 'image_base64' or 'image_url'.")
        if self.image_base64 and self.image_url:
            raise ValueError("Provide only one of 'image_base64' or 'image_url', not both.")
        return self


class OcrTextBlock(BaseModel):
    """A single detected text region."""
    text: str = Field(..., description="Recognised text string")
    confidence: float = Field(..., description="Model confidence score in [0, 1]", ge=0.0, le=1.0)
    bounding_box: list[list[float]] = Field(
        ...,
        description="Four corner points [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] of the text region",
    )


class OcrStructuredData(BaseModel):
    """Best-effort regex extraction of common KYC fields."""
    name: Optional[str] = Field(default=None, description="Extracted full name")
    dob: Optional[str] = Field(default=None, description="Extracted date of birth (DD/MM/YYYY or YYYY-MM-DD)")
    document_number: Optional[str] = Field(default=None, description="Extracted document or passport number")
    gender: Optional[str] = Field(default=None, description="Extracted gender (M/F)")


class OcrMrzData(BaseModel):
    """Parsed data from Machine Readable Zone (MRZ) if present."""
    mrz_type: str = Field(..., description="MRZ Type (TD1, TD2, TD3, MRVA, MRVB)")
    document_type: str = Field(..., description="Document type code (e.g. 'P' for passport, 'I' for ID)")
    country: str = Field(..., description="Issuing country code (3 letters)")
    document_number: str
    surname: str
    given_names: str
    nationality: str
    date_of_birth: str = Field(..., description="Format: YYMMDD")
    sex: str = Field(..., description="M, F, or unspecified")
    expiration_date: str = Field(..., description="Format: YYMMDD")
    personal_number: Optional[str] = None


class OcrResponse(BaseModel):
    """Structured OCR result."""
    text_blocks: list[OcrTextBlock] = Field(..., description="All detected text blocks")
    full_text: str = Field(..., description="All recognised text concatenated with newlines")
    average_confidence: float = Field(
        ..., description="Mean confidence across all blocks", ge=0.0, le=1.0
    )
    total_blocks: int = Field(..., description="Number of text blocks detected")
    structured_data: OcrStructuredData = Field(..., description="Best-effort regex extraction of KYC fields")
    mrz_data: Optional[OcrMrzData] = Field(default=None, description="Structured data parsed from the MRZ lines, if detected.")


# =========================================================================== #
#  Face Analysis  –  POST /api/v1/face/analyze
# =========================================================================== #

class FaceAnalyzeRequest(BaseModel):
    """Perform multi-attribute facial analysis (age, gender, race, emotion)."""
    image_base64: Optional[str] = Field(
        default=None,
        description="Base64-encoded image. Mutually exclusive with image_url.",
    )
    image_url: Optional[str] = Field(
        default=None,
        description="Public HTTPS URL of the image. Mutually exclusive with image_base64.",
    )
    detector_backend: str = Field(
        default="retinaface",
        description=f"Face detection backend. One of: {sorted(SUPPORTED_DETECTORS)}",
    )
    actions: list[str] = Field(
        default=["age", "gender", "race", "emotion"],
        description="Attributes to analyse. Subset of: ['age', 'gender', 'race', 'emotion']",
    )
    anti_spoofing: bool = Field(
        default=False,
        description="If True, performs liveness detection to ensure the image is a real person and not a photo/screen.",
    )

    @field_validator("detector_backend")
    @classmethod
    def validate_detector(cls, v: str) -> str:
        if v not in SUPPORTED_DETECTORS:
            raise ValueError(f"detector_backend must be one of {sorted(SUPPORTED_DETECTORS)}, got '{v}'")
        return v

    @field_validator("actions")
    @classmethod
    def validate_actions(cls, v: list[str]) -> list[str]:
        allowed = {"age", "gender", "race", "emotion"}
        invalid = set(v) - allowed
        if invalid:
            raise ValueError(f"Invalid actions: {invalid}. Allowed: {allowed}")
        if not v:
            raise ValueError("At least one action must be specified.")
        return v

    @model_validator(mode="after")
    def check_image_provided(self) -> "FaceAnalyzeRequest":
        if not self.image_base64 and not self.image_url:
            raise ValueError("Provide either 'image_base64' or 'image_url'.")
        if self.image_base64 and self.image_url:
            raise ValueError("Provide only one of 'image_base64' or 'image_url', not both.")
        return self


class EmotionResult(BaseModel):
    dominant_emotion: str
    scores: dict[str, float] = Field(..., description="Probability distribution over all emotions")


class GenderResult(BaseModel):
    dominant_gender: str
    scores: dict[str, float] = Field(..., description="Probability distribution over gender classes")


class RaceResult(BaseModel):
    dominant_race: str
    scores: dict[str, float] = Field(..., description="Probability distribution over ethnicity classes")


class FaceRegion(BaseModel):
    x: int
    y: int
    w: int
    h: int


class FaceAnalysisResult(BaseModel):
    """Attributes detected for a single face."""
    face_index: int = Field(..., description="Zero-based face index when multiple faces are present")
    face_region: FaceRegion
    age: Optional[float] = Field(default=None, description="Estimated age in years")
    gender: Optional[GenderResult] = None
    race: Optional[RaceResult] = None
    emotion: Optional[EmotionResult] = None
    is_real: Optional[bool] = Field(default=None, description="True if the face passed liveness detection (only if anti_spoofing=True)")
    antispoof_score: Optional[float] = Field(default=None, description="Confidence score of the liveness detection")


class FaceAnalyzeResponse(BaseModel):
    """Structured facial analysis result."""
    faces_detected: int
    results: list[FaceAnalysisResult]
    actions_performed: list[str]


# =========================================================================== #
#  Generic Error Response
# =========================================================================== #

class ErrorDetail(BaseModel):
    code: str = Field(..., description="Machine-readable error code")
    message: str = Field(..., description="Human-readable error description")
    detail: Optional[Any] = Field(default=None, description="Additional diagnostic context")
