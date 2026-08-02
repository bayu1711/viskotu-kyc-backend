"""
config.py
---------
Centralised environment-variable configuration via Pydantic V2 BaseSettings.
All settings can be overridden through a .env file or real environment variables.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application-wide configuration loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # Server
    # ------------------------------------------------------------------ #
    app_name: str = Field(default="Viskotu KYC Micro-API", description="Human-readable service name")
    app_version: str = Field(default="1.0.0")
    debug: bool = Field(default=False, description="Enable FastAPI debug mode")
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)

    # ------------------------------------------------------------------ #
    # Security / API Key Gate
    # ------------------------------------------------------------------ #
    api_key_header: str = Field(default="X-API-Key", description="Header name for the API key")
    # Comma-separated list of valid API keys.
    # In production use a secrets manager (AWS SSM, Vault, etc.)
    valid_api_keys: str = Field(
        default="dev-key-change-me",
        description="Comma-separated list of valid API keys",
    )

    @property
    def api_key_set(self) -> set[str]:
        """Return the set of valid API keys for O(1) lookup."""
        return {k.strip() for k in self.valid_api_keys.split(",") if k.strip()}

    # ------------------------------------------------------------------ #
    # Database
    # ------------------------------------------------------------------ #
    database_url: str = Field(
        default="sqlite:///./viskotu.db",
        description="Database connection string",
    )
    admin_token: str = Field(
        default="super-secret-admin-token",
        description="Static token to access admin endpoints",
    )

    # ------------------------------------------------------------------ #
    # CORS
    # ------------------------------------------------------------------ #
    cors_origins: str = Field(
        default="*",
        description="Comma-separated allowed CORS origins",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    # ------------------------------------------------------------------ #
    # DeepFace Models
    # ------------------------------------------------------------------ #
    default_face_model: str = Field(
        default="ArcFace",
        description="Default face recognition model (ArcFace | FaceNet | VGG-Face | Facenet512)",
    )
    default_detector_backend: str = Field(
        default="retinaface",
        description="Face detector backend (retinaface | mtcnn | opencv | ssd)",
    )
    face_distance_metric: str = Field(
        default="cosine",
        description="Distance metric for face verification (cosine | euclidean | euclidean_l2)",
    )
    # When True, DeepFace won't raise if no face is detected
    enforce_face_detection: bool = Field(default=True)

    # ------------------------------------------------------------------ #
    # PaddleOCR
    # ------------------------------------------------------------------ #
    ocr_lang: str = Field(default="en", description="PaddleOCR language pack to load")
    ocr_use_angle_cls: bool = Field(default=False, description="Enable text-angle classification")
    ocr_use_gpu: bool = Field(default=False, description="Use GPU for PaddleOCR (requires CUDA paddle)")

    # ------------------------------------------------------------------ #
    # Image Fetching
    # ------------------------------------------------------------------ #
    max_image_bytes: int = Field(
        default=10 * 1024 * 1024,
        description="Maximum allowed image size in bytes (default: 10 MB)",
    )
    url_fetch_timeout_seconds: int = Field(default=10, description="HTTP timeout for URL image fetching")

    # ------------------------------------------------------------------ #
    # Paddle Billing
    # ------------------------------------------------------------------ #
    paddle_api_key: str = Field(default="mock_key", description="Paddle API Key (starts with pri_...)")
    paddle_env: str = Field(default="sandbox", description="sandbox or production")
    paddle_webhook_secret: str = Field(default="mock_secret", description="Paddle Webhook Secret Key")


# Module-level singleton — import this everywhere
settings = Settings()
