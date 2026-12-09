"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized settings for SpaceFrame Studio."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "SpaceFrame Studio"
    app_env: str = "development"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # Database
    database_url: str = "sqlite:///./data/spaceframe.db"

    # Queue / Celery
    celery_enabled: bool = False
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/0"

    # Storage
    storage_backend: Literal["local", "s3"] = "local"
    local_storage_path: Path = Path("./data/storage")
    s3_bucket: str = "spaceframe-assets"
    s3_region: str = "us-east-1"
    s3_endpoint_url: str | None = None
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None

    # Upload & rate limits
    max_files_per_batch: int = Field(default=50, ge=1, le=200)
    max_file_size_mb: int = Field(default=15, ge=1, le=100)
    rate_limit_requests: int = Field(default=30, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)

    # Background removal
    rembg_model: str = "isnet-general-use"

    # Themes directory (resolved relative to repo/app root if not explicitly overridden)
    themes_dir: Path | None = None

    # AI Premium & Copywriting Providers (never hardcoded; env vars only)
    openai_api_key: str | None = None
    openai_image_model: str = "gpt-image-1"
    gemini_api_key: str | None = None
    gemini_image_model: str = "gemini-2.5-flash-image"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-sonnet-4-20250514"

    # 360 Image-to-3D (Quick 3D Beta) & Blender Headless
    image_to_3d_provider: str = "local_revolve"
    meshy_api_key: str | None = None
    triposr_endpoint: str | None = None
    sf3d_endpoint: str | None = None
    hunyuan3d_endpoint: str | None = None
    # Video Encoding, Quality Gates & Reliability
    video_default_quality: Literal["preview", "standard", "high"] = "standard"
    ffmpeg_timeout_seconds: int = Field(default=300, ge=30, le=3600)
    ffmpeg_max_retries: int = Field(default=1, ge=0, le=3)
    ffmpeg_threads: int = Field(default=0, ge=0, le=64)
    video_ssim_threshold_1080p: float = Field(default=0.97, ge=0.80, le=1.0)
    video_max_duration_drift_s: float = Field(default=0.1, ge=0.02, le=1.0)
    video_compatibility_fallback: bool = True
    blender_bin: str | None = None
    max_video_size_mb: int = Field(default=150, ge=5, le=500)

    @property
    def resolved_themes_dir(self) -> Path:
        if self.themes_dir is not None:
            return self.themes_dir
        # Support running from repo root (/themes) or backend/ (../themes)
        candidates = [
            Path(__file__).resolve().parents[3] / "themes",
            Path(__file__).resolve().parents[2] / "themes",
            Path.cwd() / "themes",
            Path.cwd().parent / "themes",
        ]
        for candidate in candidates:
            if candidate.is_dir():
                return candidate
        return candidates[0]

    @property
    def max_file_size_bytes(self) -> int:
        return self.max_file_size_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()

