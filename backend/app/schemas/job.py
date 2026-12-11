"""Schemas for render settings, batch jobs, and per-item results."""

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.campaign import CampaignConfig
from app.schemas.palette import BackgroundConfig, PaletteSuggestion
from app.schemas.rotate import RotateConfig
from app.templates.generator import normalize_frame_color

HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


VideoQualityPreset = Literal["preview", "standard", "high"]


class RenderSettings(BaseModel):
    """Consistent rendering configuration applied to every item in a batch."""

    mode: Literal["hybrid", "ai_premium", "campaign", "rotate360"] = "hybrid"
    ai_provider: Literal["openai", "gemini"] = "openai"
    frame_color: Literal["gold", "black", "silver", "wood", "natural_wood", "black_walnut"] = "gold"
    niche_wall_color: str = Field(default="#F4F5F7", description="Hex color for inner niche walls.")
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] = "9:16"
    output_size: Literal["1080p", "4K"] = "1080p"
    shadow_strength: float = Field(default=0.70, ge=0.0, le=1.0)
    product_scale: float = Field(default=0.62, ge=0.35, le=1.00)
    color_grade_strength: float = Field(
        default=0.0,
        ge=0.0,
        le=0.5,
        description="Optional subtle ambient color grading. Default 0.0 keeps product pixels 100% identical.",
    )
    caption: str | None = Field(default=None, max_length=80)
    export_mp4: bool = False
    video_quality: VideoQualityPreset = "standard"
    video_compatibility_mode: bool = False
    auto_rotate_360: bool = False
    preset_id: str | None = None
    background_config: BackgroundConfig = Field(default_factory=BackgroundConfig)
    campaign_config: CampaignConfig | None = None
    rotate_config: RotateConfig | None = None

    @field_validator("frame_color", mode="before")
    @classmethod
    def coerce_frame_color(cls, value: str) -> str:
        if not isinstance(value, str):
            raise ValueError("frame_color must be a string")
        return normalize_frame_color(value)

    @field_validator("niche_wall_color")
    @classmethod
    def validate_hex_color(cls, value: str) -> str:
        if not HEX_COLOR_RE.match(value):
            raise ValueError("niche_wall_color must be a 6-digit hex color like #F4F5F7")
        return value.upper()

    @field_validator("caption")
    @classmethod
    def normalize_caption(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped if stripped else None


class VideoItemOptions(BaseModel):
    source_type: Literal["auto", "normal", "black_background"]
    background_color: str | None = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")

    @model_validator(mode="after")
    def validate_background_color(self):
        if self.source_type == "black_background" and not self.background_color:
            raise ValueError("Choose a background color for the black-background video.")
        return self


class TileOutputInfo(BaseModel):
    """Download links for a single video-wall screen tile."""

    label: str
    row: int
    col: int
    png_url: str | None = None
    mp4_url: str | None = None


class JobItemResponse(BaseModel):
    """Per-image status and download references."""

    id: str
    position: int
    original_filename: str
    sanitized_filename: str
    caption: str | None = None
    status: Literal["pending", "processing", "completed", "failed"]
    progress: int
    attempts: int
    error_message: str | None = None
    input_url: str
    video_options: VideoItemOptions | None = None
    resolved_video_options: VideoItemOptions | None = None
    cutout_url: str | None = None
    output_png_url: str | None = None
    output_jpg_url: str | None = None
    output_mp4_url: str | None = None
    ssim_score: float | None = None
    logo_integrity_warning: bool = False
    processing_ms: int | None = None

    # Campaign Creative & Video Wall outputs
    headline: str | None = None
    subtext: str | None = None
    cta_tag: str | None = None
    seam_warnings: list[str] = Field(default_factory=list)
    bezel_preview_url: str | None = None
    mockup_url: str | None = None
    tiles: list[TileOutputInfo] = Field(default_factory=list)

    # Product-Aware Palette & 360 Rotate outputs
    resolved_palette: PaletteSuggestion | None = None
    webm_url: str | None = None
    alpha_mov_url: str | None = None
    spritesheet_url: str | None = None
    viewer_url: str | None = None
    glb_url: str | None = None
    rotate_warning: str | None = None
    loop_closed_at: int | None = None
    video_quality_meta: dict | None = None
    enclosure_url: str | None = None
    video_placement: dict | None = None


class JobResponse(BaseModel):
    """Batch rendering job status and item list."""

    id: str
    status: Literal["queued", "processing", "completed", "partial_failed", "failed"]
    settings: RenderSettings
    preset_id: str | None = None
    total_items: int
    completed_items: int
    failed_items: int
    progress_percent: int
    created_at: datetime
    updated_at: datetime
    download_zip_url: str | None = None
    items: list[JobItemResponse]
