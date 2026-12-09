"""Schemas for Campaign Creative rendering, video wall splitting, copywriting, and mockups."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.theme import CampaignLayout, ThemeDefinition

MockupScene = Literal[
    "luxury_mall_atrium",
    "modern_corporate_lobby",
    "flagship_retail_store",
]


class VideoWallConfig(BaseModel):
    """Multi-screen video wall geometry and bezel gap compensation."""

    rows: int = Field(default=1, ge=1, le=3)
    cols: int = Field(default=1, ge=1, le=3)
    screen_width: int = Field(default=1920, ge=320, le=3840)
    screen_height: int = Field(default=1080, ge=320, le=3840)
    bezel_gap_px: int = Field(default=0, ge=0, le=120)
    bezel_gap_mm: float | None = Field(default=None, ge=0.0, le=50.0)
    include_bezel_preview: bool = True

    @model_validator(mode="after")
    def resolve_bezel_gap_px(self) -> "VideoWallConfig":
        # Convert physical bezel mm into pixels (~3 px/mm for commercial 1080p signage panels)
        if self.bezel_gap_mm is not None and self.bezel_gap_px == 0 and self.bezel_gap_mm > 0:
            self.bezel_gap_px = min(120, max(0, int(round(self.bezel_gap_mm * 3.0))))
        return self

    @property
    def total_tiles(self) -> int:
        return self.rows * self.cols


class CampaignConfig(BaseModel):
    """Configuration for Campaign Creative rendering mode."""

    theme_id: str = "red-perfume"
    theme_override: ThemeDefinition | None = None
    layout: CampaignLayout | None = None
    headline: str | None = Field(default=None, max_length=60)
    subtext: str | None = Field(default=None, max_length=120)
    cta_tag: str | None = Field(default=None, max_length=32)
    uppercase_headline: bool = True
    use_ai_plate: bool = False
    ai_plate_provider: Literal["openai", "gemini"] = "openai"
    plate_seed: int = Field(default=42, ge=0, le=999999)
    video_wall: VideoWallConfig = Field(default_factory=VideoWallConfig)
    export_mockup: bool = False
    mockup_scene: MockupScene = "luxury_mall_atrium"


class CampaignItemTextOverride(BaseModel):
    """Optional per-image copy override for Campaign Creative batches."""

    headline: str | None = Field(default=None, max_length=60)
    subtext: str | None = Field(default=None, max_length=120)
    cta_tag: str | None = Field(default=None, max_length=32)


class CopySuggestRequest(BaseModel):
    """Request for marketing copy options."""

    product_name: str = Field(min_length=1, max_length=80)
    category: str = Field(default="Retail Product", max_length=60)
    tone: str = Field(default="luxury", max_length=40)
    language: str = Field(default="English", max_length=40)


class CopyOption(BaseModel):
    """Single generated or template-backed copy set with strict character limits."""

    headline: str = Field(max_length=45)
    subtext: str = Field(max_length=95)
    cta_tag: str = Field(max_length=26)


class CopySuggestResponse(BaseModel):
    """Three copywriting options for Campaign Creative."""

    source: Literal["anthropic", "fallback"]
    notice: str | None = None
    options: list[CopyOption]

