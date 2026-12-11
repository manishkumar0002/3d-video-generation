"""Pydantic schemas for Product-Aware Background color analysis and palette generation."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

PaletteStrategy = Literal[
    "auto",
    "monochrome_deep",
    "analogous",
    "complementary",
    "triadic_soft",
]

BackgroundMode = Literal["auto", "strategy", "manual"]
BatchPaletteMode = Literal["brand", "product"]
VideoDisplayMode = Literal["screen_playback", "replace_black", "auto_ad", "original_in_box", "key_black_bg", "transparent_effects", "ambient_cover"]
DisplayMount = Literal["recessed", "floating", "full_interior"]
VideoTreatment = Literal["original", "dark_display", "charcoal_env", "neutral_env", "solid_env"]


def _check_hex(val: str) -> str:
    if not HEX_COLOR_RE.match(val):
        raise ValueError(f"Expected 6-digit hex color like #102030, got '{val}'")
    return val.upper()


class ColorAnalysisResult(BaseModel):
    """LAB k-means (k=5) color profile extracted from a product cutout."""

    dominant_color: str
    secondary_color: str
    palette_colors: list[str]
    average_luminance: float = Field(ge=0.0, le=1.0)
    saturation: float = Field(ge=0.0, le=1.0)
    is_neutral: bool
    product_color_name: str


class PaletteSuggestion(BaseModel):
    """Single contrast-verified background palette produced by a strategy."""

    strategy: Literal["monochrome_deep", "analogous", "complementary", "triadic_soft"]
    label: str
    bg_color_1: str  # Lighter center glow behind product
    bg_color_2: str  # Darker vignette / outer niche tone
    accent_color: str
    text_color: str
    contrast_delta_e: float = Field(ge=0.0)
    text_contrast_ratio: float = Field(ge=1.0)


class BackgroundConfig(BaseModel):
    """User-configurable product-aware background settings."""

    mode: BackgroundMode = "auto"
    strategy: PaletteStrategy = "auto"
    batch_palette_mode: BatchPaletteMode = "brand"
    category: str = Field(default="general", max_length=40)
    custom_accent: str | None = None
    manual_bg_color_1: str | None = None
    manual_bg_color_2: str | None = None
    effect_type: Literal[
        "none",
        "silk_smoke",
        "particles",
        "light_rays",
        "bokeh",
    ] = "none"
    glow_intensity: float = Field(default=0.45, ge=0.0, le=1.0)
    rim_light_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    uniform_box: bool = False
    inner_box: bool = False
    image_display_profile: Literal["standard", "spatial_portrait"] = "standard"
    keep_video_background: bool = False
    video_display_mode: VideoDisplayMode = "screen_playback"
    black_background_color: str | None = None
    video_lossless_export: bool = False
    display_mount: DisplayMount = "recessed"
    video_treatment: VideoTreatment = "original"
    video_depth: float = Field(default=0.45, ge=0.0, le=1.0)
    video_box_style: Literal["immersive", "suspended"] = "immersive"
    video_frameless: bool = False
    custom_bg_image_key: str | None = None
    custom_bg_mode: Literal["image", "palette_only"] = "image"
    custom_bg_tint_strength: float = Field(default=0.0, ge=0.0, le=0.85)

    @model_validator(mode="before")
    @classmethod
    def _compat_video_display_mode(cls, data):
        if isinstance(data, dict) and "video_display_mode" not in data:
            if data.get("keep_video_background") is True:
                data = dict(data)
                data["video_display_mode"] = "ambient_cover"
        return data

    @field_validator("custom_accent", "manual_bg_color_1", "manual_bg_color_2", "black_background_color")
    @classmethod
    def validate_opt_hex(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return _check_hex(value.strip())


class ColorAnalyzeResponse(BaseModel):
    """Response returned by POST /analyze/color."""

    analysis: ColorAnalysisResult
    recommended_strategy: Literal["monochrome_deep", "analogous", "complementary", "triadic_soft"]
    selected_palette: PaletteSuggestion
    suggestions: list[PaletteSuggestion]
