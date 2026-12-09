"""Pydantic schemas for Campaign Creative themes and dominant-color ranking."""

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

EffectType = Literal[
    "water_splash",
    "silk_smoke",
    "particles",
    "light_rays",
    "bokeh",
    "grid_glow",
    "none",
]

CampaignLayout = Literal[
    "text_left_product_right",
    "product_left_text_right",
    "center_hero",
    "bottom_text",
]

FontFamily = Literal["noto_sans", "noto_serif", "noto_mono"]
FontWeight = Literal["regular", "bold", "black"]


def _validate_hex(value: str) -> str:
    if not HEX_COLOR_RE.match(value):
        raise ValueError(f"Expected 6-digit hex color like #1A2B3C, got '{value}'")
    return value.upper()


class ThemeDefinition(BaseModel):
    """Validated Campaign Creative theme definition."""

    id: str = Field(min_length=2, max_length=80, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    name: str = Field(min_length=2, max_length=100)
    category: str = Field(default="General", max_length=60)
    gradient_colors: list[str] = Field(min_length=2, max_length=3)
    accent_color: str
    text_color: str = "#FFFFFF"
    subtext_color: str = "#E2E8F0"
    cta_bg_color: str | None = None
    cta_text_color: str = "#090D16"
    font_family: FontFamily = "noto_sans"
    font_weight: FontWeight = "bold"
    effect_type: EffectType = "silk_smoke"
    glow_intensity: float = Field(default=0.65, ge=0.0, le=1.0)
    default_layout: CampaignLayout = "text_left_product_right"
    is_system: bool = False

    @field_validator("gradient_colors")
    @classmethod
    def validate_gradient_colors(cls, colors: list[str]) -> list[str]:
        return [_validate_hex(c) for c in colors]

    @field_validator("accent_color", "text_color", "subtext_color", "cta_text_color")
    @classmethod
    def validate_color_fields(cls, value: str) -> str:
        return _validate_hex(value)

    @field_validator("cta_bg_color")
    @classmethod
    def validate_optional_color(cls, value: str | None) -> str | None:
        return _validate_hex(value) if value is not None else None

    @model_validator(mode="after")
    def populate_cta_bg_default(self) -> "ThemeDefinition":
        if self.cta_bg_color is None:
            self.cta_bg_color = self.accent_color
        return self


class ThemeCreateRequest(BaseModel):
    """Payload to create, duplicate, or update a custom Campaign Creative theme."""

    id: str | None = Field(default=None, max_length=80)
    name: str = Field(min_length=2, max_length=100)
    category: str = Field(default="Custom", max_length=60)
    gradient_colors: list[str] = Field(min_length=2, max_length=3)
    accent_color: str
    text_color: str = "#FFFFFF"
    subtext_color: str = "#E2E8F0"
    cta_bg_color: str | None = None
    cta_text_color: str = "#090D16"
    font_family: FontFamily = "noto_sans"
    font_weight: FontWeight = "bold"
    effect_type: EffectType = "silk_smoke"
    glow_intensity: float = Field(default=0.65, ge=0.0, le=1.0)
    default_layout: CampaignLayout = "text_left_product_right"


class ThemeSuggestionItem(BaseModel):
    """Ranked theme match for an uploaded product."""

    theme: ThemeDefinition
    match_score: float = Field(ge=0.0, le=1.0)
    hue_distance_deg: float = Field(ge=0.0, le=180.0)


class ThemeSuggestResponse(BaseModel):
    """Dominant product color and ranked theme suggestions."""

    dominant_color: str
    palette_colors: list[str]
    suggestions: list[ThemeSuggestionItem]

