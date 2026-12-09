"""Schemas for saved rendering presets."""

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.job import RenderSettings


class PresetCreate(BaseModel):
    """Payload to save a reusable studio preset."""

    name: str = Field(min_length=2, max_length=80)
    description: str | None = Field(default=None, max_length=255)
    settings: RenderSettings


class PresetResponse(BaseModel):
    """Saved preset representation."""

    id: str
    name: str
    description: str | None = None
    is_system: bool
    settings: RenderSettings
    created_at: datetime

