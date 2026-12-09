"""Pydantic schemas for 360-degree auto-rotating product rendering."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.campaign import VideoWallConfig
from app.schemas.palette import BackgroundConfig

RotateSource = Literal["turntable", "single_3d"]
RotateDirection = Literal["cw", "ccw"]
RotateEase = Literal["linear", "smooth"]


class RotateConfig(BaseModel):
    """Configuration for 360-degree product turntable or single-photo Quick 3D rendering."""

    source: RotateSource = "turntable"
    palette: BackgroundConfig = Field(default_factory=BackgroundConfig)
    duration_s: float = Field(default=8.0, ge=3.0, le=20.0)
    fps: int = Field(default=30, ge=15, le=60)
    direction: RotateDirection = "cw"
    ease: RotateEase = "linear"
    shadow: bool = True
    reflection: bool = True
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] = "1:1"
    output_size: Literal["1080p", "4K"] = "1080p"
    video_quality: Literal["preview", "standard", "high"] = "standard"
    video_compatibility_mode: bool = False
    export_webm: bool = True
    export_spritesheet: bool = True
    export_html_viewer: bool = True
    manual_drag_toggle: bool = True
    video_wall: VideoWallConfig = Field(default_factory=VideoWallConfig)
