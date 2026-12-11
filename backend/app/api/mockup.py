"""Standalone lobby/mall mockup preview endpoint."""

from __future__ import annotations

import io
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from PIL import Image
from sqlalchemy.orm import Session

from app.api.deps import enforce_rate_limit, get_db, get_settings_dep, get_storage_dep
from app.core.config import Settings
from app.core.security import validate_image_upload
from app.db.models import JobItem
from app.pipeline.mockup import render_lobby_mockup
from app.schemas.campaign import MockupScene, VideoWallConfig
from app.storage.base import StorageBackend

router = APIRouter(prefix="/mockup", tags=["mockup"])


@router.post("")
def generate_mockup_preview(
    _: None = Depends(enforce_rate_limit),
    file: Annotated[UploadFile | None, File(description="Optional master creative PNG/JPG/WEBP")] = None,
    job_id: Annotated[str | None, Form()] = None,
    item_id: Annotated[str | None, Form()] = None,
    scene: Annotated[MockupScene, Form()] = "luxury_mall_atrium",
    rows: Annotated[int, Form(ge=1, le=3)] = 2,
    cols: Annotated[int, Form(ge=1, le=3)] = 2,
    bezel_gap_px: Annotated[int, Form(ge=0, le=120)] = 12,
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage_dep),
    app_settings: Settings = Depends(get_settings_dep),
) -> Response:
    """Render a lobby/mall perspective-warped preview PNG from an uploaded image or rendered JobItem."""
    if file is not None:
        raw = file.file.read(app_settings.max_file_size_bytes + 1)
        validate_image_upload(
            data=raw,
            filename=file.filename,
            content_type=file.content_type,
            max_size_bytes=app_settings.max_file_size_bytes,
        )
        with Image.open(io.BytesIO(raw)) as img:
            master_rgb = img.convert("RGB")
    elif job_id and item_id:
        item = db.get(JobItem, item_id)
        if item is None or item.job_id != job_id or not item.output_png_key:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rendered item image not found.")
        raw = storage.get_bytes(item.output_png_key)
        with Image.open(io.BytesIO(raw)) as img:
            master_rgb = img.convert("RGB")
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either an uploaded master image file or (job_id + item_id).",
        )

    wall = VideoWallConfig(rows=rows, cols=cols, bezel_gap_px=bezel_gap_px)
    mockup_img = render_lobby_mockup(master_rgb=master_rgb, wall=wall, scene_id=scene)
    buf = io.BytesIO()
    mockup_img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")

