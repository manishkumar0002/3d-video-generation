"""Job creation, polling, retry, preview, and download API endpoints."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import enforce_rate_limit, get_db, get_settings_dep, get_storage_dep
from app.core.config import Settings
from app.db.models import JobItem
from app.pipeline.video_core import estimate_video_metrics
from app.schemas.job import JobResponse
from app.templates.specs import get_canvas_size
from app.services.job_service import (
    _parse_campaign_meta,
    build_job_zip_bytes,
    get_job_or_404,
    recalculate_job_status,
    serialize_job,
)
from app.services.job_submission import create_batch_job
from app.storage.base import StorageBackend
from app.workers.tasks import enqueue_job_items

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post("", response_model=JobResponse, status_code=status.HTTP_201_CREATED)
async def create_job(
    background_tasks: BackgroundTasks,
    files: Annotated[list[UploadFile], File(description="Product photos or turntable video")],
    settings: Annotated[str | None, Form(description="JSON-encoded RenderSettings")] = None,
    captions: Annotated[str | None, Form(description="Optional JSON map of filename or index -> caption")] = None,
    video_options: Annotated[str | None, Form(description="Optional JSON map of upload index to video source type and background color")] = None,
    mode: Annotated[Literal["hybrid", "ai_premium", "campaign", "rotate360"] | None, Form()] = None,
    campaign_config: Annotated[str | None, Form(description="Optional JSON CampaignConfig")] = None,
    campaign_overrides: Annotated[str | None, Form(description="Optional JSON map of index/filename -> copy overrides")] = None,
    rotate_config: Annotated[str | None, Form(description="Optional JSON RotateConfig")] = None,
    custom_background: Annotated[UploadFile | None, File(description="Optional custom background image")] = None,
    _: None = Depends(enforce_rate_limit),
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage_dep),
    app_settings: Settings = Depends(get_settings_dep),
) -> JobResponse:
    """Create a batch SpaceFrame, Campaign Creative, or 360 Rotate rendering job."""
    job, item_ids = await create_batch_job(
        db=db,
        storage=storage,
        files=files,
        settings_raw=settings,
        captions_raw=captions,
        video_options_raw=video_options,
        app_settings=app_settings,
        mode_override=mode,
        campaign_config_raw=campaign_config,
        campaign_overrides_raw=campaign_overrides,
        rotate_config_raw=rotate_config,
        custom_background=custom_background,
    )
    enqueue_job_items(item_ids, background_tasks=background_tasks)
    return serialize_job(job)


@router.get("/estimate-video")
def estimate_video_output(
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] = Query(default="9:16"),
    output_size: Literal["1080p", "4K"] = Query(default="1080p"),
    quality: Literal["preview", "standard", "high"] = Query(default="standard"),
    duration_s: float = Query(default=10.0, ge=1.0, le=60.0),
    fps: int = Query(default=30, ge=15, le=60),
    compatibility_mode: bool = Query(default=False),
) -> dict:
    """Return estimated encoded MP4 resolution, bitrate profile, file size, and render time."""
    w, h = get_canvas_size(aspect_ratio, output_size)
    return estimate_video_metrics(
        width=w,
        height=h,
        quality=quality,
        duration_s=duration_s,
        fps=fps,
        compatibility_mode=compatibility_mode,
    )


@router.get("/{job_id}", response_model=JobResponse)
def get_job(job_id: str, db: Session = Depends(get_db)) -> JobResponse:
    """Poll job progress, per-item status, SSIM integrity warnings, and output URLs."""
    job = get_job_or_404(db, job_id)
    return serialize_job(job)


@router.post("/{job_id}/retry", response_model=JobResponse)
def retry_job(
    job_id: str,
    background_tasks: BackgroundTasks,
    item_id: str | None = Query(default=None, description="Optional single failed item ID to retry"),
    db: Session = Depends(get_db),
) -> JobResponse:
    """Retry all failed items in a batch (or a specific item)."""
    job = get_job_or_404(db, job_id)
    targets = [
        item
        for item in job.items
        if item.status == "failed" and (item_id is None or item.id == item_id)
    ]
    if not targets:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No failed items found matching retry criteria.",
        )

    retry_ids: list[str] = []
    for item in targets:
        item.status = "pending"
        item.progress = 0
        item.error_message = None
        retry_ids.append(item.id)

    db.commit()
    recalculate_job_status(db, job.id)
    enqueue_job_items(retry_ids, background_tasks=background_tasks)
    return serialize_job(get_job_or_404(db, job.id))


@router.get("/{job_id}/download")
def download_job_output(
    job_id: str,
    format: Literal[
        "zip",
        "png",
        "jpg",
        "mp4",
        "webm",
        "mov",
        "spritesheet",
        "spritesheet_json",
        "viewer",
        "glb",
        "mockup",
        "bezel",
        "tile_png",
        "tile_mp4",
    ] = Query(default="zip"),
    item_id: str | None = Query(default=None),
    tile: str | None = Query(default=None, description="Tile label such as tile_r1_c1 for tile_png/tile_mp4"),
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage_dep),
) -> Response:
    """Download a rendered asset (PNG/JPG/MP4/WebM/Spritesheet/Viewer/GLB/tile/mockup) or full batch ZIP."""
    if format == "zip":
        zip_bytes = build_job_zip_bytes(db, storage, job_id)
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="spaceframe_{job_id[:8]}.zip"'},
        )

    if not item_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="item_id query parameter is required when format is not zip.",
        )

    item = db.get(JobItem, item_id)
    if item is None or item.job_id != job_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job item not found.")

    cmeta = _parse_campaign_meta(item)
    stem = item.sanitized_filename.rsplit(".", 1)[0]

    if format in ("tile_png", "tile_mp4"):
        if not tile:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="tile parameter is required.")
        tile_entry = next((t for t in cmeta.get("tiles", []) if t.get("label") == tile), None)
        if not tile_entry:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Tile '{tile}' not found.")
        key = tile_entry.get("png_key") if format == "tile_png" else tile_entry.get("mp4_key")
        media_type = "image/png" if format == "tile_png" else "video/mp4"
        ext = "png" if format == "tile_png" else "mp4"
        dl_name = f"{stem}_{tile}.{ext}"
    else:
        key_map = {
            "png": (item.output_png_key, "image/png", "png"),
            "jpg": (item.output_jpg_key, "image/jpeg", "jpg"),
            "mp4": (item.output_mp4_key, "video/mp4", "mp4"),
            "webm": (cmeta.get("webm_key"), "video/webm", "webm"),
            "mov": (cmeta.get("alpha_mov_key"), "video/quicktime", "mov"),
            "spritesheet": (cmeta.get("spritesheet_png_key"), "image/png", "png"),
            "spritesheet_json": (cmeta.get("spritesheet_json_key"), "application/json", "json"),
            "viewer": (cmeta.get("viewer_html_key"), "text/html", "html"),
            "glb": (cmeta.get("glb_key"), "model/gltf-binary", "glb"),
            "mockup": (cmeta.get("mockup_key"), "image/png", "png"),
            "bezel": (cmeta.get("bezel_preview_key"), "image/png", "png"),
        }
        key, media_type, ext = key_map[format]
        dl_name = f"{stem}_{format}.{ext}"

    if not key or not storage.exists(key):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Output format '{format}' is not available for this item.",
        )

    return Response(
        content=storage.get_bytes(key),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{dl_name}"'},
    )


@router.get("/{job_id}/items/{item_id}/preview")
def preview_job_item(
    job_id: str,
    item_id: str,
    kind: Literal[
        "input",
        "cutout",
        "png",
        "jpg",
        "mp4",
        "webm",
        "spritesheet",
        "viewer",
        "mockup",
        "bezel",
        "enclosure",
    ] = Query(
        default="png"
    ),
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage_dep),
) -> Response:
    """Serve inline image/video/HTML previews for the SpaceFrame Studio UI."""
    item = db.get(JobItem, item_id)
    if item is None or item.job_id != job_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job item not found.")

    cmeta = _parse_campaign_meta(item)
    key_map = {
        "input": (item.input_key, "image/png"),
        "cutout": (item.cutout_key, "image/png"),
        "png": (item.output_png_key, "image/png"),
        "jpg": (item.output_jpg_key, "image/jpeg"),
        "mp4": (item.output_mp4_key, "video/mp4"),
        "webm": (cmeta.get("webm_key"), "video/webm"),
        "spritesheet": (cmeta.get("spritesheet_png_key"), "image/png"),
        "viewer": (cmeta.get("viewer_html_key"), "text/html"),
        "mockup": (cmeta.get("mockup_key"), "image/png"),
        "bezel": (cmeta.get("bezel_preview_key"), "image/png"),
        "enclosure": (cmeta.get("enclosure_key"), "image/png"),
    }
    key, media_type = key_map[kind]
    if not key or not storage.exists(key):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Preview '{kind}' unavailable.")

    if kind == "input":
        kl = key.lower()
        if kl.endswith((".jpg", ".jpeg")):
            media_type = "image/jpeg"
        elif kl.endswith(".webp"):
            media_type = "image/webp"
        elif kl.endswith(".mp4"):
            media_type = "video/mp4"
        elif kl.endswith(".mov"):
            media_type = "video/quicktime"
        elif kl.endswith(".webm"):
            media_type = "video/webm"

    return Response(
        content=storage.get_bytes(key),
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=3600",
            "Vary": "Origin",
        },
    )

