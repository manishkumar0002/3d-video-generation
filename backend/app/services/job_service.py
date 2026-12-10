"""Job orchestration, image processing execution, ZIP export, and retry logic."""

from __future__ import annotations

import io
import json
import logging
import threading
import time
import uuid
import zipfile
from collections import defaultdict
from pathlib import Path

from fastapi import HTTPException, UploadFile, status
from PIL import Image, ImageOps
from pydantic import TypeAdapter, ValidationError
from sqlalchemy import select, update
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings, get_settings
from app.core.security import validate_image_upload, validate_video_upload
from app.db.models import Job, JobItem, Preset
from app.pipeline.campaign import build_campaign_background_plate, render_campaign_creative
from app.pipeline.campaign_video import export_campaign_mp4s_detailed
from app.pipeline.compositor import composite_product_into_spaceframe, resolve_hybrid_palette
from app.pipeline.cutout import extract_product_cutout
from app.pipeline.mockup import render_lobby_mockup
from app.pipeline.quality import compute_masked_ssim
from app.pipeline.rotate_export import export_rotate360_bundle, generate_interactive_html_viewer
from app.pipeline.video import export_floating_mp4_detailed, export_spaceframe_360_bundle
from app.pipeline.video_core import EncodedVideoResult, VideoProbeResult
from app.pipeline.video_keyer import choose_automatic_video_options, export_video_with_enclosure, is_video_asset
from app.pipeline.videowall import render_bezel_overlay_preview, split_master_into_tiles
from app.providers.base import ProviderNotConfiguredError, ProviderRequestError
from app.providers.factory import get_ai_provider
from app.providers.rotator import get_rotator_provider
from app.schemas.campaign import CampaignConfig, CampaignItemTextOverride
from app.schemas.job import JobItemResponse, JobResponse, RenderSettings, TileOutputInfo, VideoItemOptions
from app.schemas.palette import PaletteSuggestion
from app.schemas.rotate import RotateConfig
from app.services.theme_service import get_theme_by_id
from app.storage.base import StorageBackend
from app.templates.generator import _compute_geometry, compute_video_geometry
from app.templates.specs import hex_to_rgb

logger = logging.getLogger(__name__)

AI_SSIM_WARNING_THRESHOLD = 0.85
_JOB_PALETTE_LOCKS: dict[str, threading.Lock] = defaultdict(threading.Lock)


def _serialize_video_meta(
    probe: VideoProbeResult | None,
    quality: str | None = None,
    ssim_vs_master: float | None = None,
    loop_diff_mae: float | None = None,
) -> dict | None:
    if probe is None:
        return None
    return {
        "width": probe.width,
        "height": probe.height,
        "codec": probe.codec_name,
        "profile": probe.profile,
        "level": probe.level,
        "pix_fmt": probe.pix_fmt,
        "fps": probe.fps,
        "duration_s": probe.duration_s,
        "bit_rate": probe.bit_rate,
        "file_bytes": probe.file_bytes,
        "quality": quality,
        "ssim_vs_master": ssim_vs_master,
        "loop_diff_mae": loop_diff_mae,
    }


def _make_stage_progress_cb(db: Session, item: JobItem, base_pct: int = 72, span: int = 24):
    def _cb(stage: str, pct: int) -> None:
        mapped = max(item.progress, min(98, base_pct + int(round((pct / 100.0) * span))))
        if mapped != item.progress:
            item.progress = mapped
            db.commit()

    return _cb


def _encode_png(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _encode_jpg(image: Image.Image, quality: int = 94) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def _parse_campaign_meta(item: JobItem) -> dict:
    if not item.campaign_metadata_json:
        return {}
    try:
        data = json.loads(item.campaign_metadata_json)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def serialize_job(job: Job) -> JobResponse:
    """Convert ORM Job and its JobItems into a public API response."""
    settings = RenderSettings.model_validate_json(job.settings_json)
    items_resp: list[JobItemResponse] = []
    total_progress = 0

    for item in job.items:
        total_progress += item.progress
        base_preview = f"/jobs/{job.id}/items/{item.id}/preview"
        base_dl = f"/jobs/{job.id}/download?item_id={item.id}"
        cmeta = _parse_campaign_meta(item)

        tiles_info = [
            TileOutputInfo(
                label=t["label"],
                row=int(t["row"]),
                col=int(t["col"]),
                png_url=f"{base_dl}&format=tile_png&tile={t['label']}" if t.get("png_key") else None,
                mp4_url=f"{base_dl}&format=tile_mp4&tile={t['label']}" if t.get("mp4_key") else None,
            )
            for t in cmeta.get("tiles", [])
        ]

        resolved_pal = None
        if cmeta.get("resolved_palette"):
            try:
                resolved_pal = PaletteSuggestion.model_validate(cmeta["resolved_palette"])
            except Exception:
                resolved_pal = None

        items_resp.append(
            JobItemResponse(
                id=item.id,
                position=item.position,
                original_filename=item.original_filename,
                sanitized_filename=item.sanitized_filename,
                caption=item.caption,
                status=item.status,  # type: ignore[arg-type]
                progress=item.progress,
                attempts=item.attempts,
                error_message=item.error_message,
                input_url=f"{base_preview}?kind=input",
                video_options=cmeta.get("video_options"),
                resolved_video_options=cmeta.get("resolved_video_options"),
                cutout_url=f"{base_preview}?kind=cutout" if item.cutout_key else None,
                output_png_url=f"{base_dl}&format=png" if item.output_png_key else None,
                output_jpg_url=f"{base_dl}&format=jpg" if item.output_jpg_key else None,
                output_mp4_url=f"{base_dl}&format=mp4" if item.output_mp4_key else None,
                ssim_score=item.ssim_score,
                logo_integrity_warning=item.logo_integrity_warning,
                processing_ms=item.processing_ms,
                headline=cmeta.get("headline"),
                subtext=cmeta.get("subtext"),
                cta_tag=cmeta.get("cta_tag"),
                seam_warnings=list(cmeta.get("seam_warnings", [])),
                bezel_preview_url=f"{base_preview}?kind=bezel" if cmeta.get("bezel_preview_key") else None,
                mockup_url=f"{base_preview}?kind=mockup" if cmeta.get("mockup_key") else None,
                tiles=tiles_info,
                resolved_palette=resolved_pal,
                webm_url=f"{base_dl}&format=webm" if cmeta.get("webm_key") else None,
                alpha_mov_url=f"{base_dl}&format=mov" if cmeta.get("alpha_mov_key") else None,
                spritesheet_url=f"{base_dl}&format=spritesheet" if cmeta.get("spritesheet_png_key") else None,
                viewer_url=f"{base_dl}&format=viewer" if cmeta.get("viewer_html_key") else None,
                glb_url=f"{base_dl}&format=glb" if cmeta.get("glb_key") else None,
                rotate_warning=cmeta.get("rotate_warning"),
                loop_closed_at=cmeta.get("loop_closed_at"),
                video_quality_meta=cmeta.get("video_quality_meta"),
                enclosure_url=f"{base_preview}?kind=enclosure" if cmeta.get("enclosure_key") else None,
                video_placement=cmeta.get("video_placement"),
            )
        )

    avg_progress = int(round(total_progress / len(job.items))) if job.items else 100
    has_completed = job.completed_items > 0

    return JobResponse(
        id=job.id,
        status=job.status,  # type: ignore[arg-type]
        settings=settings,
        preset_id=job.preset_id,
        total_items=job.total_items,
        completed_items=job.completed_items,
        failed_items=job.failed_items,
        progress_percent=avg_progress,
        created_at=job.created_at,
        updated_at=job.updated_at,
        download_zip_url=f"/jobs/{job.id}/download?format=zip" if has_completed else None,
        items=items_resp,
    )


def recalculate_job_status(db: Session, job_id: str) -> None:
    """Recompute job counters and aggregate status from its items."""
    # Serialize recounts for the same job before reading item statuses. SQLite
    # acquires a write lock here, and PostgreSQL locks the matching job row.
    db.execute(update(Job).where(Job.id == job_id).values(updated_at=Job.updated_at))
    job = db.scalar(
        select(Job)
        .options(selectinload(Job.items))
        .where(Job.id == job_id)
        .execution_options(populate_existing=True)
    )
    if job is None:
        return

    completed = sum(1 for i in job.items if i.status == "completed")
    failed = sum(1 for i in job.items if i.status == "failed")
    pending_or_active = sum(1 for i in job.items if i.status in ("pending", "processing"))

    job.completed_items = completed
    job.failed_items = failed
    if pending_or_active > 0:
        job.status = "processing"
    elif failed == 0:
        job.status = "completed"
    elif completed > 0:
        job.status = "partial_failed"
    else:
        job.status = "failed"
    db.commit()


async def create_batch_job(
    db: Session,
    storage: StorageBackend,
    files: list[UploadFile],
    settings_raw: str | None,
    captions_raw: str | None,
    app_settings: Settings,
    mode_override: str | None = None,
    campaign_config_raw: str | None = None,
    campaign_overrides_raw: str | None = None,
    rotate_config_raw: str | None = None,
    custom_background: UploadFile | None = None,
    video_options_raw: str | None = None,
) -> tuple[Job, list[str]]:
    """Validate uploaded images/videos, persist inputs, and create Job + JobItem rows."""
    if not files:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Upload at least 1 file.")

    try:
        settings_dict = json.loads(settings_raw) if settings_raw else {}
        if not isinstance(settings_dict, dict):
            raise ValueError("settings must be a JSON object")
        if mode_override:
            settings_dict["mode"] = mode_override
        if campaign_config_raw:
            settings_dict["campaign_config"] = json.loads(campaign_config_raw)
        if rotate_config_raw:
            settings_dict["rotate_config"] = json.loads(rotate_config_raw)
        render_settings = RenderSettings.model_validate(settings_dict)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Invalid render settings JSON: {exc}",
        ) from exc

    max_allowed = 72 if render_settings.mode == "rotate360" else app_settings.max_files_per_batch
    if len(files) > max_allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Maximum {max_allowed} files allowed per batch.",
        )

    # If preset_id is provided and explicit overrides weren't locked, load preset defaults if requested
    if render_settings.preset_id:
        preset = db.get(Preset, render_settings.preset_id)
        if preset is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Referenced preset not found.")

    per_item_captions: dict[str, str] = {}
    if captions_raw:
        try:
            parsed = json.loads(captions_raw)
            if isinstance(parsed, dict):
                per_item_captions = {str(k): str(v).strip()[:80] for k, v in parsed.items() if str(v).strip()}
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid captions JSON: {exc}",
            ) from exc

    per_item_campaign: dict[str, CampaignItemTextOverride] = {}
    if campaign_overrides_raw:
        try:
            parsed_ov = json.loads(campaign_overrides_raw)
            if isinstance(parsed_ov, dict):
                per_item_campaign = {
                    str(k): CampaignItemTextOverride.model_validate(v)
                    for k, v in parsed_ov.items()
                    if isinstance(v, dict)
                }
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid campaign_overrides JSON: {exc}",
            ) from exc

    per_item_video: dict[int, VideoItemOptions] = {}
    if video_options_raw:
        try:
            per_item_video = TypeAdapter(dict[int, VideoItemOptions]).validate_json(video_options_raw)
        except ValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid video options: {exc.errors()[0]['msg']}",
            ) from exc
        for index in per_item_video:
            if (
                render_settings.mode not in ("hybrid", "ai_premium")
                or not 0 <= index < len(files)
                or not is_video_asset(files[index].filename, files[index].content_type)
            ):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Video options at upload index {index} require a Studio video.",
                )

    job_id = str(uuid.uuid4())
    if custom_background is not None:
        bg_raw = await custom_background.read()
        if bg_raw:
            safe_bg, bg_ext = validate_image_upload(
                data=bg_raw,
                filename=custom_background.filename,
                content_type=custom_background.content_type,
                max_size_bytes=app_settings.max_file_size_bytes,
            )
            bg_key = f"jobs/{job_id}/inputs/custom_bg_{safe_bg}"
            bg_mime = "image/jpeg" if bg_ext == "jpg" else f"image/{bg_ext}"
            storage.put_bytes(bg_key, bg_raw, content_type=bg_mime)
            render_settings.background_config.custom_bg_image_key = bg_key

    rotate_cfg = render_settings.rotate_config or RotateConfig()
    is_turntable_sequence = render_settings.mode == "rotate360" and rotate_cfg.source == "turntable"

    job = Job(
        id=job_id,
        status="queued",
        settings_json=render_settings.model_dump_json(),
        preset_id=render_settings.preset_id,
        total_items=1 if is_turntable_sequence else len(files),
        completed_items=0,
        failed_items=0,
    )
    db.add(job)

    item_ids: list[str] = []
    if is_turntable_sequence:
        input_keys: list[str] = []
        first_safe = "turntable"
        first_orig = files[0].filename or "turntable"
        first_is_video = False

        for idx, upload in enumerate(files):
            raw_bytes = await upload.read()
            fn_lower = (upload.filename or "").lower()
            ct_lower = (upload.content_type or "").lower()
            is_vid = fn_lower.endswith((".mp4", ".mov", ".webm")) or ct_lower.startswith("video/")
            if len(files) == 1 and is_vid:
                safe_name, ext = validate_video_upload(
                    data=raw_bytes,
                    filename=upload.filename,
                    content_type=upload.content_type,
                    max_size_bytes=app_settings.max_video_size_mb * 1024 * 1024,
                )
                mime = f"video/{'quicktime' if ext == 'mov' else ext}"
                first_is_video = True
            else:
                safe_name, ext = validate_image_upload(
                    data=raw_bytes,
                    filename=upload.filename,
                    content_type=upload.content_type,
                    max_size_bytes=app_settings.max_file_size_bytes,
                )
                mime = "image/jpeg" if ext == "jpg" else f"image/{ext}"
            if idx == 0:
                first_safe = safe_name
            key = f"jobs/{job_id}/inputs/{idx:03d}_{safe_name}"
            storage.put_bytes(key, raw_bytes, content_type=mime)
            input_keys.append(key)

        if not first_is_video and len(input_keys) < 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Upload at least 1 photo or turntable video.",
            )

        item_id = str(uuid.uuid4())
        item = JobItem(
            id=item_id,
            job_id=job_id,
            position=0,
            original_filename=first_orig,
            sanitized_filename=first_safe,
            status="pending",
            progress=0,
            attempts=0,
            input_key=input_keys[0],
            campaign_metadata_json=json.dumps({"rotate_input_keys": input_keys}),
        )
        db.add(item)
        item_ids.append(item_id)
    else:
        for idx, upload in enumerate(files):
            raw_bytes = await upload.read()
            is_vid_upload = (
                render_settings.mode in ("hybrid", "ai_premium")
                and is_video_asset(upload.filename, upload.content_type)
            )
            if is_vid_upload:
                safe_name, ext = validate_video_upload(
                    data=raw_bytes,
                    filename=upload.filename,
                    content_type=upload.content_type,
                    max_size_bytes=app_settings.max_video_size_mb * 1024 * 1024,
                )
                mime = f"video/{'quicktime' if ext == 'mov' else ext}"
            else:
                safe_name, ext = validate_image_upload(
                    data=raw_bytes,
                    filename=upload.filename,
                    content_type=upload.content_type,
                    max_size_bytes=app_settings.max_file_size_bytes,
                )
                mime = "image/jpeg" if ext == "jpg" else f"image/{ext}"
            item_id = str(uuid.uuid4())
            input_key = f"jobs/{job_id}/inputs/{item_id}_{safe_name}"
            storage.put_bytes(input_key, raw_bytes, content_type=mime)

            item_caption = per_item_captions.get(str(idx)) or per_item_captions.get(upload.filename or "") or None
            ov = per_item_campaign.get(str(idx)) or per_item_campaign.get(upload.filename or "")
            meta_init: dict = {}
            if is_vid_upload:
                meta_init["is_video_input"] = True
                if idx in per_item_video:
                    meta_init["video_options"] = per_item_video[idx].model_dump()
            if ov:
                meta_init.update(
                    {
                        "headline": ov.headline,
                        "subtext": ov.subtext,
                        "cta_tag": ov.cta_tag,
                    }
                )
            initial_meta = json.dumps(meta_init) if meta_init else None
            item = JobItem(
                id=item_id,
                job_id=job_id,
                position=idx,
                original_filename=upload.filename or safe_name,
                sanitized_filename=safe_name,
                caption=item_caption,
                status="pending",
                progress=0,
                attempts=0,
                input_key=input_key,
                campaign_metadata_json=initial_meta,
            )
            db.add(item)
            item_ids.append(item_id)

    db.commit()
    return get_job_or_404(db, job_id), item_ids


def get_job_or_404(db: Session, job_id: str) -> Job:
    job = db.scalar(select(Job).options(selectinload(Job.items)).where(Job.id == job_id))
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found.")
    return job


def process_job_item(db: Session, storage: StorageBackend, item_id: str, app_settings: Settings | None = None) -> None:
    """Execute cutout extraction, SpaceFrame compositing (or AI edit), SSIM check, and MP4 export."""
    cfg = app_settings or get_settings()
    item = db.get(JobItem, item_id)
    if item is None:
        logger.warning("JobItem %s not found; skipping.", item_id)
        return

    job = db.get(Job, item.job_id)
    if job is None:
        return

    render_settings = RenderSettings.model_validate_json(job.settings_json)
    started = time.perf_counter()

    item.status = "processing"
    item.progress = 15
    item.attempts += 1
    item.error_message = None
    job.status = "processing"
    db.commit()

    try:
        stem = Path(item.sanitized_filename).stem
        existing_meta = _parse_campaign_meta(item)

        if render_settings.mode == "rotate360":
            rotate_cfg = render_settings.rotate_config or RotateConfig()
            input_keys = existing_meta.get("rotate_input_keys") or [item.input_key]
            input_blobs = [(storage.get_bytes(k), Path(k).name) for k in input_keys]

            item.progress = 30
            db.commit()

            rotator = get_rotator_provider(rotate_cfg.source)
            seq_out = rotator.build_rotation_frames(
                input_blobs=input_blobs,
                direction=rotate_cfg.direction,
                app_settings=cfg,
                storage=storage,
            )

            cutout_key = f"jobs/{job.id}/cutouts/{item.id}_0deg.png"
            storage.put_bytes(cutout_key, _encode_png(seq_out.cutout_frames[0]), content_type="image/png")
            item.cutout_key = cutout_key
            item.progress = 65
            db.commit()

            bundle = export_rotate360_bundle(
                seq_out.cutout_frames,
                rotate_cfg,
                progress_cb=_make_stage_progress_cb(db, item, base_pct=65, span=30),
            )

            png_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_360_preview.png"
            with Image.open(io.BytesIO(bundle.preview_png)) as p_im:
                jpg_bytes = _encode_jpg(p_im)
            jpg_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_360_preview.jpg"
            mp4_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_360.mp4"

            storage.put_bytes(png_key, bundle.preview_png, content_type="image/png")
            storage.put_bytes(jpg_key, jpg_bytes, content_type="image/jpeg")
            storage.put_bytes(mp4_key, bundle.mp4_bytes, content_type="video/mp4")

            item.output_png_key = png_key
            item.output_jpg_key = jpg_key
            item.output_mp4_key = mp4_key

            webm_key = None
            if bundle.webm_bytes:
                webm_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_360.webm"
                storage.put_bytes(webm_key, bundle.webm_bytes, content_type="video/webm")

            ss_png_key = None
            ss_json_key = None
            if bundle.spritesheet_png and bundle.spritesheet_json:
                ss_png_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_spritesheet.png"
                ss_json_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_spritesheet.json"
                storage.put_bytes(ss_png_key, bundle.spritesheet_png, content_type="image/png")
                storage.put_bytes(ss_json_key, bundle.spritesheet_json, content_type="application/json")

            viewer_key = None
            if bundle.viewer_html:
                viewer_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_viewer.html"
                storage.put_bytes(viewer_key, bundle.viewer_html, content_type="text/html")

            glb_key = None
            if seq_out.glb_bytes:
                glb_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_model.glb"
                storage.put_bytes(glb_key, seq_out.glb_bytes, content_type="model/gltf-binary")

            tiles_meta: list[dict] = []
            for rect_label, t_mp4_bytes in bundle.tile_mp4s.items():
                parts = rect_label.replace("tile_r", "").split("_c")
                r_num, c_num = int(parts[0]), int(parts[1])
                t_mp4_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_{rect_label}.mp4"
                storage.put_bytes(t_mp4_key, t_mp4_bytes, content_type="video/mp4")
                tiles_meta.append(
                    {
                        "label": rect_label,
                        "row": r_num,
                        "col": c_num,
                        "png_key": None,
                        "mp4_key": t_mp4_key,
                    }
                )

            item.campaign_metadata_json = json.dumps(
                {
                    "rotate_input_keys": input_keys,
                    "resolved_palette": bundle.palette.model_dump(),
                    "webm_key": webm_key,
                    "spritesheet_png_key": ss_png_key,
                    "spritesheet_json_key": ss_json_key,
                    "viewer_html_key": viewer_key,
                    "glb_key": glb_key,
                    "rotate_warning": seq_out.warning_message,
                    "loop_closed_at": seq_out.loop_closed_at,
                    "tiles": tiles_meta,
                    "video_quality_meta": _serialize_video_meta(
                        bundle.master_probe,
                        quality=rotate_cfg.video_quality,
                        ssim_vs_master=bundle.ssim_vs_master,
                        loop_diff_mae=bundle.loop_diff_mae,
                    ),
                }
            )
            ssim_score = seq_out.front_ssim_score
            logo_warning = bool(ssim_score is not None and ssim_score < AI_SSIM_WARNING_THRESHOLD)

        elif existing_meta.get("is_video_input") or is_video_asset(item.input_key):
            input_bytes = storage.get_bytes(item.input_key)
            video_options = existing_meta.get("video_options")
            resolved_video_options = None
            if video_options:
                options = VideoItemOptions.model_validate(video_options)
                if options.source_type == "auto":
                    options = choose_automatic_video_options(input_bytes, render_settings)
                    resolved_video_options = options.model_dump()
                use_custom_color = options.source_type == "black_background"
                background = render_settings.background_config.model_copy(update={
                    "video_display_mode": "replace_black" if use_custom_color else "screen_playback",
                    "black_background_color": options.background_color if use_custom_color else None,
                    "uniform_box": False if use_custom_color else render_settings.background_config.uniform_box,
                })
                render_settings = render_settings.model_copy(update={"background_config": background})
            custom_bg_img: Image.Image | None = None
            bg_img_key = render_settings.background_config.custom_bg_image_key
            if (
                bg_img_key
                and render_settings.background_config.custom_bg_mode == "image"
                and storage.exists(bg_img_key)
            ):
                with Image.open(io.BytesIO(storage.get_bytes(bg_img_key))) as bg_opened:
                    custom_bg_img = ImageOps.exif_transpose(bg_opened).convert("RGB")

            effective_caption = item.caption if item.caption is not None else render_settings.caption
            rep_final_rgb, plan, rep_cutout_resized, resolved_palette, enc_vid, enclosure_img = export_video_with_enclosure(
                video_bytes=input_bytes,
                settings=render_settings,
                caption=effective_caption,
                custom_bg_image=custom_bg_img,
                rembg_model=cfg.rembg_model,
                progress_cb=_make_stage_progress_cb(db, item, base_pct=35, span=58),
            )
            cutout_key = f"jobs/{job.id}/cutouts/{item.id}.png"
            storage.put_bytes(cutout_key, _encode_png(rep_cutout_resized), content_type="image/png")
            item.cutout_key = cutout_key

            png_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_spaceframe.png"
            jpg_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_spaceframe.jpg"
            mp4_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_spaceframe_box.mp4"
            storage.put_bytes(png_key, _encode_png(rep_final_rgb), content_type="image/png")
            storage.put_bytes(jpg_key, _encode_jpg(rep_final_rgb), content_type="image/jpeg")
            storage.put_bytes(mp4_key, enc_vid.master_bytes, content_type="video/mp4")

            enclosure_key = None
            if enclosure_img is not None:
                enclosure_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_enclosure.png"
                storage.put_bytes(enclosure_key, _encode_png(enclosure_img), content_type="image/png")

            item.output_png_key = png_key
            item.output_jpg_key = jpg_key
            item.output_mp4_key = mp4_key

            region = rep_final_rgb.crop((plan.x, plan.y, plan.x + plan.width, plan.y + plan.height))
            ssim_score = round(compute_masked_ssim(rep_cutout_resized, region), 4)
            logo_warning = False

            enc_geom = (
                compute_video_geometry(rep_final_rgb.width, rep_final_rgb.height)
                if enclosure_img is not None
                else _compute_geometry(rep_final_rgb.width, rep_final_rgb.height)
            )
            vid_bg_cfg = render_settings.background_config
            vid_meta: dict = {
                "is_video_input": True,
                "video_quality_meta": _serialize_video_meta(
                    enc_vid.master_probe,
                    quality=enc_vid.spec.quality,
                    ssim_vs_master=enc_vid.ssim_vs_master,
                    loop_diff_mae=enc_vid.loop_diff_mae,
                ),
                "video_placement": {
                    "x": plan.x,
                    "y": plan.y,
                    "width": plan.width,
                    "height": plan.height,
                    "canvas_width": rep_final_rgb.width,
                    "canvas_height": rep_final_rgb.height,
                    "back_box": list(enc_geom.back_box),
                    "outer_box": list(enc_geom.outer_box),
                    "display_mount": getattr(vid_bg_cfg, "display_mount", "recessed"),
                    "video_treatment": getattr(vid_bg_cfg, "video_treatment", "original"),
                    "video_depth": float(getattr(vid_bg_cfg, "video_depth", 0.45)),
                    "video_frameless": bool(getattr(vid_bg_cfg, "video_frameless", False)),
                },
            }
            if video_options:
                vid_meta["video_options"] = video_options
            if resolved_video_options is not None:
                vid_meta["resolved_video_options"] = resolved_video_options
            if enclosure_key:
                vid_meta["enclosure_key"] = enclosure_key
            if enc_vid.alpha_webm_bytes is not None:
                webm_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_transparent.webm"
                storage.put_bytes(webm_key, enc_vid.alpha_webm_bytes, content_type="video/webm")
                vid_meta["webm_key"] = webm_key
            if enc_vid.alpha_mov_bytes is not None:
                mov_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_transparent.mov"
                storage.put_bytes(mov_key, enc_vid.alpha_mov_bytes, content_type="video/quicktime")
                vid_meta["alpha_mov_key"] = mov_key
            if resolved_palette is not None:
                vid_meta["resolved_palette"] = resolved_palette.model_dump()
            item.campaign_metadata_json = json.dumps(vid_meta)

        else:
            input_bytes = storage.get_bytes(item.input_key)

            # 1. Background removal + reflection suppression + 1-2px edge cleanup
            cutout_rgba = extract_product_cutout(
                image_bytes=input_bytes,
                model_name=cfg.rembg_model,
                feather_px=1.5,
            )
            cutout_key = f"jobs/{job.id}/cutouts/{item.id}.png"
            storage.put_bytes(cutout_key, _encode_png(cutout_rgba), content_type="image/png")
            item.cutout_key = cutout_key
            item.progress = 45
            db.commit()

            if render_settings.mode == "campaign":
                campaign_cfg = render_settings.campaign_config or CampaignConfig()
                theme = campaign_cfg.theme_override or get_theme_by_id(db, campaign_cfg.theme_id, settings=cfg)

                eff_head = existing_meta.get("headline") or campaign_cfg.headline or item.caption or render_settings.caption
                eff_sub = existing_meta.get("subtext") or campaign_cfg.subtext
                eff_cta = existing_meta.get("cta_tag") or campaign_cfg.cta_tag

                final_rgb, cplan, resized_cutout = render_campaign_creative(
                    cutout_rgba=cutout_rgba,
                    theme=theme,
                    settings=render_settings,
                    campaign=campaign_cfg,
                    headline=eff_head,
                    subtext=eff_sub,
                    cta_tag=eff_cta,
                    app_settings=cfg,
                )

                px, py, pw, ph = cplan.product_box
                region = final_rgb.crop((px, py, px + pw, py + ph))
                ssim_score = round(compute_masked_ssim(resized_cutout, region), 4)
                logo_warning = False

                item.progress = 72
                db.commit()

                png_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_campaign_master.png"
                jpg_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_campaign_master.jpg"
                storage.put_bytes(png_key, _encode_png(final_rgb), content_type="image/png")
                storage.put_bytes(jpg_key, _encode_jpg(final_rgb), content_type="image/jpeg")
                item.output_png_key = png_key
                item.output_jpg_key = jpg_key

                tiles_meta = []
                wall = campaign_cfg.video_wall
                if wall.total_tiles > 1:
                    for tile in split_master_into_tiles(final_rgb, wall):
                        t_png_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_{tile.rect.label}.png"
                        storage.put_bytes(t_png_key, _encode_png(tile.image), content_type="image/png")
                        tiles_meta.append(
                            {
                                "label": tile.rect.label,
                                "row": tile.rect.row,
                                "col": tile.rect.col,
                                "png_key": t_png_key,
                                "mp4_key": None,
                            }
                        )

                bezel_key = None
                if wall.total_tiles > 1 and wall.include_bezel_preview:
                    bezel_img = render_bezel_overlay_preview(final_rgb, wall, cplan.seam_warnings)
                    bezel_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_bezel_preview.png"
                    storage.put_bytes(bezel_key, _encode_png(bezel_img), content_type="image/png")

                mockup_key = None
                if campaign_cfg.export_mockup:
                    mockup_img = render_lobby_mockup(final_rgb, wall, scene_id=campaign_cfg.mockup_scene)
                    mockup_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_mockup.png"
                    storage.put_bytes(mockup_key, _encode_png(mockup_img), content_type="image/png")

                if render_settings.export_mp4:
                    ai_plate_arr = None
                    if campaign_cfg.use_ai_plate:
                        ai_plate_arr = build_campaign_background_plate(
                            canvas_size=cplan.canvas_size,
                            theme=theme,
                            campaign=campaign_cfg,
                            focus_center=cplan.focus_center,
                            app_settings=cfg,
                        )
                    enc_res: EncodedVideoResult = export_campaign_mp4s_detailed(
                        cutout_rgba=resized_cutout,
                        theme=theme,
                        settings=render_settings,
                        campaign=campaign_cfg,
                        plan=cplan,
                        static_ai_plate=ai_plate_arr,
                        progress_cb=_make_stage_progress_cb(db, item, base_pct=74, span=22),
                    )
                    master_mp4_bytes = enc_res.master_bytes
                    tile_mp4_map = enc_res.tile_bytes
                    mp4_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_campaign_master.mp4"
                    storage.put_bytes(mp4_key, master_mp4_bytes, content_type="video/mp4")
                    item.output_mp4_key = mp4_key

                    for entry in tiles_meta:
                        lbl = entry["label"]
                        if lbl in tile_mp4_map:
                            t_mp4_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_{lbl}.mp4"
                            storage.put_bytes(t_mp4_key, tile_mp4_map[lbl], content_type="video/mp4")
                            entry["mp4_key"] = t_mp4_key

                item.campaign_metadata_json = json.dumps(
                    {
                        "headline": eff_head,
                        "subtext": eff_sub,
                        "cta_tag": eff_cta,
                        "seam_warnings": cplan.seam_warnings,
                        "bezel_preview_key": bezel_key,
                        "mockup_key": mockup_key,
                        "tiles": tiles_meta,
                        "video_quality_meta": (
                            _serialize_video_meta(
                                enc_res.master_probe,
                                quality=enc_res.spec.quality,
                                ssim_vs_master=enc_res.ssim_vs_master,
                                loop_diff_mae=enc_res.loop_diff_mae,
                            )
                            if render_settings.export_mp4
                            else None
                        ),
                    }
                )
            else:
                # 2. Product-aware Hybrid SpaceFrame composition (respecting brand vs per-product batch palette mode)
                brand_palette: PaletteSuggestion | None = None
                if (
                    render_settings.background_config.batch_palette_mode == "brand"
                    and render_settings.background_config.mode != "manual"
                ):
                    brand_key = f"jobs/{job.id}/brand_palette.json"
                    with _JOB_PALETTE_LOCKS[job.id]:
                        if storage.exists(brand_key):
                            brand_palette = PaletteSuggestion.model_validate_json(
                                storage.get_bytes(brand_key).decode("utf-8")
                            )
                        else:
                            resolved, _ = resolve_hybrid_palette(cutout_rgba, render_settings)
                            if resolved is not None:
                                brand_palette = resolved
                                storage.put_bytes(
                                    brand_key,
                                    resolved.model_dump_json().encode("utf-8"),
                                    content_type="application/json",
                                )

                custom_bg_img: Image.Image | None = None
                bg_img_key = render_settings.background_config.custom_bg_image_key
                if (
                    bg_img_key
                    and render_settings.background_config.custom_bg_mode == "image"
                    and storage.exists(bg_img_key)
                ):
                    with Image.open(io.BytesIO(storage.get_bytes(bg_img_key))) as bg_opened:
                        custom_bg_img = ImageOps.exif_transpose(bg_opened).convert("RGB")

                effective_caption = item.caption if item.caption is not None else render_settings.caption
                hybrid_rgb, plan, resized_cutout, resolved_palette = composite_product_into_spaceframe(
                    cutout_rgba=cutout_rgba,
                    settings=render_settings,
                    caption=effective_caption,
                    palette_override=brand_palette,
                    custom_bg_image=custom_bg_img,
                )

                final_rgb = hybrid_rgb
                ssim_score = None
                logo_warning = False

                if render_settings.mode == "ai_premium":
                    item.progress = 65
                    db.commit()
                    provider = get_ai_provider(render_settings.ai_provider, cfg)
                    final_rgb = provider.render_spaceframe(
                        base_composite_rgb=hybrid_rgb,
                        cutout_rgba=resized_cutout,
                        settings=render_settings,
                        caption=effective_caption,
                    )
                    region = final_rgb.crop((plan.x, plan.y, plan.x + plan.width, plan.y + plan.height))
                    ssim_score = round(compute_masked_ssim(resized_cutout, region), 4)
                    logo_warning = ssim_score < AI_SSIM_WARNING_THRESHOLD
                else:
                    region = final_rgb.crop((plan.x, plan.y, plan.x + plan.width, plan.y + plan.height))
                    ssim_score = round(compute_masked_ssim(resized_cutout, region), 4)
                    logo_warning = False

                item.progress = 80
                db.commit()

                png_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_spaceframe.png"
                jpg_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_spaceframe.jpg"
                storage.put_bytes(png_key, _encode_png(final_rgb), content_type="image/png")
                storage.put_bytes(jpg_key, _encode_jpg(final_rgb), content_type="image/jpeg")

                item.output_png_key = png_key
                item.output_jpg_key = jpg_key

                if resolved_palette is not None:
                    meta_payload: dict = {"resolved_palette": resolved_palette.model_dump()}
                else:
                    meta_payload = {}

                if render_settings.auto_rotate_360:
                    rot_out = get_rotator_provider("single_3d").build_rotation_frames(
                        input_blobs=[(input_bytes, item.sanitized_filename)],
                        direction="cw",
                        app_settings=cfg,
                        storage=storage,
                    )
                    cap_col = hex_to_rgb(resolved_palette.text_color) if resolved_palette else (42, 45, 52)
                    mp4_bytes, webm_bytes, ss_png, ss_json = export_spaceframe_360_bundle(
                        rotation_frames=rot_out.cutout_frames,
                        settings=render_settings,
                        plan=plan,
                        caption=effective_caption,
                        bg_color_1=resolved_palette.bg_color_1 if resolved_palette else None,
                        bg_color_2=resolved_palette.bg_color_2 if resolved_palette else None,
                        accent_color=resolved_palette.accent_color if resolved_palette else None,
                        caption_color=cap_col,
                        custom_bg_image=custom_bg_img,
                    )
                    mp4_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_spaceframe_360.mp4"
                    storage.put_bytes(mp4_key, mp4_bytes, content_type="video/mp4")
                    item.output_mp4_key = mp4_key

                    if webm_bytes:
                        wk = f"jobs/{job.id}/outputs/{item.id}_{stem}_spaceframe_360.webm"
                        storage.put_bytes(wk, webm_bytes, content_type="video/webm")
                        meta_payload["webm_key"] = wk
                    if ss_png and ss_json:
                        spk = f"jobs/{job.id}/outputs/{item.id}_{stem}_spritesheet.png"
                        sjk = f"jobs/{job.id}/outputs/{item.id}_{stem}_spritesheet.json"
                        storage.put_bytes(spk, ss_png, content_type="image/png")
                        storage.put_bytes(sjk, ss_json, content_type="application/json")
                        meta_payload["spritesheet_png_key"] = spk
                        meta_payload["spritesheet_json_key"] = sjk
                        vh = generate_interactive_html_viewer(
                            ss_png,
                            json.loads(ss_json.decode("utf-8")),
                            manual_drag=True,
                            auto_rotate=True,
                            direction="cw",
                        )
                        vhk = f"jobs/{job.id}/outputs/{item.id}_{stem}_viewer.html"
                        storage.put_bytes(vhk, vh, content_type="text/html")
                        meta_payload["viewer_html_key"] = vhk
                    if rot_out.glb_bytes:
                        gk = f"jobs/{job.id}/outputs/{item.id}_{stem}_model.glb"
                        storage.put_bytes(gk, rot_out.glb_bytes, content_type="model/gltf-binary")
                        meta_payload["glb_key"] = gk
                    if rot_out.warning_message:
                        meta_payload["rotate_warning"] = rot_out.warning_message
                elif render_settings.export_mp4:
                    cap_col = hex_to_rgb(resolved_palette.text_color) if resolved_palette else (42, 45, 52)
                    enc_float = export_floating_mp4_detailed(
                        cutout_rgba=resized_cutout,
                        settings=render_settings,
                        plan=plan,
                        caption=effective_caption,
                        bg_color_1=resolved_palette.bg_color_1 if resolved_palette else None,
                        bg_color_2=resolved_palette.bg_color_2 if resolved_palette else None,
                        accent_color=resolved_palette.accent_color if resolved_palette else None,
                        caption_color=cap_col,
                        progress_cb=_make_stage_progress_cb(db, item, base_pct=80, span=17),
                        custom_bg_image=custom_bg_img,
                    )
                    mp4_key = f"jobs/{job.id}/outputs/{item.id}_{stem}_spaceframe.mp4"
                    storage.put_bytes(mp4_key, enc_float.master_bytes, content_type="video/mp4")
                    item.output_mp4_key = mp4_key
                    meta_payload["video_quality_meta"] = _serialize_video_meta(
                        enc_float.master_probe,
                        quality=enc_float.spec.quality,
                        ssim_vs_master=enc_float.ssim_vs_master,
                        loop_diff_mae=enc_float.loop_diff_mae,
                    )

                if meta_payload:
                    item.campaign_metadata_json = json.dumps(meta_payload)

        item.ssim_score = ssim_score
        item.logo_integrity_warning = logo_warning
        item.processing_ms = int(round((time.perf_counter() - started) * 1000))
        item.status = "completed"
        item.progress = 100
        db.commit()

    except (ProviderNotConfiguredError, ProviderRequestError, ValueError, RuntimeError) as exc:
        logger.exception("Processing failed for job=%s item=%s: %s", job.id, item.id, exc)
        item.status = "failed"
        item.progress = 0
        item.error_message = str(exc)
        item.processing_ms = int(round((time.perf_counter() - started) * 1000))
        db.commit()
    except Exception as exc:
        logger.exception("Unexpected error processing job=%s item=%s: %s", job.id, item.id, exc)
        item.status = "failed"
        item.progress = 0
        item.error_message = f"Unexpected processing error: {exc}"
        item.processing_ms = int(round((time.perf_counter() - started) * 1000))
        db.commit()
    finally:
        recalculate_job_status(db, job.id)


def build_job_zip_bytes(db: Session, storage: StorageBackend, job_id: str) -> bytes:
    """Create a ZIP archive containing all completed SpaceFrame outputs for a job."""
    job = get_job_or_404(db, job_id)
    completed_items = [item for item in job.items if item.status == "completed" and item.output_png_key]
    if not completed_items:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No completed outputs are available to download for this job.",
        )

    buf = io.BytesIO()
    used_names: set[str] = set()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, item in enumerate(completed_items, start=1):
            stem = Path(item.sanitized_filename).stem
            base_name = f"{idx:02d}_{stem}_spaceframe"
            if base_name in used_names:
                base_name = f"{base_name}_{item.id[:6]}"
            used_names.add(base_name)

            if item.output_png_key and storage.exists(item.output_png_key):
                zf.writestr(f"{base_name}.png", storage.get_bytes(item.output_png_key))
            if item.output_mp4_key and storage.exists(item.output_mp4_key):
                zf.writestr(f"{base_name}.mp4", storage.get_bytes(item.output_mp4_key))

            cmeta = _parse_campaign_meta(item)
            if cmeta:
                for tile_entry in cmeta.get("tiles", []):
                    t_png = tile_entry.get("png_key")
                    t_mp4 = tile_entry.get("mp4_key")
                    lbl = tile_entry["label"]
                    if t_png and storage.exists(t_png):
                        zf.writestr(f"{base_name}_tiles/{lbl}.png", storage.get_bytes(t_png))
                    if t_mp4 and storage.exists(t_mp4):
                        zf.writestr(f"{base_name}_tiles/{lbl}.mp4", storage.get_bytes(t_mp4))
                bezel_k = cmeta.get("bezel_preview_key")
                if bezel_k and storage.exists(bezel_k):
                    zf.writestr(f"{base_name}_bezel_preview.png", storage.get_bytes(bezel_k))
                mockup_k = cmeta.get("mockup_key")
                if mockup_k and storage.exists(mockup_k):
                    zf.writestr(f"{base_name}_mockup_preview.png", storage.get_bytes(mockup_k))
                for extra_key, extra_suffix in [
                    ("webm_key", ".webm"),
                    ("alpha_mov_key", "_transparent.mov"),
                    ("spritesheet_png_key", "_spritesheet.png"),
                    ("spritesheet_json_key", "_spritesheet.json"),
                    ("viewer_html_key", "_viewer.html"),
                    ("glb_key", "_model.glb"),
                ]:
                    ek = cmeta.get(extra_key)
                    if ek and storage.exists(ek):
                        zf.writestr(f"{base_name}{extra_suffix}", storage.get_bytes(ek))

    return buf.getvalue()

