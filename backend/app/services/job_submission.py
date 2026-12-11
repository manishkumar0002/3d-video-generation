"""Validate uploads and persist new rendering jobs."""

import json
import logging
import uuid
from http import HTTPStatus

from fastapi import HTTPException, UploadFile, status
from pydantic import TypeAdapter, ValidationError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.security import validate_image_upload, validate_video_upload
from app.db.models import Job, JobItem, Preset
from app.pipeline.video_keyer import is_video_asset
from app.schemas.campaign import CampaignItemTextOverride
from app.schemas.job import RenderSettings, VideoItemOptions
from app.schemas.rotate import RotateConfig
from app.storage.base import StorageBackend

logger = logging.getLogger(__name__)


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
    except ValueError as exc:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail=f"Invalid render settings JSON: {exc}",
        ) from exc

    max_allowed = 72 if render_settings.mode == "rotate360" else app_settings.max_files_per_batch
    if len(files) > max_allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Maximum {max_allowed} files allowed per batch.",
        )

    if render_settings.preset_id and db.get(Preset, render_settings.preset_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Referenced preset not found.")

    per_item_captions: dict[str, str] = {}
    if captions_raw:
        try:
            parsed = json.loads(captions_raw)
            if isinstance(parsed, dict):
                per_item_captions = {str(k): str(v).strip()[:80] for k, v in parsed.items() if str(v).strip()}
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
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
        except ValueError as exc:
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail=f"Invalid campaign_overrides JSON: {exc}",
            ) from exc

    per_item_video: dict[int, VideoItemOptions] = {}
    if video_options_raw:
        try:
            per_item_video = TypeAdapter(dict[int, VideoItemOptions]).validate_json(video_options_raw)
        except ValidationError as exc:
            raise HTTPException(
                status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                detail=f"Invalid video options: {exc.errors()[0]['msg']}",
            ) from exc
        for index in per_item_video:
            if (
                render_settings.mode not in ("hybrid", "ai_premium")
                or not 0 <= index < len(files)
                or not is_video_asset(files[index].filename, files[index].content_type)
            ):
                raise HTTPException(
                    status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
                    detail=f"Video options at upload index {index} require a Studio video.",
                )

    job_id = str(uuid.uuid4())
    rotate = render_settings.rotate_config or RotateConfig()
    turntable = render_settings.mode == "rotate360" and rotate.source == "turntable"
    can_upload_video = render_settings.mode in ("hybrid", "ai_premium") or (turntable and len(files) == 1)
    storage_keys: list[str] = []
    items: list[JobItem] = []
    turntable_keys: list[str] = []
    # The server assigns storage keys from this request's uploads.
    render_settings.background_config.custom_bg_image_key = None
    try:
        image_limit = app_settings.max_file_size_bytes
        if custom_background is not None:
            raw = await custom_background.read(image_limit + 1)
            if raw:
                name, ext = validate_image_upload(
                    raw, custom_background.filename, custom_background.content_type, image_limit,
                )
                key = f"jobs/{job_id}/inputs/custom_bg_{name}"
                storage_keys.append(key)
                storage.put_bytes(key, raw, content_type=f"image/{'jpeg' if ext == 'jpg' else ext}")
                render_settings.background_config.custom_bg_image_key = key

        for index, upload in enumerate(files):
            video = can_upload_video and is_video_asset(upload.filename, upload.content_type)
            limit = app_settings.max_video_size_mb * 1024 * 1024 if video else image_limit
            raw = await upload.read(limit + 1)
            if video:
                name, ext = validate_video_upload(raw, upload.filename, upload.content_type, limit)
                content_type = f"video/{'quicktime' if ext == 'mov' else ext}"
            else:
                name, ext = validate_image_upload(raw, upload.filename, upload.content_type, limit)
                content_type = f"image/{'jpeg' if ext == 'jpg' else ext}"

            item_id = str(uuid.uuid4())
            prefix = f"{index:03d}" if turntable else item_id
            key = f"jobs/{job_id}/inputs/{prefix}_{name}"
            storage_keys.append(key)
            storage.put_bytes(key, raw, content_type=content_type)

            if turntable:
                turntable_keys.append(key)
                if index == 0:
                    items.append(JobItem(
                        id=item_id, position=0, original_filename=(upload.filename or "turntable")[:255],
                        sanitized_filename=name, input_key=key,
                    ))
                continue

            original_name = upload.filename or ""
            caption = per_item_captions.get(str(index)) or per_item_captions.get(original_name)
            override = per_item_campaign.get(str(index)) or per_item_campaign.get(original_name)
            metadata = {"is_video_input": True} if video else {}
            if index in per_item_video:
                metadata["video_options"] = per_item_video[index].model_dump()
            if override:
                metadata.update(override.model_dump())
            items.append(JobItem(
                id=item_id, position=index, original_filename=(original_name or name)[:255],
                sanitized_filename=name, caption=caption, input_key=key,
                campaign_metadata_json=json.dumps(metadata) if metadata else None,
            ))

        if turntable:
            items[0].campaign_metadata_json = json.dumps({"rotate_input_keys": turntable_keys})
        job = Job(
            id=job_id, status="queued", settings_json=render_settings.model_dump_json(),
            preset_id=render_settings.preset_id, total_items=len(items), items=items,
        )
        db.add(job)
        db.commit()
    except BaseException:
        db.rollback()
        for key in reversed(storage_keys):
            try:
                storage.delete(key)
            except Exception:
                logger.exception("Could not remove an input for rejected job %s", job_id)
        raise
    return job, [item.id for item in items]
