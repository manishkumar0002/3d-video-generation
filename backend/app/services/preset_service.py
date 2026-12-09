"""Preset management service with seeded system presets for cross-session consistency."""

import json
import uuid

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Preset
from app.schemas.job import RenderSettings
from app.schemas.preset import PresetCreate, PresetResponse

DEFAULT_PRESETS: list[tuple[str, str, RenderSettings]] = [
    (
        "Gold Portrait Signage (9:16)",
        "Classic brushed-gold space frame with warm white niche for vertical Android displays.",
        RenderSettings(
            mode="hybrid",
            frame_color="gold",
            niche_wall_color="#F4F5F7",
            aspect_ratio="9:16",
            output_size="1080p",
            shadow_strength=0.70,
            product_scale=0.62,
        ),
    ),
    (
        "Matte Black Gallery (4:5)",
        "High-contrast matte black frame suited for luxury fashion and footwear.",
        RenderSettings(
            mode="hybrid",
            frame_color="black",
            niche_wall_color="#F7F7F8",
            aspect_ratio="4:5",
            output_size="1080p",
            shadow_strength=0.70,
            product_scale=0.62,
        ),
    ),
    (
        "Silver Widescreen Kiosk (16:9)",
        "Brushed silver aluminum frame for horizontal retail displays.",
        RenderSettings(
            mode="hybrid",
            frame_color="silver",
            niche_wall_color="#F2F4F8",
            aspect_ratio="16:9",
            output_size="1080p",
            shadow_strength=0.70,
            product_scale=0.62,
        ),
    ),
    (
        "Warm Wood Square (1:1)",
        "Natural timber shadow-box frame for social catalogs and square signage.",
        RenderSettings(
            mode="hybrid",
            frame_color="wood",
            niche_wall_color="#FAF8F5",
            aspect_ratio="1:1",
            output_size="1080p",
            shadow_strength=0.70,
            product_scale=0.62,
        ),
    ),
]


def _to_response(preset: Preset) -> PresetResponse:
    return PresetResponse(
        id=preset.id,
        name=preset.name,
        description=preset.description,
        is_system=preset.is_system,
        settings=RenderSettings.model_validate_json(preset.settings_json),
        created_at=preset.created_at,
    )


def seed_default_presets(db: Session) -> None:
    """Ensure built-in studio presets exist without duplicating them."""
    existing_names = set(db.scalars(select(Preset.name)).all())
    added = False
    for name, description, settings in DEFAULT_PRESETS:
        if name not in existing_names:
            db.add(
                Preset(
                    id=str(uuid.uuid4()),
                    name=name,
                    description=description,
                    is_system=True,
                    settings_json=settings.model_dump_json(),
                )
            )
            added = True
    if added:
        db.commit()


def list_presets(db: Session) -> list[PresetResponse]:
    presets = db.scalars(select(Preset).order_by(Preset.is_system.desc(), Preset.created_at.asc())).all()
    return [_to_response(p) for p in presets]


def create_preset(db: Session, payload: PresetCreate) -> PresetResponse:
    existing = db.scalar(select(Preset).where(Preset.name == payload.name.strip()))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A preset named '{payload.name.strip()}' already exists.",
        )

    preset = Preset(
        id=str(uuid.uuid4()),
        name=payload.name.strip(),
        description=payload.description.strip() if payload.description else None,
        is_system=False,
        settings_json=json.dumps(payload.settings.model_dump()),
    )
    db.add(preset)
    db.commit()
    db.refresh(preset)
    return _to_response(preset)


def delete_preset(db: Session, preset_id: str) -> None:
    preset = db.get(Preset, preset_id)
    if preset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Preset not found.")
    if preset.is_system:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="System presets cannot be deleted.",
        )
    db.delete(preset)
    db.commit()

