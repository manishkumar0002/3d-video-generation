"""Theme loading, Pydantic validation of /themes JSON files, and custom theme persistence."""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path

from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.models import ThemeRecord
from app.schemas.theme import ThemeCreateRequest, ThemeDefinition

logger = logging.getLogger(__name__)

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


def _slugify(name: str) -> str:
    slug = _SLUG_RE.sub("-", name.strip().lower()).strip("-_")
    return slug[:72] or "custom-theme"


@lru_cache(maxsize=4)
def load_system_themes(themes_dir_str: str) -> tuple[ThemeDefinition, ...]:
    """Load and validate shipped JSON themes from the configured /themes directory."""
    themes_dir = Path(themes_dir_str)
    if not themes_dir.is_dir():
        logger.warning("Themes directory does not exist: %s", themes_dir)
        return ()

    loaded: list[ThemeDefinition] = []
    for path in sorted(themes_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw.setdefault("is_system", True)
            theme = ThemeDefinition.model_validate(raw)
            loaded.append(theme)
        except Exception as exc:
            logger.error("Failed to validate theme JSON %s: %s", path.name, exc)
            raise
    return tuple(loaded)


def list_themes(db: Session, settings: Settings | None = None) -> list[ThemeDefinition]:
    """Return all shipped /themes presets followed by user-created custom themes."""
    cfg = settings or get_settings()
    system_themes = list(load_system_themes(str(cfg.resolved_themes_dir)))
    custom_rows = db.scalars(select(ThemeRecord).order_by(ThemeRecord.created_at.asc())).all()
    custom_themes = [ThemeDefinition.model_validate_json(row.theme_json) for row in custom_rows]
    return system_themes + custom_themes


def get_theme_by_id(
    db: Session,
    theme_id: str,
    settings: Settings | None = None,
) -> ThemeDefinition:
    """Resolve a theme by ID from shipped JSON files or custom DB records."""
    for theme in list_themes(db, settings=settings):
        if theme.id == theme_id:
            return theme
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Theme '{theme_id}' not found.")


def create_or_update_custom_theme(
    db: Session,
    payload: ThemeCreateRequest,
    settings: Settings | None = None,
) -> ThemeDefinition:
    """Create or update a user-edited/duplicated theme (system themes cannot be overwritten)."""
    cfg = settings or get_settings()
    system_ids = {t.id for t in load_system_themes(str(cfg.resolved_themes_dir))}

    candidate_id = _slugify(payload.id or payload.name)
    if candidate_id in system_ids:
        # Auto-derive a unique custom copy ID when duplicating/editing a system preset
        candidate_id = f"{candidate_id}-custom"

    existing = db.get(ThemeRecord, candidate_id)
    name_conflict = db.scalar(
        select(ThemeRecord).where(ThemeRecord.name == payload.name.strip(), ThemeRecord.id != candidate_id)
    )
    if name_conflict is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A theme named '{payload.name.strip()}' already exists.",
        )

    theme = ThemeDefinition(
        id=candidate_id,
        name=payload.name.strip(),
        category=payload.category.strip(),
        gradient_colors=payload.gradient_colors,
        accent_color=payload.accent_color,
        text_color=payload.text_color,
        subtext_color=payload.subtext_color,
        cta_bg_color=payload.cta_bg_color,
        cta_text_color=payload.cta_text_color,
        font_family=payload.font_family,
        font_weight=payload.font_weight,
        effect_type=payload.effect_type,
        glow_intensity=payload.glow_intensity,
        default_layout=payload.default_layout,
        is_system=False,
    )

    if existing is not None:
        existing.name = theme.name
        existing.theme_json = theme.model_dump_json()
    else:
        db.add(
            ThemeRecord(
                id=theme.id,
                name=theme.name,
                is_system=False,
                theme_json=theme.model_dump_json(),
            )
        )
    db.commit()
    return theme

