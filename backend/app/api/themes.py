"""Campaign Creative theme listing, creation/duplication, and auto-suggestion endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.api.deps import enforce_rate_limit, get_db, get_settings_dep
from app.core.config import Settings
from app.core.security import validate_image_upload
from app.pipeline.colors import extract_dominant_colors, rank_themes_by_color
from app.pipeline.cutout import extract_product_cutout
from app.schemas.theme import ThemeCreateRequest, ThemeDefinition, ThemeSuggestResponse
from app.services.theme_service import create_or_update_custom_theme, list_themes

router = APIRouter(prefix="/themes", tags=["themes"])


@router.get("", response_model=list[ThemeDefinition])
def get_themes(
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_settings_dep),
) -> list[ThemeDefinition]:
    """List all 10 built-in /themes presets and any custom duplicated/edited themes."""
    return list_themes(db, settings=app_settings)


@router.post("", response_model=ThemeDefinition, status_code=201)
def post_theme(
    payload: ThemeCreateRequest,
    _: None = Depends(enforce_rate_limit),
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_settings_dep),
) -> ThemeDefinition:
    """Create, duplicate, or update a custom Campaign Creative theme."""
    return create_or_update_custom_theme(db, payload, settings=app_settings)


@router.post("/suggest", response_model=ThemeSuggestResponse)
def suggest_themes_for_product(
    file: Annotated[UploadFile, File(description="Product photo to analyze dominant color")],
    db: Session = Depends(get_db),
    app_settings: Settings = Depends(get_settings_dep),
) -> ThemeSuggestResponse:
    """Extract product dominant color via k-means and rank Campaign themes by hue similarity."""
    raw = file.file.read(app_settings.max_file_size_bytes + 1)
    validate_image_upload(
        data=raw,
        filename=file.filename,
        content_type=file.content_type,
        max_size_bytes=app_settings.max_file_size_bytes,
    )
    cutout = extract_product_cutout(raw, model_name=app_settings.rembg_model)
    dominant, palette = extract_dominant_colors(cutout)
    themes = list_themes(db, settings=app_settings)
    ranked = rank_themes_by_color(dominant, themes)
    return ThemeSuggestResponse(
        dominant_color=dominant,
        palette_colors=palette,
        suggestions=ranked,
    )

