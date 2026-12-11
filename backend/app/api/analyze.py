"""Color analysis and product-aware palette suggestion endpoint."""

import io
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, UploadFile
from PIL import Image, ImageOps

from app.api.deps import enforce_rate_limit, get_settings_dep
from app.core.config import Settings
from app.core.security import validate_image_upload
from app.pipeline.cutout import extract_product_cutout
from app.pipeline.palette import select_palette_for_product
from app.schemas.palette import BackgroundConfig, ColorAnalyzeResponse, PaletteStrategy

router = APIRouter(prefix="/analyze", tags=["analyze"])


@router.post("/color", response_model=ColorAnalyzeResponse)
def analyze_product_color(
    file: Annotated[UploadFile, File(description="Product photo or background image (JPG/PNG/WEBP)")],
    category: Annotated[str, Form()] = "general",
    custom_accent: Annotated[str | None, Form()] = None,
    strategy: Annotated[PaletteStrategy, Form()] = "auto",
    is_background: Annotated[bool, Form()] = False,
    _: None = Depends(enforce_rate_limit),
    app_settings: Settings = Depends(get_settings_dep),
) -> ColorAnalyzeResponse:
    """Extract LAB k-means colors from a product cutout (or full image when is_background=True)."""
    raw = file.file.read(app_settings.max_file_size_bytes + 1)
    validate_image_upload(
        data=raw,
        filename=file.filename,
        content_type=file.content_type,
        max_size_bytes=app_settings.max_file_size_bytes,
    )
    if is_background:
        with Image.open(io.BytesIO(raw)) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGBA")
            rgb.thumbnail((512, 512), Image.Resampling.LANCZOS)
            cutout = rgb
    else:
        cutout = extract_product_cutout(raw, model_name=app_settings.rembg_model)
    clean_accent = custom_accent.strip() if custom_accent and custom_accent.strip() else None
    analysis, selected, suggestions = select_palette_for_product(
        cutout,
        BackgroundConfig(
            mode="auto" if strategy == "auto" else "strategy",
            strategy=strategy,
            category=category,
            custom_accent=clean_accent,
        ),
    )

    return ColorAnalyzeResponse(
        analysis=analysis,
        recommended_strategy=selected.strategy,
        selected_palette=selected,
        suggestions=suggestions,
    )
