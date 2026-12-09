"""Deterministic Hybrid SpaceFrame compositor.

Places the untouched product cutout inside the procedural 3D shadow-box niche
with perspective-correct floating height, soft elliptical contact shadow,
subtle floor reflection, ceiling light glow, and optional caption typography.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.pipeline.effects import render_procedural_effect
from app.pipeline.palette import apply_product_rim_light, select_palette_for_product
from app.schemas.job import RenderSettings
from app.schemas.palette import BackgroundConfig, PaletteSuggestion
from app.templates.generator import (
    GeneratedTemplate,
    build_spaceframe_template_with_backdrop,
    generate_template,
)
from app.templates.specs import hex_to_rgb


@dataclass(frozen=True)
class PlacementPlan:
    """Exact coordinates and size for placing a product cutout in the niche."""

    x: int
    y: int
    width: int
    height: int
    shadow_cx: int
    shadow_cy: int
    shadow_rx: int
    shadow_ry: int


def compute_placement(
    cutout_size: tuple[int, int],
    template: GeneratedTemplate,
    product_scale: float,
    has_caption: bool = False,
) -> PlacementPlan:
    """Calculate consistent center placement and floating floor-shadow geometry."""
    cw, ch = cutout_size
    geom = template.geometry
    bx0, by0, bx1, by1 = geom.back_box
    ox0, oy0, ox1, oy1 = geom.outer_box
    back_w = geom.back_width
    back_h = geom.back_height
    outer_w = geom.aperture_width
    outer_h = geom.aperture_height

    # Keep placement strictly inside the inner box walls (back_box) so product never overlaps side walls in X.
    cover_t = max(0.0, min(1.0, (product_scale - 0.80) / 0.20))
    ref_x0, ref_y0, ref_x1, ref_y1 = bx0, by0, bx1, by1
    ref_w = max(1, ref_x1 - ref_x0)
    ref_h = max(1, ref_y1 - ref_y0)

    # Reserve top headroom if a caption sits above the product
    caption_offset = int(round(ref_h * 0.08)) if has_caption else 0
    usable_h = ref_h - caption_offset

    # Responsive scale across 35%..100%: default ~72% fills recessed niche cleanly; 100% covers full box opening
    eff_h_frac = min(0.98, max(0.35, product_scale * (1.14 if product_scale <= 0.80 else 0.98)))
    eff_w_frac = min(0.98, max(0.45, max(0.78 if product_scale <= 0.80 else 0.98, product_scale * 1.12)))
    target_h = usable_h * eff_h_frac
    max_w = ref_w * eff_w_frac
    scale = min(target_h / max(1, ch), max_w / max(1, cw))

    placed_w = max(1, int(round(cw * scale)))
    placed_h = max(1, int(round(ch * scale)))

    # Horizontally centered inside target box; subtle breathing room at low/mid scale, flush at 100%
    px = ref_x0 + (ref_w - placed_w) // 2
    margin_frac = 0.065 * (1.0 - cover_t) + 0.01 * cover_t
    bottom_clearance = int(round(ref_h * margin_frac))
    available_top = ref_y0 + caption_offset + int(round(usable_h * (0.05 * (1.0 - cover_t) + 0.01 * cover_t)))
    available_bottom = ref_y1 - bottom_clearance
    py = available_top + max(0, (available_bottom - available_top - placed_h) // 2)

    # Elliptical floating shadow directly centered under the product on the niche floor
    shadow_cx = px + placed_w // 2
    shadow_cy = geom.floor_center_y
    shadow_rx = max(16, int(round(placed_w * 0.44)))
    shadow_ry = max(6, int(round((geom.outer_box[3] - by1) * 0.16)))

    return PlacementPlan(
        x=px,
        y=py,
        width=placed_w,
        height=placed_h,
        shadow_cx=shadow_cx,
        shadow_cy=shadow_cy,
        shadow_rx=shadow_rx,
        shadow_ry=shadow_ry,
    )


def _load_caption_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size_px)
        except OSError:
            continue
    return ImageFont.load_default()


def _apply_floor_shadow(
    canvas_rgb: np.ndarray,
    plan: PlacementPlan,
    shadow_strength: float,
    geom_outer: tuple[int, int, int, int],
    back_bottom_y: int,
    mask_downsample: int = 1,
) -> np.ndarray:
    """Render soft two-stage Gaussian elliptical floating shadow on the niche floor."""
    if shadow_strength <= 0.0:
        return canvas_rgb

    h, w, _ = canvas_rgb.shape
    ox0, _, ox1, oy1 = geom_outer

    y0, y1, _ = slice(back_bottom_y - 4, oy1).indices(h)
    x0, x1, _ = slice(ox0, ox1).indices(w)
    if y1 <= y0 or x1 <= x0:
        return canvas_rgb

    k_wide = max(35, int(round(plan.shadow_rx * 1.15)) | 1)
    k_core = max(21, int(round(plan.shadow_rx * 0.65)) | 1)
    # Include the blur radius around the floor so the cropped result matches a full-canvas blur.
    pad = max(k_wide, k_core) // 2
    lx, ly = max(0, x0 - pad), max(0, y0 - pad)
    rx, ry = min(w, x1 + pad), min(h, y1 + pad)
    center = (
        round((plan.shadow_cx - lx) / mask_downsample), round((plan.shadow_cy - ly) / mask_downsample),
    )
    floor = np.s_[y0 - ly : y1 - ly, x0 - lx : x1 - lx]
    mask_h = (ry - ly + mask_downsample - 1) // mask_downsample
    mask_w = (rx - lx + mask_downsample - 1) // mask_downsample
    darkness = np.zeros((mask_h, mask_w), dtype=np.float32)
    for width_gain, height_gain, kernel, weight in (
        (1.60, 1.25, k_wide, 0.26),
        (1.05, 0.78, k_core, 0.28),
    ):
        mask = np.zeros_like(darkness)
        axes = (int(plan.shadow_rx * width_gain / mask_downsample), int(plan.shadow_ry * height_gain / mask_downsample))
        kernel = max(3, (kernel // mask_downsample) | 1)
        cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
        darkness += weight * cv2.GaussianBlur(mask, (kernel, kernel), 0)

    if mask_downsample > 1:
        darkness = cv2.resize(darkness, (rx - lx, ry - ly), interpolation=cv2.INTER_LINEAR)
    darkness = darkness[floor]
    np.clip(darkness * shadow_strength, 0.0, 0.56, out=darkness)
    out = canvas_rgb.copy()
    out[y0:y1, x0:x1] = canvas_rgb[y0:y1, x0:x1] * (1.0 - darkness[..., None])
    return out


def _apply_floor_reflection(
    canvas_rgb: np.ndarray,
    resized_cutout: Image.Image,
    plan: PlacementPlan,
    shadow_strength: float,
    back_bottom_y: int,
    outer_bottom_y: int,
) -> np.ndarray:
    """Render a subtle soft reflection of the product's base onto the niche floor."""
    if shadow_strength <= 0.05:
        return canvas_rgb

    floor_depth = max(1, outer_bottom_y - back_bottom_y)
    refl_h = min(plan.height, max(16, int(round(floor_depth * 0.55))))
    # Take bottom slice of cutout and flip vertically
    bottom_crop = resized_cutout.crop((0, max(0, plan.height - refl_h), plan.width, plan.height))
    flipped = bottom_crop.transpose(Image.Transpose.FLIP_TOP_BOTTOM)

    arr = np.array(flipped, dtype=np.float32)
    # Soft blur + vertical exponential fade
    blur_k = max(7, (refl_h // 5) | 1)
    arr[..., :3] = cv2.GaussianBlur(arr[..., :3], (blur_k, blur_k), 0)
    fade = np.linspace(1.0, 0.0, refl_h, dtype=np.float32)[:, None] ** 1.8
    refl_alpha = (arr[..., 3] / 255.0) * fade * (0.14 * shadow_strength)

    # Paste onto floor centered under product
    ry0 = max(back_bottom_y, plan.shadow_cy - refl_h // 5)
    ry1 = min(outer_bottom_y - 2, ry0 + refl_h)
    rx0 = max(0, plan.x)
    rx1 = min(canvas_rgb.shape[1], plan.x + plan.width)
    slice_h = ry1 - ry0
    slice_w = rx1 - rx0
    if slice_h <= 0 or slice_w <= 0:
        return canvas_rgb

    out = canvas_rgb.copy()
    alpha_patch = refl_alpha[:slice_h, :slice_w, None]
    rgb_patch = arr[:slice_h, :slice_w, :3]
    out[ry0:ry1, rx0:rx1] = out[ry0:ry1, rx0:rx1] * (1.0 - alpha_patch) + rgb_patch * alpha_patch
    return out


def _apply_optional_color_grade(cutout: Image.Image, strength: float) -> Image.Image:
    """Optionally apply subtle warm/neutral studio lighting blend (off by default at 0.0)."""
    if strength <= 0.0:
        return cutout
    arr = np.array(cutout, dtype=np.float32)
    # Neutral warm studio daylight tint (255, 250, 242)
    studio_tint = np.array([255.0, 250.0, 242.0], dtype=np.float32)
    # Multiply-like gentle blend scaled by strength
    tinted = arr[..., :3] * (studio_tint / 255.0)
    arr[..., :3] = arr[..., :3] * (1.0 - strength) + tinted * strength
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")


def resolve_hybrid_palette(
    cutout_rgba: Image.Image,
    settings: RenderSettings,
    palette_override: PaletteSuggestion | None = None,
) -> tuple[PaletteSuggestion | None, str | None]:
    """Resolve product-aware palette for Hybrid/AI Niche rendering unless manual solid wall is requested."""
    if palette_override is not None:
        return palette_override, None

    bg_cfg = getattr(settings, "background_config", None)
    if bg_cfg is not None and bg_cfg.mode == "manual" and not bg_cfg.manual_bg_color_1:
        # Explicit solid niche_wall_color mode
        return None, None

    # Legacy explicit non-default wall color without background_config uses solid wall
    if bg_cfg is None and settings.niche_wall_color.upper() != "#F4F5F7":
        return None, None

    analysis, chosen, _ = select_palette_for_product(cutout_rgba, bg_cfg or BackgroundConfig())
    return chosen, analysis.product_color_name


def composite_product_into_spaceframe(
    cutout_rgba: Image.Image,
    settings: RenderSettings,
    caption: str | None = None,
    palette_override: PaletteSuggestion | None = None,
    custom_bg_image: Image.Image | None = None,
) -> tuple[Image.Image, PlacementPlan, Image.Image, PaletteSuggestion | None]:
    """Composite a transparent product cutout into a consistent 3D space-frame template.

    Returns:
        (final_rgb_image, placement_plan, resized_cutout_rgba, resolved_palette)
    """
    resolved_palette, _ = resolve_hybrid_palette(cutout_rgba, settings, palette_override=palette_override)
    bg_cfg = getattr(settings, "background_config", None) or BackgroundConfig()
    eff_custom_bg = custom_bg_image if bg_cfg.custom_bg_mode == "image" else None

    if resolved_palette is not None or eff_custom_bg is not None:
        template = build_spaceframe_template_with_backdrop(
            frame_color=settings.frame_color,
            niche_wall_color=settings.niche_wall_color,
            aspect_ratio=settings.aspect_ratio,
            output_size=settings.output_size,
            bg_color_1=resolved_palette.bg_color_1 if resolved_palette else None,
            bg_color_2=resolved_palette.bg_color_2 if resolved_palette else None,
            accent_color=resolved_palette.accent_color if resolved_palette else bg_cfg.custom_accent,
            glow_intensity=bg_cfg.glow_intensity,
            custom_bg_image=eff_custom_bg,
            custom_bg_tint_strength=bg_cfg.custom_bg_tint_strength,
            uniform_box=bg_cfg.uniform_box,
            inner_box=bg_cfg.inner_box,
        )
    else:
        template = generate_template(
            frame_color=settings.frame_color,
            niche_wall_color=settings.niche_wall_color,
            aspect_ratio=settings.aspect_ratio,
            output_size=settings.output_size,
            uniform_box=bg_cfg.uniform_box,
            inner_box=bg_cfg.inner_box,
        )

    geom = template.geometry
    effective_caption = caption if caption is not None else settings.caption
    plan = compute_placement(
        cutout_size=cutout_rgba.size,
        template=template,
        product_scale=settings.product_scale,
        has_caption=bool(effective_caption),
    )

    resized_cutout = cutout_rgba.convert("RGBA").resize(
        (plan.width, plan.height),
        resample=Image.Resampling.LANCZOS,
    )
    graded_cutout = _apply_optional_color_grade(resized_cutout, settings.color_grade_strength)

    canvas_np = np.array(template.image.copy(), dtype=np.uint8)

    # Optional subtle procedural atmospheric effect strictly inside recessed aperture
    if resolved_palette is not None and bg_cfg.effect_type != "none":
        ox0, oy0, ox1, oy1 = geom.outer_box
        ap_crop = canvas_np[oy0:oy1, ox0:ox1]
        fx_crop = render_procedural_effect(
            canvas_rgb=ap_crop,
            effect_type=bg_cfg.effect_type,
            accent_color=resolved_palette.accent_color,
            glow_intensity=bg_cfg.glow_intensity,
            focus_center=(plan.x + plan.width // 2 - ox0, plan.y + plan.height // 2 - oy0),
        )
        canvas_np[oy0:oy1, ox0:ox1] = fx_crop

    canvas_np = _apply_floor_shadow(
        canvas_np,
        plan=plan,
        shadow_strength=settings.shadow_strength,
        geom_outer=geom.outer_box,
        back_bottom_y=geom.back_box[3],
    )
    if not bg_cfg.uniform_box:
        canvas_np = _apply_floor_reflection(
            canvas_np,
            resized_cutout=graded_cutout,
            plan=plan,
            shadow_strength=settings.shadow_strength,
            back_bottom_y=geom.back_box[3],
            outer_bottom_y=geom.outer_box[3],
        )

        # Subtle accent rim light on outer product silhouette before exact alpha composite
        if resolved_palette is not None and bg_cfg.rim_light_strength > 0.0:
            canvas_np = apply_product_rim_light(
                canvas_np,
                cutout_rgba=graded_cutout,
                px=plan.x,
                py=plan.y,
                accent_hex=resolved_palette.accent_color,
                strength=bg_cfg.rim_light_strength,
            )

    composed = Image.fromarray(canvas_np, mode="RGB").convert("RGBA")

    # Clip product cutout strictly inside the inner box walls (back_box) so it never overlaps side walls in X
    bx0, by0, bx1, by1 = geom.back_box
    cx0 = max(bx0, plan.x)
    cy0 = max(by0, plan.y)
    cx1 = min(bx1, plan.x + plan.width)
    cy1 = min(by1, plan.y + plan.height)
    if cx1 > cx0 and cy1 > cy0:
        clipped_cutout = graded_cutout.crop((cx0 - plan.x, cy0 - plan.y, cx1 - plan.x, cy1 - plan.y))
        composed.alpha_composite(clipped_cutout, dest=(cx0, cy0))

    if effective_caption:
        draw = ImageDraw.Draw(composed)
        font_size = max(20, int(round(geom.back_height * 0.036)))
        font = _load_caption_font(font_size)
        text = effective_caption.upper()
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w = bbox[2] - bbox[0]
        tx = geom.back_box[0] + (geom.back_width - text_w) // 2
        ty = geom.back_box[1] + int(round(geom.back_height * 0.045))
        cap_rgb = hex_to_rgb(resolved_palette.text_color) if resolved_palette else (42, 45, 52)
        draw.text((tx, ty), text, fill=(*cap_rgb, 242), font=font)

    return composed.convert("RGB"), plan, graded_cutout, resolved_palette

