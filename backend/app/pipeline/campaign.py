"""Deterministic Campaign Creative compositor (4-layer pipeline)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from app.core.config import Settings, get_settings
from app.pipeline.effects import render_gradient_vignette_noise, render_procedural_effect
from app.pipeline.typography import (
    TextBlockLayout,
    check_text_seam_safety,
    draw_text_blocks,
    fit_text_blocks,
    is_rtl_text,
    resolve_effective_layout,
)
from app.providers.plate_provider import generate_or_get_cached_ai_plate
from app.schemas.campaign import CampaignConfig
from app.schemas.job import RenderSettings
from app.schemas.theme import CampaignLayout, ThemeDefinition
from app.templates.specs import get_canvas_size, hex_to_rgb


@dataclass(frozen=True)
class CampaignCompositionPlan:
    """Resolved geometry and text layout used for static render and animated MP4 export."""

    canvas_size: tuple[int, int]
    product_box: tuple[int, int, int, int]  # (x, y, w, h)
    focus_center: tuple[int, int]
    text_blocks: list[TextBlockLayout]
    seam_warnings: list[str]
    layout_used: CampaignLayout


def resolve_campaign_canvas_size(settings: RenderSettings, campaign: CampaignConfig) -> tuple[int, int]:
    """Compute master canvas size from video wall configuration or standard aspect/output tier."""
    wall = campaign.video_wall
    if wall.rows > 1 or wall.cols > 1:
        w = wall.cols * wall.screen_width + max(0, wall.cols - 1) * wall.bezel_gap_px
        h = wall.rows * wall.screen_height + max(0, wall.rows - 1) * wall.bezel_gap_px
        return (w, h)
    # Single screen: use explicit screen size if non-default, else aspect_ratio/output_size
    if (wall.screen_width, wall.screen_height) != (1920, 1080) or settings.aspect_ratio == "16:9":
        if settings.output_size == "4K" and wall.screen_width == 1920:
            return get_canvas_size(settings.aspect_ratio, settings.output_size)
        if settings.aspect_ratio == "16:9":
            return (wall.screen_width, wall.screen_height) if settings.output_size == "1080p" else (3840, 2160)
    return get_canvas_size(settings.aspect_ratio, settings.output_size)


def compute_campaign_plan(
    cutout_size: tuple[int, int],
    canvas_size: tuple[int, int],
    theme: ThemeDefinition,
    campaign: CampaignConfig,
    product_scale: float,
    headline: str | None,
    subtext: str | None,
    cta_tag: str | None,
) -> CampaignCompositionPlan:
    """Compute hero product zone and auto-fitted safe-margin text blocks for the chosen layout."""
    w, h = canvas_size
    cw, ch = cutout_size
    margin_x = max(36, int(round(w * 0.065)))
    margin_y = max(36, int(round(h * 0.07)))

    rtl = is_rtl_text(headline) or is_rtl_text(subtext)
    raw_layout = campaign.layout or theme.default_layout
    layout = resolve_effective_layout(raw_layout, rtl=rtl)
    has_text = any(bool(s and s.strip()) for s in (headline, subtext, cta_tag))

    if layout == "text_left_product_right":
        text_box = (margin_x, margin_y, int(round(w * 0.46)), h - margin_y)
        prod_area = (int(round(w * 0.48)), margin_y, w - margin_x, int(round(h * 0.88)))
        align = "right" if rtl else "left"
    elif layout == "product_left_text_right":
        prod_area = (margin_x, margin_y, int(round(w * 0.52)), int(round(h * 0.88)))
        text_box = (int(round(w * 0.54)), margin_y, w - margin_x, h - margin_y)
        align = "right" if rtl else "left"
    elif layout == "bottom_text":
        text_h = int(round(h * 0.28)) if has_text else 0
        prod_area = (margin_x, margin_y, w - margin_x, h - margin_y - text_h)
        text_box = (margin_x, h - margin_y - text_h + 12, w - margin_x, h - margin_y)
        align = "center"
    else:  # center_hero
        top_text_h = int(round(h * 0.24)) if has_text else 0
        text_box = (margin_x, margin_y, w - margin_x, margin_y + top_text_h)
        prod_area = (margin_x, margin_y + top_text_h + 8, w - margin_x, int(round(h * 0.90)))
        align = "center"

    # Avoid putting text over horizontal/vertical seams on 2x2 / 3x3 walls by nudging text_box if safe
    wall = campaign.video_wall
    if (wall.rows > 1 or wall.cols > 1) and layout in ("text_left_product_right", "product_left_text_right"):
        # Constrain text_box inside first (or last) column tile when 2+ columns exist
        col0_end = wall.screen_width - max(24, int(round(w * 0.025)))
        if layout == "text_left_product_right" and text_box[2] > col0_end:
            text_box = (text_box[0], text_box[1], max(text_box[0] + 120, col0_end), text_box[3])
        if wall.rows >= 2:
            row0_end = wall.screen_height - max(24, int(round(h * 0.025)))
            if row0_end - text_box[1] >= int(round(h * 0.28)):
                text_box = (text_box[0], text_box[1], text_box[2], row0_end)

    pw_avail = max(40, prod_area[2] - prod_area[0])
    ph_avail = max(40, prod_area[3] - prod_area[1])
    target_h = ph_avail * min(0.92, product_scale * 1.15)
    scale = min(target_h / max(1, ch), (pw_avail * 0.88) / max(1, cw))
    pw = max(1, int(round(cw * scale)))
    ph = max(1, int(round(ch * scale)))

    px = prod_area[0] + (pw_avail - pw) // 2
    py = prod_area[1] + (ph_avail - ph) // 2

    blocks = fit_text_blocks(
        canvas_size=canvas_size,
        text_region=text_box,
        theme=theme,
        headline=headline,
        subtext=subtext,
        cta_tag=cta_tag,
        uppercase_headline=campaign.uppercase_headline,
        align=align,
    )
    seam_warnings = check_text_seam_safety(blocks, campaign.video_wall)

    return CampaignCompositionPlan(
        canvas_size=canvas_size,
        product_box=(px, py, pw, ph),
        focus_center=(px + pw // 2, py + ph // 2),
        text_blocks=blocks,
        seam_warnings=seam_warnings,
        layout_used=layout,
    )


def build_campaign_background_plate(
    canvas_size: tuple[int, int],
    theme: ThemeDefinition,
    campaign: CampaignConfig,
    focus_center: tuple[int, int],
    phase: float = 0.0,
    app_settings: Settings | None = None,
) -> np.ndarray:
    """Render Layer 1 + Layer 2 background plate (procedural or cached AI plate)."""
    w, h = canvas_size
    if campaign.use_ai_plate:
        cfg = app_settings or get_settings()
        plate = generate_or_get_cached_ai_plate(
            theme=theme,
            width=w,
            height=h,
            seed=campaign.plate_seed,
            provider_name=campaign.ai_plate_provider,
            settings=cfg,
        )
        return np.array(plate, dtype=np.uint8)

    layer1 = render_gradient_vignette_noise(
        width=w,
        height=h,
        gradient_colors=theme.gradient_colors,
        seed=campaign.plate_seed,
    )
    return render_procedural_effect(
        canvas_rgb=layer1,
        effect_type=theme.effect_type,
        accent_color=theme.accent_color,
        glow_intensity=theme.glow_intensity,
        focus_center=focus_center,
        phase=phase,
        seed=campaign.plate_seed,
    )


def composite_product_layer(
    bg_rgb: np.ndarray,
    resized_cutout: Image.Image,
    px: int,
    py: int,
    theme: ThemeDefinition,
    shadow_strength: float,
    color_grade_strength: float,
) -> Image.Image:
    """Layer 3: shadow, subtle floor reflection, outer accent rim light, and untouched product pixels."""
    h, w, _ = bg_rgb.shape
    pw, ph = resized_cutout.size
    canvas = bg_rgb.astype(np.float32)

    # 1. Soft elliptical hero shadow below product
    if shadow_strength > 0.0:
        sh_cx = px + pw // 2
        sh_cy = min(h - 10, py + ph + max(12, int(round(ph * 0.04))))
        sh_rx = max(18, int(round(pw * 0.45)))
        sh_ry = max(8, int(round(ph * 0.055)))

        sh_mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(sh_mask, (sh_cx, sh_cy), (sh_rx, sh_ry), 0, 0, 360, 1.0, -1)
        k_sh = max(21, int(round(sh_rx * 0.7)) | 1)
        sh_mask = cv2.GaussianBlur(sh_mask, (k_sh, k_sh), 0)
        darkness = np.clip(sh_mask * (0.48 * shadow_strength), 0.0, 0.72)[..., None]
        canvas = canvas * (1.0 - darkness)

    # 2. Subtle floor reflection beneath hero product
    if shadow_strength > 0.05:
        refl_h = min(ph, max(16, int(round(ph * 0.16))))
        bottom_slice = resized_cutout.crop((0, max(0, ph - refl_h), pw, ph)).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )
        r_arr = np.array(bottom_slice, dtype=np.float32)
        rk = max(7, (refl_h // 4) | 1)
        r_arr[..., :3] = cv2.GaussianBlur(r_arr[..., :3], (rk, rk), 0)
        fade = np.linspace(1.0, 0.0, refl_h, dtype=np.float32)[:, None] ** 1.9
        r_alpha = (r_arr[..., 3] / 255.0) * fade * (0.14 * shadow_strength)

        ry0 = min(h - 1, py + ph + 4)
        ry1 = min(h, ry0 + refl_h)
        rx0 = max(0, px)
        rx1 = min(w, px + pw)
        if ry1 > ry0 and rx1 > rx0:
            sh_s, sw_s = ry1 - ry0, rx1 - rx0
            a_p = r_alpha[:sh_s, :sw_s, None]
            canvas[ry0:ry1, rx0:rx1] = canvas[ry0:ry1, rx0:rx1] * (1.0 - a_p) + r_arr[:sh_s, :sw_s, :3] * a_p

    # 3. Accent rim light strictly around silhouette edge (never overwrites opaque interior pixels)
    if theme.glow_intensity > 0.05:
        cut_alpha = np.array(resized_cutout, dtype=np.uint8)[..., 3].astype(np.float32) / 255.0
        rim_pad = max(16, int(round(min(pw, ph) * 0.06)))
        padded_a = cv2.copyMakeBorder(cut_alpha, rim_pad, rim_pad, rim_pad, rim_pad, cv2.BORDER_CONSTANT, value=0.0)
        rk_glow = max(15, (rim_pad * 2 - 1) | 1)
        outer_halo = cv2.GaussianBlur(padded_a, (rk_glow, rk_glow), 0)
        accent_rgb = np.array(hex_to_rgb(theme.accent_color), dtype=np.float32)

        dx0, dy0 = px - rim_pad, py - rim_pad
        dx1, dy1 = dx0 + padded_a.shape[1], dy0 + padded_a.shape[0]
        cx0, cy0 = max(0, dx0), max(0, dy0)
        cx1, cy1 = min(w, dx1), min(h, dy1)
        if cx1 > cx0 and cy1 > cy0:
            sx0, sy0 = cx0 - dx0, cy0 - dy0
            sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
            halo_patch = outer_halo[sy0:sy1, sx0:sx1, None] * (0.45 * theme.glow_intensity)
            canvas[cy0:cy1, cx0:cx1] = np.clip(
                canvas[cy0:cy1, cx0:cx1] + halo_patch * accent_rgb[None, None, :],
                0,
                255,
            )

    out_img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")

    # Optional gentle ambient color grade (default 0.0 keeps product pixels 100% identical)
    product_layer = resized_cutout
    if color_grade_strength > 0.0:
        arr = np.array(resized_cutout, dtype=np.float32)
        tint = np.array(hex_to_rgb(theme.accent_color), dtype=np.float32)
        tinted = arr[..., :3] * 0.75 + tint[None, None, :] * 0.25
        arr[..., :3] = arr[..., :3] * (1.0 - color_grade_strength) + tinted * color_grade_strength
        product_layer = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")

    out_img.alpha_composite(product_layer, dest=(px, py))
    return out_img.convert("RGB")


def render_campaign_creative(
    cutout_rgba: Image.Image,
    theme: ThemeDefinition,
    settings: RenderSettings,
    campaign: CampaignConfig,
    headline: str | None = None,
    subtext: str | None = None,
    cta_tag: str | None = None,
    app_settings: Settings | None = None,
) -> tuple[Image.Image, CampaignCompositionPlan, Image.Image]:
    """Render complete 4-layer Campaign Creative master canvas."""
    eff_head = headline if headline is not None else campaign.headline
    eff_sub = subtext if subtext is not None else campaign.subtext
    eff_cta = cta_tag if cta_tag is not None else campaign.cta_tag

    canvas_size = resolve_campaign_canvas_size(settings, campaign)
    plan = compute_campaign_plan(
        cutout_size=cutout_rgba.size,
        canvas_size=canvas_size,
        theme=theme,
        campaign=campaign,
        product_scale=settings.product_scale,
        headline=eff_head,
        subtext=eff_sub,
        cta_tag=eff_cta,
    )

    px, py, pw, ph = plan.product_box
    resized_cutout = cutout_rgba.convert("RGBA").resize((pw, ph), Image.Resampling.LANCZOS)

    bg_rgb = build_campaign_background_plate(
        canvas_size=canvas_size,
        theme=theme,
        campaign=campaign,
        focus_center=plan.focus_center,
        phase=0.0,
        app_settings=app_settings,
    )
    with_product = composite_product_layer(
        bg_rgb=bg_rgb,
        resized_cutout=resized_cutout,
        px=px,
        py=py,
        theme=theme,
        shadow_strength=settings.shadow_strength,
        color_grade_strength=settings.color_grade_strength,
    )
    final_rgb = draw_text_blocks(with_product, plan.text_blocks, theme=theme, opacity=1.0, y_offset=0)
    return final_rgb, plan, resized_cutout

