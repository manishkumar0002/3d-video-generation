"""Animated seamless Campaign Creative MP4 exporter (native resolution master + per-tile MP4s)."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator

import numpy as np
from PIL import Image

from app.pipeline.campaign import CampaignCompositionPlan
from app.pipeline.effects import render_gradient_vignette_noise, render_procedural_effect
from app.pipeline.typography import TextBlockLayout, render_text_block_sprite_2x
from app.pipeline.video_core import (
    EncodedVideoResult,
    composite_subpixel_premul_sprite,
    prepare_premultiplied_supersampled_sprite,
    resolve_encode_spec,
    stream_encode_video_and_tiles,
)
from app.pipeline.videowall import compute_tile_rects
from app.schemas.campaign import CampaignConfig
from app.schemas.job import RenderSettings
from app.schemas.theme import ThemeDefinition
from app.templates.specs import hex_to_rgb

logger = logging.getLogger(__name__)


def _apply_shadow_reflection_and_rim_f32(
    canvas_f32: np.ndarray,
    pw: int,
    ph: int,
    px: int,
    py: int,
    theme: ThemeDefinition,
    shadow_strength: float,
    cutout_1x_rgba: Image.Image,
) -> np.ndarray:
    """Apply soft floor shadow, floor reflection, and outer silhouette accent rim on float32 canvas."""
    import cv2

    h, w = canvas_f32.shape[:2]
    if shadow_strength > 0.0:
        sh_cx = px + pw // 2
        sh_cy = min(h - 10, py + ph + max(12, int(round(ph * 0.04))))
        sh_rx = max(18, int(round(pw * 0.45)))
        sh_ry = max(8, int(round(ph * 0.055)))
        sh_mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(sh_mask, (sh_cx, sh_cy), (sh_rx, sh_ry), 0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
        k_sh = max(21, int(round(sh_rx * 0.7)) | 1)
        sh_mask = cv2.GaussianBlur(sh_mask, (k_sh, k_sh), 0)
        canvas_f32 *= (1.0 - np.clip(sh_mask * (0.48 * shadow_strength), 0.0, 0.72)[..., None])

    if shadow_strength > 0.05:
        refl_h = min(ph, max(16, int(round(ph * 0.16))))
        bottom_slice = cutout_1x_rgba.crop((0, max(0, ph - refl_h), pw, ph)).transpose(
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
            canvas_f32[ry0:ry1, rx0:rx1] = canvas_f32[ry0:ry1, rx0:rx1] * (1.0 - a_p) + r_arr[:sh_s, :sw_s, :3] * a_p

    if theme.glow_intensity > 0.05:
        cut_alpha = np.array(cutout_1x_rgba, dtype=np.uint8)[..., 3].astype(np.float32) / 255.0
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
            canvas_f32[cy0:cy1, cx0:cx1] = np.clip(
                canvas_f32[cy0:cy1, cx0:cx1] + halo_patch * accent_rgb[None, None, :],
                0.0,
                255.0,
            )
    return canvas_f32


def export_campaign_mp4s_detailed(
    cutout_rgba: Image.Image,
    theme: ThemeDefinition,
    settings: RenderSettings,
    campaign: CampaignConfig,
    plan: CampaignCompositionPlan,
    static_ai_plate: np.ndarray | None = None,
    duration_seconds: float = 10.0,
    fps: int = 30,
    progress_cb: Callable[[str, int], None] | None = None,
) -> EncodedVideoResult:
    """Render native-resolution animated Campaign MP4 (master + identical bezel-compensated tile MP4s)."""
    full_w, full_h = plan.canvas_size
    wall = campaign.video_wall
    is_multi_tile = wall.rows > 1 or wall.cols > 1

    # Honor native master resolution (even 2x2 wall 3864x2184 or 4K) unless preview preset is chosen
    spec = resolve_encode_spec(
        requested_width=full_w,
        requested_height=full_h,
        quality=settings.video_quality,
        fps=fps,
        duration_s=duration_seconds,
        compatibility_mode=settings.video_compatibility_mode,
    )
    vw, vh = spec.width, spec.height
    sx_ratio = vw / float(full_w)
    sy_ratio = vh / float(full_h)

    px0, py0, pw0, ph0 = plan.product_box
    px = int(round(px0 * sx_ratio))
    py = int(round(py0 * sy_ratio))
    pw = max(2, int(round(pw0 * sx_ratio)))
    ph = max(2, int(round(ph0 * sy_ratio)))
    fcx = int(round(plan.focus_center[0] * sx_ratio))
    fcy = int(round(plan.focus_center[1] * sy_ratio))

    cutout_1x = cutout_rgba.convert("RGBA").resize((pw, ph), Image.Resampling.LANCZOS)
    if settings.color_grade_strength > 0.0:
        arr = np.array(cutout_1x, dtype=np.float32)
        tint = np.array(hex_to_rgb(theme.accent_color), dtype=np.float32)
        tinted = arr[..., :3] * 0.75 + tint[None, None, :] * 0.25
        arr[..., :3] = arr[..., :3] * (1.0 - settings.color_grade_strength) + tinted * settings.color_grade_strength
        cutout_1x = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA")

    sprite_2x = prepare_premultiplied_supersampled_sprite(cutout_1x, target_w=pw, target_h=ph)

    # Pre-scale & pre-rasterize text blocks ONCE at 2x supersampling
    text_sprites: list[tuple[np.ndarray, float, float]] = []
    for blk in plan.text_blocks:
        bx0, by0, bx1, by1 = blk.box
        scaled_blk = TextBlockLayout(
            kind=blk.kind,
            lines=blk.lines,
            font_path=blk.font_path,
            font_size=max(10, int(round(blk.font_size * sx_ratio))),
            weight=blk.weight,
            box=(
                int(round(bx0 * sx_ratio)),
                int(round(by0 * sy_ratio)),
                int(round(bx1 * sx_ratio)),
                int(round(by1 * sy_ratio)),
            ),
            align=blk.align,
            line_height=max(10, int(round(blk.line_height * sy_ratio))),
        )
        text_sprites.append(render_text_block_sprite_2x(scaled_blk, theme))

    # Render Layer 1 background natively once (floating-point TPDF dithered -> zero banding!)
    if static_ai_plate is not None:
        import cv2

        if static_ai_plate.shape[1] != vw or static_ai_plate.shape[0] != vh:
            interp = cv2.INTER_AREA if vw < static_ai_plate.shape[1] else cv2.INTER_LANCZOS4
            base_plate = cv2.resize(static_ai_plate, (vw, vh), interpolation=interp)
        else:
            base_plate = static_ai_plate
    else:
        base_plate = render_gradient_vignette_noise(
            width=vw,
            height=vh,
            gradient_colors=theme.gradient_colors,
            seed=campaign.plate_seed,
        )

    bob_amp = max(8.0, min(22.0, vh * 0.014))
    base_cx = px + pw * 0.5
    base_cy = py + ph * 0.5
    total_frames = spec.total_frames
    eff_fps = spec.fps
    tile_rects = compute_tile_rects(wall) if is_multi_tile else []

    def _frames() -> Iterator[np.ndarray]:
        for idx in range(total_frames):
            phase = idx / float(total_frames)
            t_sec = idx / float(eff_fps)
            bob_y = math.sin(2.0 * math.pi * phase) * bob_amp
            zoom = 1.0 + 0.015 * math.sin(2.0 * math.pi * phase)
            angle = 1.2 * math.sin(2.0 * math.pi * phase)

            if static_ai_plate is not None:
                bg_rgb = base_plate.copy()
            else:
                bg_rgb = render_procedural_effect(
                    canvas_rgb=base_plate,
                    effect_type=theme.effect_type,
                    accent_color=theme.accent_color,
                    glow_intensity=theme.glow_intensity,
                    focus_center=(fcx, fcy),
                    phase=phase,
                    seed=campaign.plate_seed,
                )

            frame_f32 = bg_rgb.astype(np.float32)
            _apply_shadow_reflection_and_rim_f32(
                frame_f32,
                pw=pw,
                ph=ph,
                px=px,
                py=py,
                theme=theme,
                shadow_strength=settings.shadow_strength,
                cutout_1x_rgba=cutout_1x,
            )

            # Sub-pixel float affine transform of 2x premultiplied product sprite
            composite_subpixel_premul_sprite(
                canvas_rgb_f32=frame_f32,
                sprite_2x_premul_rgba=sprite_2x,
                cx=base_cx,
                cy=base_cy - bob_y,
                scale=zoom,
                angle_deg=angle,
            )

            # Staggered text fade & sub-pixel eased slide-in, hold, seamless loop fade-out
            if text_sprites:
                loop_fade = 1.0
                if spec.target_duration_s >= 3.0 and t_sec > (spec.target_duration_s - 0.5):
                    loop_fade = max(0.0, (spec.target_duration_s - t_sec) / 0.5)
                for b_idx, (t_sprite, tcx, tcy) in enumerate(text_sprites):
                    delay = b_idx * 0.14
                    prog = min(1.0, max(0.0, (t_sec - delay) / 0.45)) if spec.target_duration_s >= 2.0 else 1.0
                    eased = 1.0 - (1.0 - prog) ** 3
                    y_off_f = (1.0 - eased) * 18.0
                    op = eased * loop_fade
                    if op <= 0.01:
                        continue
                    eff_sprite = t_sprite if op >= 0.999 else (t_sprite * op)
                    eff_tcy = tcy if abs(y_off_f) < 1e-4 else (tcy + y_off_f)
                    composite_subpixel_premul_sprite(
                        canvas_rgb_f32=frame_f32,
                        sprite_2x_premul_rgba=eff_sprite,
                        cx=tcx,
                        cy=eff_tcy,
                        scale=1.0,
                        angle_deg=0.0,
                    )

            yield np.clip(np.round(frame_f32), 0, 255).astype(np.uint8)

    ssim_thresh = 0.92 if spec.quality == "preview" else (0.97 if max(vw, vh) >= 1080 else 0.95)
    return stream_encode_video_and_tiles(
        spec=spec,
        frame_generator=_frames,
        tile_rects=tile_rects,
        wall=wall,
        progress_cb=progress_cb,
        verify_ssim_threshold=ssim_thresh,
    )


def export_campaign_mp4s(
    cutout_rgba: Image.Image,
    theme: ThemeDefinition,
    settings: RenderSettings,
    campaign: CampaignConfig,
    plan: CampaignCompositionPlan,
    static_ai_plate: np.ndarray | None = None,
    duration_seconds: float = 10.0,
    fps: int = 30,
) -> tuple[bytes, dict[str, bytes]]:
    """Render seamless animated Campaign master MP4 and bezel-compensated tile MP4s."""
    result = export_campaign_mp4s_detailed(
        cutout_rgba=cutout_rgba,
        theme=theme,
        settings=settings,
        campaign=campaign,
        plan=plan,
        static_ai_plate=static_ai_plate,
        duration_seconds=duration_seconds,
        fps=fps,
    )
    return result.master_bytes, result.tile_bytes
