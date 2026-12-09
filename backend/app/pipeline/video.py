"""Seamless floating & SpaceFrame-360 MP4 exporters using sub-pixel compositing and ffmpeg streaming."""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.pipeline.compositor import (
    PlacementPlan,
    _apply_floor_reflection,
    _apply_floor_shadow,
    _load_caption_font,
    compute_placement,
)
from app.pipeline.effects import render_procedural_effect
from app.pipeline.video_core import (
    EncodedVideoResult,
    apply_tpdf_dither,
    composite_subpixel_premul_sprite,
    prepare_premultiplied_supersampled_sprite,
    render_supersampled_text_overlay,
    resolve_encode_spec,
    stream_encode_video_and_tiles,
)
from app.schemas.job import RenderSettings
from app.schemas.palette import BackgroundConfig
from app.templates.generator import build_spaceframe_template_with_backdrop, generate_template
from app.templates.specs import get_canvas_size, hex_to_rgb

logger = logging.getLogger(__name__)


def _apply_premul_caption_2x(
    canvas_f32: np.ndarray,
    caption: str,
    back_box: tuple[int, int, int, int],
    back_width: int,
    back_height: int,
    caption_color: tuple[int, int, int],
) -> None:
    """Draw 2x supersampled crisp caption anchored on whole pixels inside `back_box`."""
    font_size = max(20, int(round(back_height * 0.036)))
    text = caption.upper()
    pad = max(8, font_size // 2)
    ss = 2

    dummy = Image.new("RGBA", (8, 8))
    d_draw = ImageDraw.Draw(dummy)
    font_1x = _load_caption_font(font_size)
    bbox_1x = d_draw.textbbox((0, 0), text, font=font_1x)
    text_w_1x = bbox_1x[2] - bbox_1x[0]
    tx = back_box[0] + (back_width - text_w_1x) // 2
    ty = back_box[1] + int(round(back_height * 0.045))

    ov_arr = render_supersampled_text_overlay(
        width=canvas_f32.shape[1],
        height=canvas_f32.shape[0],
        text=text,
        font_loader=_load_caption_font,
        font_size_px=font_size,
        tx=float(tx),
        ty=float(ty),
        color_rgb=caption_color,
        alpha=242,
        supersample=ss,
    )
    oh, ow = ov_arr.shape[:2]
    px0 = int(round(tx + bbox_1x[0])) - pad
    py0 = int(round(ty + bbox_1x[1])) - pad
    h, w = canvas_f32.shape[:2]
    cx0, cy0 = max(0, px0), max(0, py0)
    cx1, cy1 = min(w, px0 + ow), min(h, py0 + oh)
    if cx1 > cx0 and cy1 > cy0:
        sx0, sy0 = cx0 - px0, cy0 - py0
        sx1, sy1 = sx0 + (cx1 - cx0), sy0 + (cy1 - cy0)
        patch = ov_arr[sy0:sy1, sx0:sx1]
        alpha = patch[..., 3:4]
        premul_rgb = patch[..., :3] * 255.0
        canvas_f32[cy0:cy1, cx0:cx1] = canvas_f32[cy0:cy1, cx0:cx1] * (1.0 - alpha) + premul_rgb


def export_floating_mp4_detailed(
    cutout_rgba: Image.Image,
    settings: RenderSettings,
    plan: PlacementPlan | None = None,
    caption: str | None = None,
    duration_seconds: float = 10.0,
    fps: int = 30,
    bg_color_1: str | None = None,
    bg_color_2: str | None = None,
    accent_color: str | None = None,
    caption_color: tuple[int, int, int] = (42, 45, 52),
    progress_cb: Callable[[str, int], None] | None = None,
    custom_bg_image: Image.Image | None = None,
) -> EncodedVideoResult:
    """Render a native-resolution, sub-pixel seamless floating MP4 loop with ffprobe/SSIM gating."""
    req_w, req_h = get_canvas_size(settings.aspect_ratio, settings.output_size)
    spec = resolve_encode_spec(
        requested_width=req_w,
        requested_height=req_h,
        quality=settings.video_quality,
        fps=fps,
        duration_s=duration_seconds,
        compatibility_mode=settings.video_compatibility_mode,
    )
    vw, vh = spec.width, spec.height

    bg_cfg = getattr(settings, "background_config", None) or BackgroundConfig()
    eff_bg1, eff_bg2, eff_accent, eff_cap_rgb = bg_color_1, bg_color_2, accent_color, caption_color
    if eff_bg1 is None or eff_bg2 is None:
        from app.pipeline.compositor import resolve_hybrid_palette

        resolved_pal, _ = resolve_hybrid_palette(cutout_rgba, settings)
        if resolved_pal is not None:
            eff_bg1 = resolved_pal.bg_color_1
            eff_bg2 = resolved_pal.bg_color_2
            eff_accent = eff_accent or resolved_pal.accent_color
            eff_cap_rgb = hex_to_rgb(resolved_pal.text_color)

    # Render template natively at final (vw, vh) or generate directly cleanly — zero double resize!
    base_size_str = "1080p" if max(vw, vh) <= 1920 else settings.output_size
    tpl_raw_w, tpl_raw_h = get_canvas_size(settings.aspect_ratio, base_size_str)
    template = build_spaceframe_template_with_backdrop(
        frame_color=settings.frame_color,
        niche_wall_color=settings.niche_wall_color,
        aspect_ratio=settings.aspect_ratio,
        output_size=base_size_str,
        bg_color_1=eff_bg1,
        bg_color_2=eff_bg2,
        accent_color=eff_accent,
        glow_intensity=bg_cfg.glow_intensity,
        custom_bg_image=custom_bg_image if bg_cfg.custom_bg_mode == "image" else None,
        custom_bg_tint_strength=bg_cfg.custom_bg_tint_strength,
        uniform_box=bg_cfg.uniform_box,
        inner_box=bg_cfg.inner_box,
    )
    geom = template.geometry
    base_img = template.image
    sx_ratio = vw / float(tpl_raw_w)
    sy_ratio = vh / float(tpl_raw_h)
    if (vw, vh) != base_img.size:
        base_img = base_img.resize((vw, vh), Image.Resampling.LANCZOS)

    base_arr = np.array(base_img, dtype=np.uint8)
    effective_caption = caption if caption is not None else settings.caption
    nat_plan = compute_placement(
        cutout_size=cutout_rgba.size,
        template=template,
        product_scale=settings.product_scale,
        has_caption=bool(effective_caption),
    )

    sw = max(2, int(round(nat_plan.width * sx_ratio)))
    sh = max(2, int(round(nat_plan.height * sy_ratio)))
    px = int(round(nat_plan.x * sx_ratio))
    py = int(round(nat_plan.y * sy_ratio))
    shadow_cx = int(round(nat_plan.shadow_cx * sx_ratio))
    shadow_cy = int(round(nat_plan.shadow_cy * sy_ratio))
    shadow_rx = max(8, int(round(nat_plan.shadow_rx * sx_ratio)))
    shadow_ry = max(4, int(round(nat_plan.shadow_ry * sy_ratio)))
    ox0 = int(round(geom.outer_box[0] * sx_ratio))
    oy0 = int(round(geom.outer_box[1] * sy_ratio))
    ox1 = int(round(geom.outer_box[2] * sx_ratio))
    oy1 = int(round(geom.outer_box[3] * sy_ratio))
    bx0 = int(round(geom.back_box[0] * sx_ratio))
    by0 = int(round(geom.back_box[1] * sy_ratio))
    bx1 = int(round(geom.back_box[2] * sx_ratio))
    by1 = int(round(geom.back_box[3] * sy_ratio))

    # Apply static procedural aperture effect once so backdrop is cache-consistent (no flicker)
    if eff_accent and bg_cfg.effect_type != "none":
        ap_crop = base_arr[oy0:oy1, ox0:ox1]
        base_arr[oy0:oy1, ox0:ox1] = render_procedural_effect(
            canvas_rgb=ap_crop,
            effect_type=bg_cfg.effect_type,
            accent_color=eff_accent,
            glow_intensity=bg_cfg.glow_intensity,
            focus_center=(px + sw // 2 - ox0, py + sh // 2 - oy0),
        )

    base_f32 = base_arr.astype(np.float32)

    # Bake 2x supersampled static caption onto base float backdrop if present
    if effective_caption:
        _apply_premul_caption_2x(
            base_f32,
            caption=effective_caption,
            back_box=(bx0, by0, bx1, by1),
            back_width=max(1, bx1 - bx0),
            back_height=max(1, by1 - by0),
            caption_color=eff_cap_rgb,
        )

    # Pre-prepare floor reflection strip from static resized cutout + 2x premultiplied animated sprite
    cutout_1x = cutout_rgba.convert("RGBA").resize((sw, sh), Image.Resampling.LANCZOS)
    sprite_2x = prepare_premultiplied_supersampled_sprite(cutout_rgba, target_w=sw, target_h=sh)

    floor_y0 = max(0, by1 - 4)
    floor_y1 = min(vh, oy1)
    shadow_pad = max(15, int(round(shadow_rx * 1.1 * 0.65)) | 1) // 2 + 1
    shadow_x0, shadow_y0 = max(0, ox0 - shadow_pad), max(0, floor_y0 - shadow_pad)
    shadow_x1, shadow_y1 = min(vw, ox1 + shadow_pad), min(vh, floor_y1 + shadow_pad)
    shadow_shape = (shadow_y1 - shadow_y0, shadow_x1 - shadow_x0)
    shadow_center = (shadow_cx - shadow_x0, shadow_cy - shadow_y0)
    floor_in_shadow = np.s_[floor_y0 - shadow_y0 : floor_y1 - shadow_y0, ox0 - shadow_x0 : ox1 - shadow_x0]
    bob_amplitude = max(4.0, (by1 - by0) * 0.018)
    base_cx = px + sw * 0.5
    base_cy = py + sh * 0.5
    total_frames = spec.total_frames

    # Prebuild subtle floor reflection patch (static fade shifted slightly or softly anchored)
    refl_plan = PlacementPlan(
        x=px,
        y=py,
        width=sw,
        height=sh,
        shadow_cx=shadow_cx,
        shadow_cy=shadow_cy,
        shadow_rx=shadow_rx,
        shadow_ry=shadow_ry,
    )
    if settings.shadow_strength > 0.05 and not bg_cfg.uniform_box:
        base_with_refl = _apply_floor_reflection(
            np.clip(base_f32, 0, 255).astype(np.uint8),
            resized_cutout=cutout_1x,
            plan=refl_plan,
            shadow_strength=settings.shadow_strength,
            back_bottom_y=by1,
            outer_bottom_y=oy1,
        ).astype(np.float32)
    else:
        base_with_refl = base_f32

    def _frames() -> Iterator[np.ndarray]:
        sh_mask = np.zeros(shadow_shape, dtype=np.float32)
        for frame_idx in range(total_frames):
            # Seamless loop: frame 0 phase=0 -> frame N-1 approaches 2*pi cleanly
            phase = 2.0 * math.pi * (frame_idx / float(total_frames))
            bob_y = math.sin(phase) * bob_amplitude
            zoom = 1.0 + 0.015 * math.sin(phase)
            angle = 1.2 * math.sin(phase)

            frame_f32 = base_with_refl.copy()

            if settings.shadow_strength > 0.0 and floor_y1 > floor_y0:
                lift_factor = (math.sin(phase) + 1.0) * 0.5
                cur_rx = max(6, int(round(shadow_rx * (0.95 + 0.14 * lift_factor))))
                cur_ry = max(3, int(round(shadow_ry * (0.95 + 0.14 * lift_factor))))
                cur_alpha = settings.shadow_strength * (0.46 - 0.10 * lift_factor)

                sh_mask.fill(0)
                cv2.ellipse(sh_mask, shadow_center, (cur_rx, cur_ry), 0, 0, 360, 1.0, -1, lineType=cv2.LINE_AA)
                k = max(15, int(round(cur_rx * 0.65)) | 1)
                shadow = cv2.GaussianBlur(sh_mask, (k, k), 0)[floor_in_shadow]
                darkness = np.clip(shadow * cur_alpha, 0.0, 0.70)[..., None]
                frame_f32[floor_y0:floor_y1, ox0:ox1] *= (1.0 - darkness)

            # Sub-pixel float positioning + 2x premultiplied single-pass affine composite
            composite_subpixel_premul_sprite(
                canvas_rgb_f32=frame_f32,
                sprite_2x_premul_rgba=sprite_2x,
                cx=base_cx,
                cy=base_cy - bob_y,
                scale=zoom,
                angle_deg=angle,
            )

            # The premultiplied composite produces nonnegative RGB values.
            yield cv2.convertScaleAbs(frame_f32)

    # Use conservative SSIM threshold adjusted only for explicit preview preset
    ssim_thresh = 0.92 if spec.quality == "preview" else (0.97 if max(vw, vh) >= 1080 else 0.95)
    return stream_encode_video_and_tiles(
        spec=spec,
        frame_generator=_frames,
        progress_cb=progress_cb,
        verify_ssim_threshold=ssim_thresh,
    )


def export_floating_mp4(
    cutout_rgba: Image.Image,
    settings: RenderSettings,
    plan: PlacementPlan,
    caption: str | None = None,
    duration_seconds: float = 10.0,
    fps: int = 30,
    bg_color_1: str | None = None,
    bg_color_2: str | None = None,
    accent_color: str | None = None,
    caption_color: tuple[int, int, int] = (42, 45, 52),
) -> bytes:
    """Render a seamless 10s floating MP4 loop via ffmpeg (returns validated MP4 bytes)."""
    result = export_floating_mp4_detailed(
        cutout_rgba=cutout_rgba,
        settings=settings,
        plan=plan,
        caption=caption,
        duration_seconds=duration_seconds,
        fps=fps,
        bg_color_1=bg_color_1,
        bg_color_2=bg_color_2,
        accent_color=accent_color,
        caption_color=caption_color,
    )
    return result.master_bytes


def export_spaceframe_360_bundle(
    rotation_frames: list[Image.Image],
    settings: RenderSettings,
    plan: PlacementPlan,
    caption: str | None = None,
    duration_seconds: float = 8.0,
    fps: int = 30,
    bg_color_1: str | None = None,
    bg_color_2: str | None = None,
    accent_color: str | None = None,
    caption_color: tuple[int, int, int] = (42, 45, 52),
    direction: str = "cw",
    custom_bg_image: Image.Image | None = None,
) -> tuple[bytes, bytes | None, bytes | None, bytes | None]:
    """Composite 360-degree rotating product frames inside the exact SpaceFrame 3D shadow-box niche.

    Renders natively at output resolution, streams 1 frame at a time to avoid RAM spikes,
    validates MP4 with ffprobe + SSIM, and checks WebM transcoding cleanly.
    """
    from app.pipeline.palette import apply_product_rim_light
    from app.pipeline.rotate_export import _encode_spritesheet

    if not rotation_frames:
        raise ValueError("rotation_frames cannot be empty for SpaceFrame 360 export.")

    req_w, req_h = get_canvas_size(settings.aspect_ratio, settings.output_size)
    spec = resolve_encode_spec(
        requested_width=req_w,
        requested_height=req_h,
        quality=settings.video_quality,
        fps=fps,
        duration_s=duration_seconds,
        compatibility_mode=settings.video_compatibility_mode,
    )
    vw, vh = spec.width, spec.height

    bg_cfg = getattr(settings, "background_config", None) or BackgroundConfig()
    base_size_str = "1080p" if max(vw, vh) <= 1920 else settings.output_size
    tpl_raw_w, tpl_raw_h = get_canvas_size(settings.aspect_ratio, base_size_str)
    template = build_spaceframe_template_with_backdrop(
        frame_color=settings.frame_color,
        niche_wall_color=settings.niche_wall_color,
        aspect_ratio=settings.aspect_ratio,
        output_size=base_size_str,
        bg_color_1=bg_color_1,
        bg_color_2=bg_color_2,
        accent_color=accent_color,
        glow_intensity=bg_cfg.glow_intensity,
        custom_bg_image=custom_bg_image if bg_cfg.custom_bg_mode == "image" else None,
        custom_bg_tint_strength=bg_cfg.custom_bg_tint_strength,
        uniform_box=bg_cfg.uniform_box,
        inner_box=bg_cfg.inner_box,
    )
    geom = template.geometry
    base_img = template.image
    if (vw, vh) != base_img.size:
        base_img = base_img.resize((vw, vh), Image.Resampling.LANCZOS)

    sx_ratio = vw / float(tpl_raw_w)
    sy_ratio = vh / float(tpl_raw_h)
    base_np = np.array(base_img, dtype=np.uint8)

    # Compute unified tight opaque bounding box across keyframes so transparent padding never shrinks product
    sample_indices = sorted({0, len(rotation_frames) // 4, len(rotation_frames) // 2, (3 * len(rotation_frames)) // 4})
    min_x, min_y = rotation_frames[0].width, rotation_frames[0].height
    max_x, max_y = 0, 0
    for s_idx in sample_indices:
        arr_s = np.array(rotation_frames[s_idx].convert("RGBA"), dtype=np.uint8)
        ys_s, xs_s = np.where(arr_s[..., 3] > 16)
        if len(xs_s) > 0:
            min_x = min(min_x, int(xs_s.min()))
            min_y = min(min_y, int(ys_s.min()))
            max_x = max(max_x, int(xs_s.max()) + 1)
            max_y = max(max_y, int(ys_s.max()) + 1)
    if max_x > min_x and max_y > min_y:
        pad_c = 6
        crop_box = (
            max(0, min_x - pad_c),
            max(0, min_y - pad_c),
            min(rotation_frames[0].width, max_x + pad_c),
            min(rotation_frames[0].height, max_y + pad_c),
        )
        rotation_frames = [fr.crop(crop_box) for fr in rotation_frames]

    effective_caption = caption if caption is not None else settings.caption
    nat_plan = compute_placement(
        cutout_size=rotation_frames[0].size,
        template=template,
        product_scale=settings.product_scale,
        has_caption=bool(effective_caption),
    )

    sw = max(2, int(round(nat_plan.width * sx_ratio)))
    sh = max(2, int(round(nat_plan.height * sy_ratio)))
    sx = int(round(nat_plan.x * sx_ratio))
    sy = int(round(nat_plan.y * sy_ratio))

    scaled_plan = PlacementPlan(
        x=sx,
        y=sy,
        width=sw,
        height=sh,
        shadow_cx=int(round(nat_plan.shadow_cx * sx_ratio)),
        shadow_cy=int(round(nat_plan.shadow_cy * sy_ratio)),
        shadow_rx=max(8, int(round(nat_plan.shadow_rx * sx_ratio))),
        shadow_ry=max(4, int(round(nat_plan.shadow_ry * sy_ratio))),
    )
    scaled_outer = (
        int(round(geom.outer_box[0] * sx_ratio)),
        int(round(geom.outer_box[1] * sy_ratio)),
        int(round(geom.outer_box[2] * sx_ratio)),
        int(round(geom.outer_box[3] * sy_ratio)),
    )
    bx0 = int(round(geom.back_box[0] * sx_ratio))
    by0 = int(round(geom.back_box[1] * sy_ratio))
    bx1 = int(round(geom.back_box[2] * sx_ratio))
    back_bot = int(round(geom.back_box[3] * sy_ratio))
    outer_bot = scaled_outer[3]

    if effective_caption:
        tmp_f32 = base_np.astype(np.float32)
        _apply_premul_caption_2x(
            tmp_f32,
            caption=effective_caption,
            back_box=(bx0, by0, bx1, back_bot),
            back_width=max(1, bx1 - bx0),
            back_height=max(1, back_bot - by0),
            caption_color=caption_color,
        )
        base_np = np.clip(np.round(tmp_f32), 0, 255).astype(np.uint8)

    bg_with_shadow = _apply_floor_shadow(
        base_np.copy(),
        plan=scaled_plan,
        shadow_strength=settings.shadow_strength,
        geom_outer=scaled_outer,
        back_bottom_y=back_bot,
    )

    n_keys = len(rotation_frames)

    def _render_keyframe(k_idx: int) -> np.ndarray:
        rot_fr = rotation_frames[k_idx]
        resized_rot = rot_fr.convert("RGBA").resize((sw, sh), Image.Resampling.LANCZOS)
        if bg_cfg.uniform_box:
            frame_arr = bg_with_shadow.copy()
        else:
            frame_arr = _apply_floor_reflection(
                bg_with_shadow.copy(),
                resized_cutout=resized_rot,
                plan=scaled_plan,
                shadow_strength=settings.shadow_strength,
                back_bottom_y=back_bot,
                outer_bottom_y=outer_bot,
            )
            if accent_color:
                frame_arr = apply_product_rim_light(
                    frame_arr,
                    cutout_rgba=resized_rot,
                    px=sx,
                    py=sy,
                    accent_hex=accent_color,
                    strength=bg_cfg.rim_light_strength,
                )
        comp_f32 = frame_arr.astype(np.float32)
        rot_arr = np.array(resized_rot, dtype=np.float32) / 255.0
        a = rot_arr[..., 3:4]
        rgb = rot_arr[..., :3] * 255.0
        cy1 = min(vh, sy + sh)
        cx1 = min(vw, sx + sw)
        cy0 = max(0, sy)
        cx0 = max(0, sx)
        if cy1 > cy0 and cx1 > cx0:
            py0, px0 = cy0 - sy, cx0 - sx
            py1, px1 = py0 + (cy1 - cy0), px0 + (cx1 - cx0)
            ap = a[py0:py1, px0:px1]
            comp_f32[cy0:cy1, cx0:cx1] = comp_f32[cy0:cy1, cx0:cx1] * (1.0 - ap) + rgb[py0:py1, px0:px1] * ap
        return np.clip(np.round(comp_f32), 0, 255).astype(np.uint8)

    spritesheet_samples: list[np.ndarray] = []
    sample_stride = max(1, n_keys // 36)

    def _frames() -> Iterator[np.ndarray]:
        cached_k = -1
        cached_frame: np.ndarray | None = None
        for v_idx in range(spec.total_frames):
            t = v_idx / float(spec.total_frames)
            if direction == "ccw":
                k_idx = (-int(round(t * n_keys))) % n_keys
            else:
                k_idx = int(round(t * n_keys)) % n_keys
            if k_idx != cached_k or cached_frame is None:
                cached_frame = _render_keyframe(k_idx)
                cached_k = k_idx
            yield cached_frame

    encoded = stream_encode_video_and_tiles(spec=spec, frame_generator=_frames)

    # Render only sampled keyframes for spritesheet cleanly (low memory)
    for k_idx in range(0, n_keys, sample_stride):
        if len(spritesheet_samples) >= 36:
            break
        spritesheet_samples.append(_render_keyframe(k_idx))

    ss_png, ss_json = _encode_spritesheet(spritesheet_samples)

    webm_bytes: bytes | None = None
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        with tempfile.TemporaryDirectory(prefix="sf_webm_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            mp4_tmp = tmp_path / "in.mp4"
            webm_tmp = tmp_path / "out.webm"
            mp4_tmp.write_bytes(encoded.master_bytes)
            w_proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(mp4_tmp),
                    "-c:v",
                    "libvpx",
                    "-b:v",
                    "2400k" if max(vw, vh) >= 1080 else "1400k",
                    "-deadline",
                    "good",
                    "-cpu-used",
                    "4",
                    str(webm_tmp),
                ],
                capture_output=True,
                timeout=180,
                check=False,
            )
            if w_proc.returncode == 0 and webm_tmp.exists() and webm_tmp.stat().st_size > 0:
                webm_bytes = webm_tmp.read_bytes()
            else:
                logger.warning("WebM transcode warning (rc=%s): %s", w_proc.returncode, w_proc.stderr.decode(errors="ignore")[:300])

    return encoded.master_bytes, webm_bytes, ss_png, ss_json
