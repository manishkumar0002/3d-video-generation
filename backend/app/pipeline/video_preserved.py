"""Place a finished ad in a SpaceFrame without segmenting or re-compositing the shot."""

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.core.config import get_settings
from app.pipeline.compositor import PlacementPlan, resolve_hybrid_palette
from app.pipeline.video import _apply_premul_caption_2x
from app.pipeline.video_core import (
    EncodedVideoResult,
    compute_full_frame_ssim,
    decode_video_frame_rgb,
    resolve_encode_spec,
    validate_mp4_with_ffprobe,
    video_encode_params,
)
from app.schemas.job import RenderSettings
from app.schemas.palette import PaletteSuggestion
from app.templates.generator import build_spaceframe_template_with_backdrop, compute_video_geometry
from app.templates.specs import get_canvas_size, hex_to_rgb


def export_preserved_video(
    source: Path,
    sample: np.ndarray,
    fps: int,
    duration_s: float,
    settings: RenderSettings,
    caption: str | None,
    custom_bg_image: Image.Image | None,
    progress_cb: Callable[[str, int], None] | None,
) -> tuple[Image.Image, PlacementPlan, Image.Image, PaletteSuggestion | None, EncodedVideoResult, None]:
    """Run one native scale/overlay/encode pass while preserving the entire shot and audio."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary is not installed or not found on PATH.")
    if progress_cb:
        progress_cb("compositing", 25)
    cfg = get_settings()
    bg = settings.background_config
    palette, _ = resolve_hybrid_palette(Image.fromarray(sample).convert("RGBA"), settings)
    req_w, req_h = get_canvas_size(settings.aspect_ratio, settings.output_size)
    preset = {"preview": "veryfast", "standard": "fast", "high": "medium"}[settings.video_quality]
    spec = resolve_encode_spec(
        req_w, req_h, settings.video_quality, fps, max(1.0, min(30.0, duration_s)),
        settings.video_compatibility_mode, preset_override=preset,
    )
    base_size = "1080p" if max(spec.width, spec.height) <= 1920 else settings.output_size
    base_w, base_h = get_canvas_size(settings.aspect_ratio, base_size)
    treatments = {
        "dark_display": ("#0E1016", "#181C26"),
        "charcoal_env": ("#232732", "#171A20"),
        "neutral_env": ("#F2F4F7", "#DDE1E8"),
        "solid_env": (bg.manual_bg_color_1 or "#141720", bg.manual_bg_color_2 or bg.manual_bg_color_1 or "#141720"),
    }
    bg_1, bg_2 = treatments.get(
        bg.video_treatment, (palette.bg_color_1, palette.bg_color_2) if palette else (None, None),
    )
    template = build_spaceframe_template_with_backdrop(
        frame_color=settings.frame_color,
        niche_wall_color=settings.niche_wall_color,
        aspect_ratio=settings.aspect_ratio,
        output_size=base_size,
        bg_color_1=bg_1,
        bg_color_2=bg_2,
        accent_color=palette.accent_color if palette else bg.custom_accent,
        glow_intensity=bg.glow_intensity,
        custom_bg_image=custom_bg_image if bg.custom_bg_mode == "image" and bg.video_treatment == "original" else None,
        custom_bg_tint_strength=bg.custom_bg_tint_strength,
        uniform_box=bg.uniform_box,
        inner_box=bg.inner_box,
        geometry_override=compute_video_geometry(base_w, base_h),
    )
    sx, sy = spec.width / base_w, spec.height / base_h
    bx0, by0, bx1, by1 = template.geometry.back_box
    if bg.display_mount == "full_interior":
        bx0, by0, bx1, by1 = template.geometry.outer_box
    x0, y0, x1, y1 = round(bx0 * sx), round(by0 * sy), round(bx1 * sx), round(by1 * sy)
    plate = template.image.resize((spec.width, spec.height), Image.Resampling.LANCZOS).convert("RGB")
    effective_caption = caption if caption is not None else settings.caption
    reserve = round((y1 - y0) * 0.13) if effective_caption else 0
    if effective_caption:
        caption_canvas = np.asarray(plate, dtype=np.float32)
        _apply_premul_caption_2x(
            caption_canvas, caption=effective_caption, back_box=(x0, y0, x1, y1),
            back_width=x1 - x0, back_height=y1 - y0,
            caption_color=hex_to_rgb(palette.text_color) if palette else (235, 235, 235),
        )
        plate = Image.fromarray(np.clip(np.rint(caption_canvas), 0, 255).astype(np.uint8))
    # Keep source edges in view, including intentional close-ups at the frame boundary.
    src_h, src_w = sample.shape[:2]
    size_factor = 0.72 + 0.27 * (settings.product_scale - 0.35) / 0.65
    if bg.display_mount == "floating":
        size_factor *= 0.88
    scale = size_factor * min((x1 - x0) / src_w, (y1 - y0 - reserve) / src_h)
    panel_w, panel_h = max(2, int(src_w * scale) // 2 * 2), max(2, int(src_h * scale) // 2 * 2)
    px = (x0 + (x1 - x0 - panel_w) // 2) // 2 * 2
    py = (y0 + reserve + (y1 - y0 - reserve - panel_h) // 2) // 2 * 2
    plan = PlacementPlan(px, py, panel_w, panel_h, px + panel_w // 2, y1, 0, 0)
    plate_path, output = source.with_name("plate.png"), source.with_name("preserved.mp4")
    plate.save(plate_path, compress_level=1)
    filters = (
        f"[0:v]scale=out_color_matrix=bt709,format=yuv420p[plate];"
        f"[1:v:0]fps={spec.fps},scale={panel_w}:{panel_h}:flags=lanczos,setsar=1,"
        "format=yuv420p,tpad=stop_mode=clone:stop_duration=1[picture];"
        f"[plate][picture]overlay={px}:{py}:shortest=1[out]"
    )
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-loop", "1",
        "-framerate", str(spec.fps), "-i", str(plate_path), "-i", str(source),
        "-filter_complex", filters, "-map", "[out]", "-map", "1:a:0?",
        "-t", str(spec.target_duration_s), "-c:a", "aac", "-b:a", "192k",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        *video_encode_params(spec), str(output),
    ]
    if progress_cb:
        progress_cb("encode", 60)
    result = subprocess.run(command, capture_output=True, text=True, timeout=cfg.ffmpeg_timeout_seconds)
    if result.returncode:
        raise RuntimeError(f"Could not render the original video in its enclosure: {result.stderr[-600:]}")
    probe = validate_mp4_with_ffprobe(
        output, spec.width, spec.height, spec.fps, spec.target_duration_s, cfg.video_max_duration_drift_s,
    )
    first = decode_video_frame_rgb(output)
    first_source = decode_video_frame_rgb(source)
    expected = cv2.resize(first_source, (panel_w, panel_h), interpolation=cv2.INTER_LANCZOS4)
    ssim = compute_full_frame_ssim(expected, first[py:py + panel_h, px:px + panel_w])
    last = decode_video_frame_rgb(output, spec.total_frames - 1)
    loop_mae = float(np.abs(last.astype(np.float32) - first).mean())
    result = EncodedVideoResult(output.read_bytes(), probe, {}, {}, spec, round(ssim, 4), round(loop_mae, 3))
    rep = Image.fromarray(decode_video_frame_rgb(output, spec.total_frames // 4))
    poster = rep.crop((px, py, px + panel_w, py + panel_h)).convert("RGBA")
    if progress_cb:
        progress_cb("complete", 100)
    return rep, plan, poster, palette, result, None
