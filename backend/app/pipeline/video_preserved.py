"""Place a finished ad in a SpaceFrame without segmenting or re-compositing the shot."""

import json
import shutil
import subprocess
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from app.core.config import get_settings
from app.pipeline.compositor import PlacementPlan, resolve_hybrid_palette
from app.pipeline.video import _apply_premul_caption_2x
from app.pipeline.video_core import (
    BT709_COLOR_FLAGS,
    BT709_RGB_FILTER,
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


def _screen_source_info(
    source: Path, sample: np.ndarray, fallback_fps: int, fallback_duration: float,
) -> tuple[int, float, float]:
    """Read stream timing and the display aspect ratio, including anamorphic and rotated videos."""
    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=duration,avg_frame_rate,sample_aspect_ratio:stream_side_data=rotation:format=duration",
            "-of", "json", str(source),
        ],
        capture_output=True, text=True, check=True, timeout=30,
    )
    metadata = json.loads(probe.stdout)
    stream = metadata["streams"][0]
    rate = stream.get("avg_frame_rate", "0/0")
    fps = max(1, min(60, round(Fraction(rate)))) if rate not in ("0/0", "0/1", "N/A") else fallback_fps
    duration = fallback_duration
    for value in (stream.get("duration"), metadata.get("format", {}).get("duration")):
        if value not in (None, "N/A") and float(value) > 0:
            duration = float(value)
            break
    sar = stream.get("sample_aspect_ratio", "N/A")
    pixel_ratio = float(Fraction(sar.replace(":", "/"))) if sar not in ("N/A", "0:1") else 1.0
    rotated = any(abs(round(side.get("rotation", 0))) % 180 == 90 for side in stream.get("side_data_list", []))
    height, width = sample.shape[:2]
    display_aspect = width / height * (1 / pixel_ratio if rotated else pixel_ratio)
    return fps, duration, display_aspect


def _screen_recess_shade(
    width: int, height: int, depth: float,
    rear: tuple[int, int, int, int] | None = None,
    *,
    template_lit: bool = False,
) -> Image.Image:
    """Light the chamber with paired highlights and shadows along its edges."""
    x = np.linspace(0, 1, width, dtype=np.float32)
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    inset = 0.55 + 0.55 * depth
    if rear is None:
        left_depth, right_depth, top_depth, floor_depth = (
            0.105 * inset, 0.125 * inset, 0.145 * inset, 0.163 * inset,
        )
    else:
        left, top, right, bottom = rear
        left_depth, right_depth = left / width, (width - right) / width
        top_depth, floor_depth = top / height, (height - bottom) / height
    sides = np.minimum(x / left_depth, (1 - x) / right_depth)
    ceiling = y / top_depth
    floor = (1 - y) / floor_depth
    vertical = np.minimum(ceiling, floor)
    distance = np.minimum(sides, vertical)
    side_shade = np.where(x < 0.5, 0.25, 0.36)
    face_shade = np.where(sides < vertical, side_shade, np.where(ceiling < floor, 0.31, 0.14))

    # The distances meet along four diagonal joins. A wider contact shadow at
    # the rear makes the slopes readable on a TV even when the artwork is solid red.
    wall = np.clip((1.23 - distance) / 0.38, 0, 1)
    joins = np.exp(-((sides - vertical) / 0.12) ** 2) * wall
    contact = np.exp(-((distance - 1.02) / 0.15) ** 2)
    outer_lip = np.exp(-distance / 0.16)
    shade = wall * face_shade * (0.77 + 0.35 * np.minimum(distance, 1))
    shade += 0.32 * contact + 0.15 * joins + 0.20 * outer_lip

    # A dark crease alone disappears on dark footage. Light the bevel on the
    # wall side of each crease, leaving the adjacent contact shadow intact.
    bevel = np.exp(-((distance - 0.81) / 0.065) ** 2)
    front_rim = np.exp(-((distance - 0.16) / 0.075) ** 2)
    # Give the diagonal joins a lit side too so the planes remain connected.
    diagonal = np.exp(-((sides - vertical - 0.12) / 0.075) ** 2)
    diagonal *= np.clip((0.92 - distance) / 0.20, 0, 1) * np.clip(distance / 0.22, 0, 1)
    floor_bounce = 0.075 * np.exp(-((floor - 0.52) / 0.33) ** 2 - ((x - 0.48) / 0.37) ** 2)
    strength = min(1, depth * 1.65)
    blur = max(0.6, min(width, height) * 0.0018)
    shadow = cv2.GaussianBlur(np.clip(shade - floor_bounce, 0, 1) * strength, (0, 0), sigmaX=blur)
    highlight = (0.23 * bevel + 0.14 * front_rim + 0.14 * diagonal + 0.025 * wall) * strength
    if template_lit:
        # The template already has creases. Light its actual faces with broad
        # gradients and a floor wash instead of tracing another bright rectangle.
        highlight = strength * (
            0.049 * wall + 0.035 * front_rim + 0.20 * floor_bounce / 0.075
        )
    highlight = cv2.GaussianBlur(highlight, (0, 0), sigmaX=blur)

    # Composite light over shadow in one RGBA layer. Light lifts dark artwork
    # more than bright artwork, where the neighboring shadow remains visible.
    opacity = highlight + shadow * (1 - highlight)
    tint = np.divide(highlight, opacity, out=np.zeros_like(opacity), where=opacity > 0)
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    for channel, white in enumerate((240, 235, 228)):
        rgba[..., channel] = np.rint(tint * white).astype(np.uint8)
    rgba[..., 3] = np.rint(opacity * 255).astype(np.uint8)
    return Image.fromarray(rgba)


def _consistent_screen_backdrop(samples: list[np.ndarray]) -> str | None:
    """Find a studio backdrop that's visible at both sides throughout the clip."""
    edges = []
    for frame in samples:
        height, width = frame.shape[:2]
        left, right = max(1, round(width * 0.05)), min(width - 1, round(width * 0.95))
        rows = slice(round(height * 0.07), max(1, round(height * 0.72)))
        edges.append(np.stack((frame[rows, left], frame[rows, right])))
    if not edges or not all(edge.size for edge in edges):
        return None
    colors = np.array([np.median(edge.reshape(-1, 3), axis=0) for edge in edges])
    color = np.median(colors, axis=0)
    if color.max() < 45:
        return None
    for edge, frame in zip(edges, samples):
        matches = np.max(np.abs(edge - color), axis=-1) <= 24
        # The studio color must extend inward. Letterbox bars and a colored
        # border around busy artwork don't establish a backdrop.
        small = cv2.resize(frame, (64, 64), interpolation=cv2.INTER_AREA)
        interior = np.max(np.abs(small[6:-6, 6:-6] - color), axis=-1) <= 24
        if matches.mean() < 0.53 or interior.mean() < 0.22:
            return None
    return "0x{:02x}{:02x}{:02x}".format(*np.rint(color).astype(int))


def _light_suspended_picture(
    shade: Image.Image,
    picture: tuple[int, int, int, int],
    rear_bottom: int,
    depth: float,
    shadow_strength: float,
) -> Image.Image:
    """Cast a soft shadow behind the picture and another on the floor."""
    width, height = shade.size
    x, y, w, h = picture
    short_side = min(width, height)
    blur = max(2, short_side * (0.018 + 0.01 * depth))
    dx = round(short_side * (0.013 + 0.016 * depth))
    dy = round(short_side * (0.019 + 0.018 * depth))
    cast = np.zeros((height, width), dtype=np.float32)
    cv2.rectangle(cast, (x + dx, y + dy), (x + w + dx, y + h + dy), 1.0, cv2.FILLED)
    cast = cv2.GaussianBlur(cast, (0, 0), blur)
    cast *= min(0.65, shadow_strength * (0.72 + 0.48 * depth))

    floor_height = height - rear_bottom
    floor_shadow = np.zeros((height, width), dtype=np.float32)
    cv2.ellipse(
        floor_shadow, (x + w // 2 + dx, rear_bottom + round(floor_height * 0.46)),
        (max(1, round(w * 0.39)), max(1, round(floor_height * 0.19))),
        0, 0, 360, min(0.54, shadow_strength), cv2.FILLED,
    )
    floor_shadow = cv2.GaussianBlur(floor_shadow, (0, 0), max(2, floor_height * 0.11))
    floor_shadow[:rear_bottom] = 0
    darkness = 1 - (1 - cast) * (1 - floor_shadow)
    layer = Image.new("RGBA", shade.size)
    layer.putalpha(Image.fromarray(np.rint(darkness * 255).astype(np.uint8)))
    return Image.alpha_composite(shade, layer)


def _immersion_filters(stream: str, width: int, height: int) -> list[str]:
    """Keep the recess visible while backing off its shading near artwork detail."""
    mask_w, mask_h = max(4, width // 4), max(4, height // 4)
    blur = max(2.0, min(mask_w, mask_h) * 0.05)
    return [
        f"[{stream}]split=3[clean][light_src][mask_src]",
        "[light_src][2:v]overlay=0:0[shaded]",
        f"[mask_src]scale={mask_w}:{mask_h}:flags=area,format=yuv444p,split[detail][smooth_src]",
        f"[smooth_src]gblur=sigma={blur:.2f}[smooth]",
        "[detail][smooth]blend=all_mode=difference,"
        "extractplanes=y+u+v[detail_y][detail_u][detail_v]",
        "[detail_u][detail_v]blend=all_mode=lighten[detail_color]",
        "[detail_y][detail_color]blend=all_mode=lighten,lut=y='clip(255-5*val,96,255)',"
        f"scale={width}:{height}:flags=bilinear[light_mask]",
        "[clean][shaded][light_mask]maskedmerge=planes=1[finished_screen]",
    ]


def export_preserved_video(
    source: Path,
    sample: np.ndarray,
    fps: int,
    duration_s: float,
    settings: RenderSettings,
    caption: str | None,
    custom_bg_image: Image.Image | None,
    progress_cb: Callable[[str, int], None] | None,
    *,
    background_samples: list[np.ndarray] | None = None,
) -> tuple[Image.Image, PlacementPlan, Image.Image, PaletteSuggestion | None, EncodedVideoResult, None]:
    """Run one native scale/overlay/encode pass while preserving the entire shot and audio."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary is not installed or not found on PATH.")
    if progress_cb:
        progress_cb("compositing", 25)
    cfg = get_settings()
    bg = settings.background_config
    screen_playback = bg.video_display_mode == "screen_playback"
    spatial_display = bg.image_display_profile == "spatial_portrait"
    light_chamber = screen_playback and bg.display_mount == "recessed" and bg.video_depth > 0
    suspended_picture = light_chamber and bg.video_box_style == "suspended"
    backdrop = (
        _consistent_screen_backdrop(background_samples or []) if light_chamber and not suspended_picture else None
    )
    src_h, src_w = sample.shape[:2]
    source_aspect = src_w / src_h
    target_duration = max(1.0, min(30.0, duration_s))
    if screen_playback:
        fps, target_duration, source_aspect = _screen_source_info(source, sample, fps, duration_s)
    palette, _ = resolve_hybrid_palette(Image.fromarray(sample).convert("RGBA"), settings)
    req_w, req_h = get_canvas_size(settings.aspect_ratio, settings.output_size)
    preset = {"preview": "veryfast", "standard": "fast", "high": "medium"}[settings.video_quality]
    spec = resolve_encode_spec(
        req_w, req_h, settings.video_quality, fps, target_duration,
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
        spatial_display=spatial_display,
    )
    sx, sy = spec.width / base_w, spec.height / base_h
    bx0, by0, bx1, by1 = template.geometry.back_box
    if bg.display_mount == "full_interior" or (screen_playback and bg.display_mount == "recessed"):
        bx0, by0, bx1, by1 = template.geometry.outer_box
    x0, y0, x1, y1 = round(bx0 * sx), round(by0 * sy), round(bx1 * sx), round(by1 * sy)
    if screen_playback and bg.video_frameless:
        x0, y0, x1, y1 = 0, 0, spec.width, spec.height
    if screen_playback:
        x0, y0, x1, y1 = (value // 2 * 2 for value in (x0, y0, x1, y1))
    plate = template.image.resize((spec.width, spec.height), Image.Resampling.LANCZOS).convert("RGB")
    effective_caption = caption if caption is not None else settings.caption
    reserve = round((y1 - y0) * 0.13) if effective_caption else 0
    if screen_playback:
        reserve = round(reserve / 2) * 2
    if effective_caption:
        caption_canvas = np.asarray(plate, dtype=np.float32)
        _apply_premul_caption_2x(
            caption_canvas, caption=effective_caption, back_box=(x0, y0, x1, y1),
            back_width=x1 - x0, back_height=y1 - y0,
            caption_color=hex_to_rgb(palette.text_color) if palette else (235, 235, 235),
        )
        plate = Image.fromarray(np.clip(np.rint(caption_canvas), 0, 255).astype(np.uint8))
    # The immersive recess shares the playback surface. The suspended picture
    # needs its own clear space in front of the rear plane.
    screen_w, screen_h = x1 - x0, y1 - y0 - reserve
    wall_fraction = 0.046 + 0.072 * bg.video_depth if suspended_picture else 0.013
    pad_x = max(2, round(screen_w * wall_fraction / 2) * 2) if light_chamber else 0
    pad_y = max(2, round(screen_h * wall_fraction / 2) * 2) if light_chamber else 0
    pad_top = pad_bottom = pad_y
    if spatial_display and suspended_picture:
        geom = template.geometry
        pad_x = round((geom.back_box[0] - geom.outer_box[0]) * sx / 2) * 2
        pad_top = round((geom.back_box[1] - geom.outer_box[1]) * sy / 2) * 2
        pad_bottom = round((geom.outer_box[3] - geom.back_box[3]) * sy / 2) * 2
    opening_w, opening_h = screen_w - 2 * pad_x, screen_h - pad_top - pad_bottom
    size_factor = 1.0 if screen_playback else 0.72 + 0.27 * (settings.product_scale - 0.35) / 0.65
    if not screen_playback and bg.display_mount == "floating":
        size_factor *= 0.88
    fitted_height = size_factor * min(opening_w / source_aspect, opening_h)
    if screen_playback:
        panel_w = max(2, round(fitted_height * source_aspect / 2) * 2)
        panel_h = max(2, round(fitted_height / 2) * 2)
        if opening_w - panel_w <= 2 and opening_h - panel_h <= 2:
            panel_w, panel_h = opening_w, opening_h
    else:
        panel_w = max(2, int(fitted_height * source_aspect) // 2 * 2)
        panel_h = max(2, int(fitted_height) // 2 * 2)
    offset_x = pad_x + (opening_w - panel_w) // 4 * 2
    offset_y = pad_top + (opening_h - panel_h) // 4 * 2
    rear = (offset_x, offset_y, offset_x + panel_w, offset_y + panel_h)
    if suspended_picture:
        # Keep the rear seams fixed while the artwork floats above the floor
        # in front of the back wall. Aspect ratio and the entire shot survive.
        picture_scale = 0.93 - 0.08 * bg.video_depth
        art_w = max(2, round(panel_w * picture_scale / 2) * 2)
        art_h = max(2, round(panel_h * picture_scale / 2) * 2)
        offset_x += (panel_w - art_w) // 4 * 2
        offset_y += (panel_h - art_h) // 6 * 2
        panel_w, panel_h = art_w, art_h
    px, py = x0 // 2 * 2 + offset_x, (y0 + reserve) // 2 * 2 + offset_y
    plan = PlacementPlan(px, py, panel_w, panel_h, px + panel_w // 2, y1, 0, 0)
    plate_path, output = source.with_name("plate.png"), source.with_name("preserved.mp4")
    plate.save(plate_path, compress_level=1)
    filters = [
        f"[0:v]{BT709_RGB_FILTER},format=yuv420p[plate]",
        f"[1:v:0]fps={spec.fps},tpad=stop_mode=clone:stop_duration=1[frames]",
    ]
    has_bars = screen_playback and (panel_w, panel_h) != (screen_w, screen_h)
    narrow_bars = has_bars and panel_w >= 0.94 * screen_w and panel_h >= 0.94 * screen_h
    if has_bars and not narrow_bars:
        filters.append("[frames]split[picture_src][surround_src]")
    picture_source = "picture_src" if has_bars and not narrow_bars else "frames"
    filters.append(
        f"[{picture_source}]scale={panel_w}:{panel_h}:flags=lanczos:"
        "in_color_matrix=auto:out_color_matrix=bt709:out_range=tv,setsar=1,format=yuv420p[picture]"
    )
    screen_stream = "picture"
    overlay_x, overlay_y = px, py
    if narrow_bars:
        # Continue the actual edge pixels across small aspect-ratio differences.
        right = screen_w - panel_w - offset_x
        bottom = screen_h - panel_h - offset_y
        filters.append(
            f"[picture]pad={screen_w}:{screen_h}:{offset_x}:{offset_y},"
            f"fillborders=left={offset_x}:right={right}:top={offset_y}:bottom={bottom}[filled_screen]"
        )
    elif has_bars:
        filters.extend([
            "[surround_src]scale=2:2:flags=area:in_color_matrix=auto:out_color_matrix=bt709:out_range=tv,"
            "format=yuv444p,scale=16:16:flags=neighbor,boxblur=5:2,"
            f"scale={screen_w}:{screen_h}:flags=bilinear,setsar=1,format=yuv420p[surround]",
        ])
        if not suspended_picture:
            filters.append(f"[surround][picture]overlay={offset_x}:{offset_y}:shortest=1[filled_screen]")
    if has_bars:
        screen_stream = "filled_screen"
        overlay_x, overlay_y = x0, y0 + reserve
    image_inputs = []
    if light_chamber:
        shade_path = source.with_name("recess.png")
        shade = _screen_recess_shade(
            screen_w, screen_h,
            bg.video_depth * (0.62 if backdrop else 1.0),
            rear=rear if suspended_picture else None,
        )
        image_inputs = ["-i", str(shade_path)]
        if suspended_picture:
            shade = _light_suspended_picture(
                shade, (offset_x, offset_y, panel_w, panel_h), rear[3],
                bg.video_depth, settings.shadow_strength,
            )
            filters.append("[surround][2:v]overlay=0:0[shaded_screen]")
            floor_height = screen_h - rear[3]
            reflection_y = rear[3] + round(floor_height * 0.20 / 2) * 2
            reflection_h = max(2, round(floor_height * 0.60 / 2) * 2)
            strip_h = min(panel_h, reflection_h * 2)
            fade_y = np.linspace(1, 0, reflection_h, dtype=np.float32)[:, None] ** 2
            fade_x = np.sin(np.linspace(0, np.pi, panel_w, dtype=np.float32)).clip(0, 1) ** 0.65
            opacity = 0.24 * np.clip(bg.video_depth * 1.7, 0, 1)
            mask_path = source.with_name("reflection.png")
            Image.fromarray(np.rint(255 * opacity * fade_y * fade_x).astype(np.uint8)).save(mask_path)
            image_inputs.extend(["-i", str(mask_path)])
            filters.extend([
                "[picture]split[art][reflected_src]",
                f"[reflected_src]crop={panel_w}:{strip_h}:0:{panel_h - strip_h},"
                f"vflip,scale={panel_w}:{reflection_h},gblur=sigma={max(2, reflection_h / 7):.2f}[soft_reflection]",
                "[3:v]format=gray[reflection_alpha]",
                "[soft_reflection][reflection_alpha]alphamerge[reflection]",
                f"[shaded_screen][reflection]overlay={offset_x}:{reflection_y}[room]",
                f"[room][art]overlay={offset_x}:{offset_y}:shortest=1[finished_screen]",
            ])
        elif backdrop:
            filters.extend([
                f"[{screen_stream}]split[lighting_src][art_src]",
                "[lighting_src][2:v]overlay=0:0[shaded_screen]",
                f"[art_src]crop={panel_w}:{panel_h}:{offset_x}:{offset_y},"
                f"format=rgba,colorkey={backdrop}:0.04:0.10[protected_art]",
                f"[shaded_screen][protected_art]overlay={offset_x}:{offset_y}:shortest=1[finished_screen]",
            ])
        else:
            filters.extend(_immersion_filters(screen_stream, screen_w, screen_h))
        shade.save(shade_path, compress_level=1)
        screen_stream = "finished_screen"
    filters.append(f"[plate][{screen_stream}]overlay={overlay_x}:{overlay_y}:shortest=1[out]")
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-loop", "1",
        "-framerate", str(spec.fps), "-i", str(plate_path), "-i", str(source),
        *image_inputs, "-filter_complex", ";".join(filters), "-map", "[out]", "-map", "1:a:0?",
        "-t", str(spec.target_duration_s), "-c:a", "aac", "-b:a", "192k",
        *BT709_COLOR_FLAGS,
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
