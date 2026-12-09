"""360-degree multi-target exporters: native-res MP4 (master + tiles), WebM, Spritesheet, HTML viewer."""

from __future__ import annotations

import io
import json
import logging
import math
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from app.pipeline.compositor import _apply_floor_reflection, _apply_floor_shadow, PlacementPlan
from app.pipeline.palette import (
    apply_product_rim_light,
    render_product_aware_backdrop,
    select_palette_for_product,
)
from app.pipeline.video_core import (
    EncodedVideoResult,
    VideoProbeResult,
    resolve_encode_spec,
    stream_encode_video_and_tiles,
)
from app.pipeline.videowall import compute_tile_rects
from app.schemas.palette import PaletteSuggestion
from app.schemas.rotate import RotateConfig
from app.templates.specs import get_canvas_size

logger = logging.getLogger(__name__)


@dataclass
class RotateExportBundle:
    """All exported assets for a 360-degree rendering job."""

    preview_png: bytes
    mp4_bytes: bytes
    tile_mp4s: dict[str, bytes]
    webm_bytes: bytes | None
    spritesheet_png: bytes | None
    spritesheet_json: bytes | None
    viewer_html: bytes | None
    palette: PaletteSuggestion
    master_probe: VideoProbeResult | None = None
    ssim_vs_master: float | None = None
    loop_diff_mae: float | None = None


def _resolve_rotate_canvas_size(config: RotateConfig) -> tuple[int, int]:
    wall = config.video_wall
    if wall.rows > 1 or wall.cols > 1:
        w = wall.cols * wall.screen_width + max(0, wall.cols - 1) * wall.bezel_gap_px
        h = wall.rows * wall.screen_height + max(0, wall.rows - 1) * wall.bezel_gap_px
        return (w, h)
    return get_canvas_size(config.aspect_ratio, config.output_size)


def _composite_rotation_frame(
    cutout_rgba: Image.Image,
    bg_with_shadow: np.ndarray,
    canvas_w: int,
    canvas_h: int,
    palette: PaletteSuggestion,
    config: RotateConfig,
) -> np.ndarray:
    """Composite a single aligned rotation cutout onto the product-aware backdrop."""
    target_h = int(round(canvas_h * 0.62))
    max_w = int(round(canvas_w * 0.72))
    scale = min(target_h / max(1, cutout_rgba.height), max_w / max(1, cutout_rgba.width))
    pw = max(2, int(round(cutout_rgba.width * scale)))
    ph = max(2, int(round(cutout_rgba.height * scale)))

    resized = cutout_rgba.convert("RGBA").resize((pw, ph), Image.Resampling.LANCZOS)
    px = (canvas_w - pw) // 2
    py = int(round((canvas_h - ph) * 0.46))

    plan = PlacementPlan(
        x=px,
        y=py,
        width=pw,
        height=ph,
        shadow_cx=px + pw // 2,
        shadow_cy=min(canvas_h - 8, py + ph + max(8, int(round(ph * 0.03)))),
        shadow_rx=max(16, int(round(pw * 0.42))),
        shadow_ry=max(6, int(round(ph * 0.05))),
    )

    frame_rgb = bg_with_shadow.copy()
    if config.reflection:
        frame_rgb = _apply_floor_reflection(
            frame_rgb,
            resized_cutout=resized,
            plan=plan,
            shadow_strength=0.65,
            back_bottom_y=max(0, py + ph - 4),
            outer_bottom_y=canvas_h,
        )

    if config.palette.rim_light_strength > 0.0:
        frame_rgb = apply_product_rim_light(
            frame_rgb,
            cutout_rgba=resized,
            px=px,
            py=py,
            accent_hex=palette.accent_color,
            strength=config.palette.rim_light_strength,
        )

    comp_f32 = frame_rgb.astype(np.float32)
    rot_arr = np.array(resized, dtype=np.float32) / 255.0
    a = rot_arr[..., 3:4]
    rgb = rot_arr[..., :3] * 255.0
    cy0, cy1 = max(0, py), min(canvas_h, py + ph)
    cx0, cx1 = max(0, px), min(canvas_w, px + pw)
    if cy1 > cy0 and cx1 > cx0:
        py0, px0 = cy0 - py, cx0 - px
        py1, px1 = py0 + (cy1 - cy0), px0 + (cx1 - cx0)
        ap = a[py0:py1, px0:px1]
        comp_f32[cy0:cy1, cx0:cx1] = comp_f32[cy0:cy1, cx0:cx1] * (1.0 - ap) + rgb[py0:py1, px0:px1] * ap
    return np.clip(np.round(comp_f32), 0, 255).astype(np.uint8)


def _encode_spritesheet(
    composited_frames: list[np.ndarray],
    max_frames: int = 36,
    thumb_size: int = 320,
) -> tuple[bytes, bytes]:
    """Pack up to 36 rotation keyframes into a uniform PNG spritesheet + JSON metadata."""
    n = len(composited_frames)
    step = max(1, n // max_frames)
    sampled = composited_frames[::step][:max_frames]

    count = len(sampled)
    cols = min(6, count)
    rows = int(math.ceil(count / float(cols)))
    h0, w0 = sampled[0].shape[:2]
    aspect = w0 / max(1.0, float(h0))
    fw = thumb_size
    fh = max(64, int(round(thumb_size / aspect)))

    sheet = Image.new("RGB", (cols * fw, rows * fh), (10, 14, 22))
    for i, fr in enumerate(sampled):
        r = i // cols
        c = i % cols
        tile = Image.fromarray(fr, mode="RGB").resize((fw, fh), Image.Resampling.LANCZOS)
        sheet.paste(tile, (c * fw, r * fh))

    png_buf = io.BytesIO()
    sheet.save(png_buf, format="PNG")
    meta = json.dumps(
        {
            "cols": cols,
            "rows": rows,
            "frame_width": fw,
            "frame_height": fh,
            "total_frames": count,
        },
        indent=2,
    ).encode("utf-8")
    return png_buf.getvalue(), meta


def generate_interactive_html_viewer(
    spritesheet_png: bytes,
    spritesheet_meta: dict,
    manual_drag: bool = True,
    auto_rotate: bool = True,
    direction: str = "cw",
) -> bytes:
    """Generate a self-contained HTML5 interactive 360 viewer (drag + auto-rotate toggle)."""
    import base64

    b64 = base64.b64encode(spritesheet_png).decode("ascii")
    cols = spritesheet_meta["cols"]
    fw = spritesheet_meta["frame_width"]
    fh = spritesheet_meta["frame_height"]
    total = spritesheet_meta["total_frames"]
    step_dir = 1 if direction == "cw" else -1

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>SpaceFrame 360 Interactive Viewer</title>
<style>
  body {{ margin:0; background:#090d16; color:#f8fafc; font-family:system-ui,sans-serif; display:flex; flex-direction:column; align-items:center; justify-content:center; min-height:100vh; user-select:none; }}
  .stage {{ position:relative; width:{fw}px; max-width:94vw; aspect-ratio:{fw}/{fh}; border:1px solid #334155; border-radius:14px; overflow:hidden; cursor:{"grab" if manual_drag else "default"}; touch-action:none; box-shadow:0 20px 50px rgba(0,0,0,0.6); }}
  canvas {{ width:100%; height:100%; display:block; }}
  .bar {{ margin-top:14px; display:flex; gap:10px; align-items:center; font-size:13px; }}
  button {{ background:#1e293b; color:#f8fafc; border:1px solid #475569; border-radius:8px; padding:6px 12px; cursor:pointer; }}
  button.active {{ background:#d4a853; color:#090d16; border-color:#d4a853; font-weight:600; }}
</style>
</head>
<body>
<div class="stage" id="stage"><canvas id="cv" width="{fw}" height="{fh}"></canvas></div>
<div class="bar">
  <button id="toggleAuto" class="{"active" if auto_rotate else ""}">Auto-Rotate</button>
  <button id="dirBtn">Direction: {direction.upper()}</button>
  <span id="frameLabel">1/{total}</span>
</div>
<script>
const img = new Image();
img.src = "data:image/png;base64,{b64}";
const cols={cols}, total={total}, fw={fw}, fh={fh};
let idx=0, auto={"true" if auto_rotate else "false"}, dir={step_dir}, dragging=false, startX=0;
const cv=document.getElementById("cv"), ctx=cv.getContext("2d");
function draw() {{
  const c = ((idx % total) + total) % total;
  const sx = (c % cols) * fw, sy = Math.floor(c / cols) * fh;
  ctx.clearRect(0,0,fw,fh);
  ctx.drawImage(img, sx, sy, fw, fh, 0, 0, fw, fh);
  document.getElementById("frameLabel").textContent = (c+1) + "/" + total;
}}
img.onload = draw;
setInterval(() => {{ if (auto && !dragging) {{ idx = (idx + dir + total) % total; draw(); }} }}, 90);
document.getElementById("toggleAuto").onclick = (e) => {{ auto = !auto; e.target.classList.toggle("active", auto); }};
document.getElementById("dirBtn").onclick = (e) => {{ dir *= -1; e.target.textContent = "Direction: " + (dir > 0 ? "CW" : "CCW"); }};
{"const st = document.getElementById('stage'); st.onpointerdown = (e) => { dragging=true; startX=e.clientX; st.setPointerCapture(e.pointerId); }; st.onpointermove = (e) => { if (!dragging) return; const dx = e.clientX - startX; if (Math.abs(dx) >= 12) { idx = (idx + (dx > 0 ? 1 : -1) + total) % total; startX = e.clientX; draw(); } }; st.onpointerup = () => { dragging=false; };" if manual_drag else ""}
</script>
</body>
</html>"""
    return html.encode("utf-8")


def export_rotate360_bundle(
    cutout_frames: list[Image.Image],
    config: RotateConfig,
    palette_override: PaletteSuggestion | None = None,
    progress_cb: Callable[[str, int], None] | None = None,
) -> RotateExportBundle:
    """Render native-res MP4, optional WebM, spritesheet, interactive HTML viewer, and video-wall tiles."""
    if not cutout_frames:
        raise ValueError("cutout_frames cannot be empty for 360 export.")

    # Unified tight crop across sequence so transparent border padding does not shrink product size
    sample_indices = sorted({0, len(cutout_frames) // 4, len(cutout_frames) // 2, (3 * len(cutout_frames)) // 4})
    min_x, min_y = cutout_frames[0].width, cutout_frames[0].height
    max_x, max_y = 0, 0
    for s_idx in sample_indices:
        arr_s = np.array(cutout_frames[s_idx].convert("RGBA"), dtype=np.uint8)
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
            min(cutout_frames[0].width, max_x + pad_c),
            min(cutout_frames[0].height, max_y + pad_c),
        )
        cutout_frames = [fr.crop(crop_box) for fr in cutout_frames]

    if palette_override is not None:
        palette = palette_override
    else:
        _, palette, _ = select_palette_for_product(cutout_frames[0], config.palette)

    full_w, full_h = _resolve_rotate_canvas_size(config)
    wall = config.video_wall
    is_multi_tile = wall.rows > 1 or wall.cols > 1

    # Honor true native resolution (even 4K / multi-screen video walls); only 'preview' caps at 720p
    spec = resolve_encode_spec(
        requested_width=full_w,
        requested_height=full_h,
        quality=config.video_quality,
        fps=config.fps,
        duration_s=config.duration_s,
        compatibility_mode=config.video_compatibility_mode,
    )
    vw, vh = spec.width, spec.height

    bg_plate = render_product_aware_backdrop(
        width=vw,
        height=vh,
        palette=palette,
        focus_center=(vw // 2, int(round(vh * 0.46))),
        effect_type=config.palette.effect_type,
        glow_intensity=config.palette.glow_intensity,
    )

    # Pre-bake shadow once onto static backdrop so 360 frames stream with < 80 MB peak RAM
    fr0 = cutout_frames[0]
    target_h = int(round(vh * 0.62))
    max_w = int(round(vw * 0.72))
    s0 = min(target_h / max(1, fr0.height), max_w / max(1, fr0.width))
    pw0 = max(2, int(round(fr0.width * s0)))
    ph0 = max(2, int(round(fr0.height * s0)))
    px0 = (vw - pw0) // 2
    py0 = int(round((vh - ph0) * 0.46))
    shadow_plan = PlacementPlan(
        x=px0,
        y=py0,
        width=pw0,
        height=ph0,
        shadow_cx=px0 + pw0 // 2,
        shadow_cy=min(vh - 8, py0 + ph0 + max(8, int(round(ph0 * 0.03)))),
        shadow_rx=max(16, int(round(pw0 * 0.42))),
        shadow_ry=max(6, int(round(ph0 * 0.05))),
    )
    bg_with_shadow = (
        _apply_floor_shadow(
            bg_plate,
            plan=shadow_plan,
            shadow_strength=0.70,
            geom_outer=(0, 0, vw, vh),
            back_bottom_y=max(0, shadow_plan.shadow_cy - shadow_plan.shadow_ry * 2),
        )
        if config.shadow
        else bg_plate
    )

    n_keys = len(cutout_frames)
    key_cache: dict[int, np.ndarray] = {}

    def _get_keyframe(k_idx: int) -> np.ndarray:
        # Keep tiny sliding window cache (2 keys) to preserve low RAM while avoiding repeated work
        if k_idx in key_cache:
            return key_cache[k_idx]
        if len(key_cache) >= 2:
            key_cache.clear()
        rendered = _composite_rotation_frame(
            cutout_frames[k_idx],
            bg_with_shadow=bg_with_shadow,
            canvas_w=vw,
            canvas_h=vh,
            palette=palette,
            config=config,
        )
        key_cache[k_idx] = rendered
        return rendered

    # Preview PNG from 0-degree front frame
    frame0_rgb = _get_keyframe(0)
    preview_buf = io.BytesIO()
    Image.fromarray(frame0_rgb, mode="RGB").save(preview_buf, format="PNG")
    preview_png = preview_buf.getvalue()

    def _frames() -> Iterator[np.ndarray]:
        for v_idx in range(spec.total_frames):
            t = v_idx / float(spec.total_frames)
            if config.ease == "smooth":
                t = 0.5 - 0.5 * math.cos(math.pi * t)
            # `cutout_frames` is already ordered according to `config.direction` by RotatorProvider
            k_idx = int(round(t * n_keys)) % n_keys
            yield _get_keyframe(k_idx)

    tile_rects = compute_tile_rects(wall) if is_multi_tile else []
    ssim_thresh = 0.92 if spec.quality == "preview" else (0.97 if max(vw, vh) >= 1080 else 0.95)
    encoded: EncodedVideoResult = stream_encode_video_and_tiles(
        spec=spec,
        frame_generator=_frames,
        tile_rects=tile_rects,
        wall=wall,
        progress_cb=progress_cb,
        verify_ssim_threshold=ssim_thresh,
    )

    # Optional WebM export (transcode from validated master MP4)
    webm_bytes: bytes | None = None
    if config.export_webm:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            raise RuntimeError("ffmpeg binary is required for WebM export.")
        with tempfile.TemporaryDirectory(prefix="sf_rot_webm_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            mp4_tmp = tmp_path / "master.mp4"
            webm_tmp = tmp_path / "master.webm"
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
            if w_proc.returncode != 0 or not webm_tmp.exists() or webm_tmp.stat().st_size == 0:
                err_txt = w_proc.stderr.decode("utf-8", errors="ignore")[:350]
                raise RuntimeError(f"WebM export failed (exit {w_proc.returncode}): {err_txt}")
            webm_bytes = webm_tmp.read_bytes()

    spritesheet_png: bytes | None = None
    spritesheet_json: bytes | None = None
    viewer_html: bytes | None = None
    if config.export_spritesheet or config.export_html_viewer:
        step = max(1, n_keys // 36)
        samples = [
            _composite_rotation_frame(
                cutout_frames[i],
                bg_with_shadow=bg_with_shadow,
                canvas_w=vw,
                canvas_h=vh,
                palette=palette,
                config=config,
            )
            for i in range(0, n_keys, step)
        ][:36]
        spritesheet_png, spritesheet_json = _encode_spritesheet(samples)
        if config.export_html_viewer:
            viewer_html = generate_interactive_html_viewer(
                spritesheet_png,
                json.loads(spritesheet_json.decode("utf-8")),
                manual_drag=config.manual_drag_toggle,
                auto_rotate=True,
                direction=config.direction,
            )

    return RotateExportBundle(
        preview_png=preview_png,
        mp4_bytes=encoded.master_bytes,
        tile_mp4s=encoded.tile_bytes,
        webm_bytes=webm_bytes,
        spritesheet_png=spritesheet_png,
        spritesheet_json=spritesheet_json,
        viewer_html=viewer_html,
        palette=palette,
        master_probe=encoded.master_probe,
        ssim_vs_master=encoded.ssim_vs_master,
        loop_diff_mae=encoded.loop_diff_mae,
    )
