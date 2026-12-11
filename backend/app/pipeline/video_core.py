"""Shared production video rendering, H.264/ffprobe encoding, sub-pixel compositing, and quality gates."""

from __future__ import annotations

import json
import logging
import math
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.core.config import Settings, get_settings
from app.pipeline.videowall import TileRect
from app.schemas.campaign import VideoWallConfig

logger = logging.getLogger(__name__)

VideoQualityPreset = Literal["preview", "standard", "high"]
BT709_RGB_FILTER = "scale=out_color_matrix=bt709:out_range=tv"
BT709_COLOR_FLAGS = ("-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv")


@dataclass(frozen=True)
class VideoEncodeSpec:
    """Validated H.264 output specification with guaranteed even dimensions."""

    width: int
    height: int
    fps: int
    duration_s: float
    total_frames: int
    quality: VideoQualityPreset
    preset: str
    crf: int
    profile: str
    level: str
    pix_fmt: str = "yuv420p"
    compatibility_mode: bool = False

    @property
    def target_duration_s(self) -> float:
        return self.total_frames / float(self.fps)


@dataclass(frozen=True)
class VideoProbeResult:
    """Parsed ffprobe stream & container validation telemetry."""

    width: int
    height: int
    codec_name: str
    profile: str | None
    level: int | None
    pix_fmt: str
    fps: float
    duration_s: float
    bit_rate: int | None
    nb_frames: int | None
    file_bytes: int


@dataclass(frozen=True)
class EncodedVideoResult:
    """Encoded MP4 bytes plus ffprobe metadata and optional tile MP4s."""

    master_bytes: bytes
    master_probe: VideoProbeResult
    tile_bytes: dict[str, bytes]
    tile_probes: dict[str, VideoProbeResult]
    spec: VideoEncodeSpec
    ssim_vs_master: float | None = None
    loop_diff_mae: float | None = None
    alpha_webm_bytes: bytes | None = None
    alpha_mov_bytes: bytes | None = None


def make_even_dim(value: int, minimum: int = 16) -> int:
    """Round an integer pixel dimension to the nearest positive even integer (>= minimum)."""
    v = max(minimum, int(round(value)))
    if v % 2 != 0:
        v = v + 1 if v == minimum else v - 1
    return max(minimum, (v // 2) * 2)


def resolve_encode_spec(
    requested_width: int,
    requested_height: int,
    quality: VideoQualityPreset = "standard",
    fps: int = 30,
    duration_s: float = 10.0,
    compatibility_mode: bool = False,
    crf_override: int | None = None,
    preset_override: str | None = None,
) -> VideoEncodeSpec:
    """Build a strict, even-dimension VideoEncodeSpec without downscaling native targets.

    - preview: caps max edge at 1280px (720p tier), CRF 24, fast preset.
    - standard: native resolution preserved (no downscale), CRF 18, medium preset.
    - high: native resolution preserved (1080p or 4K), CRF 16, slow preset.
    - compatibility_mode: enforces H.264 main profile, level 4.0, <=30 fps for older signage SoCs.
    """
    if requested_width < 16 or requested_height < 16:
        raise ValueError(f"Invalid requested video dimensions: {requested_width}x{requested_height}")
    if fps < 1 or fps > 120:
        raise ValueError(f"Invalid fps={fps}; must be between 1 and 120.")
    if duration_s <= 0.0 or duration_s > 300.0:
        raise ValueError(f"Invalid duration_s={duration_s}; must be in (0, 300].")

    eff_fps = min(fps, 30) if compatibility_mode else int(fps)
    out_w = make_even_dim(requested_width)
    out_h = make_even_dim(requested_height)

    if quality == "preview":
        max_edge = max(out_w, out_h)
        if max_edge > 1280:
            scale = 1280.0 / float(max_edge)
            out_w = make_even_dim(int(round(out_w * scale)))
            out_h = make_even_dim(int(round(out_h * scale)))
        preset = preset_override or "fast"
        crf = crf_override if crf_override is not None else 24
    elif quality == "high":
        preset = preset_override or "slow"
        crf = crf_override if crf_override is not None else 16
    else:  # standard
        preset = preset_override or "medium"
        crf = crf_override if crf_override is not None else 18

    is_4k_tier = max(out_w, out_h) > 1920 or (out_w * out_h) > (1920 * 1080)
    if compatibility_mode:
        profile = "main"
        level = "4.0" if not is_4k_tier else "5.1"
    else:
        profile = "high"
        level = "5.1" if is_4k_tier else ("4.0" if quality == "preview" else "4.2")

    total_frames = max(2, int(round(duration_s * eff_fps)))
    exact_duration = total_frames / float(eff_fps)

    return VideoEncodeSpec(
        width=out_w,
        height=out_h,
        fps=eff_fps,
        duration_s=exact_duration,
        total_frames=total_frames,
        quality=quality,
        preset=preset,
        crf=crf,
        profile=profile,
        level=level,
        compatibility_mode=compatibility_mode,
    )


def estimate_video_metrics(
    width: int,
    height: int,
    quality: VideoQualityPreset = "standard",
    duration_s: float = 10.0,
    fps: int = 30,
    compatibility_mode: bool = False,
) -> dict[str, float | int | str]:
    """Estimate final H.264 file size (MB) and CPU render time (s) for UI preview."""
    spec = resolve_encode_spec(
        requested_width=width,
        requested_height=height,
        quality=quality,
        fps=fps,
        duration_s=duration_s,
        compatibility_mode=compatibility_mode,
    )
    pixels = spec.width * spec.height
    # Empirical H.264 signage loop bits-per-pixel-frame calibrated to CRF 16/18/24
    bpp = {16: 0.085, 18: 0.055, 24: 0.025}.get(spec.crf, 0.055)
    est_kbps = (pixels * bpp * spec.fps) / 1000.0
    est_size_mb = round((est_kbps * 1000.0 / 8.0) * spec.duration_s / (1024 * 1024), 2)

    preset_factor = {"fast": 0.45, "medium": 0.85, "slow": 1.65}.get(spec.preset, 1.0)
    pixel_scale = pixels / float(1920 * 1080)
    est_render_s = round(max(1.5, (spec.total_frames / 30.0) * 1.45 * pixel_scale * preset_factor), 1)

    return {
        "width": spec.width,
        "height": spec.height,
        "fps": spec.fps,
        "duration_s": round(spec.duration_s, 2),
        "crf": spec.crf,
        "preset": spec.preset,
        "profile": spec.profile,
        "level": spec.level,
        "estimated_size_mb": est_size_mb,
        "estimated_render_s": est_render_s,
    }


def apply_tpdf_dither(arr_float: np.ndarray, seed: int = 42, lsb_amplitude: float = 1.6) -> np.ndarray:
    """Quantize a float32 [0..255] image using triangular PDF dithering to eliminate gradient banding.

    `lsb_amplitude` of 1.6 (~0.6% of 255) removes 8-bit & yuv420p contour steps cleanly.
    """
    rng = np.random.default_rng(seed=seed)
    h, w = arr_float.shape[:2]
    u1 = rng.uniform(-0.5, 0.5, size=(h, w, 1)).astype(np.float32)
    u2 = rng.uniform(-0.5, 0.5, size=(h, w, 1)).astype(np.float32)
    dither = (u1 + u2) * float(lsb_amplitude)
    return np.clip(np.round(arr_float + dither), 0.0, 255.0).astype(np.uint8)


def defringe_cutout_rgba(cutout_rgba: Image.Image) -> Image.Image:
    """Remove 1-2px background halo fringes around semi-transparent product edges."""
    arr = np.array(cutout_rgba.convert("RGBA"), dtype=np.uint8)
    alpha = arr[..., 3]
    solid = alpha >= 235
    if not np.any(solid):
        return cutout_rgba.convert("RGBA")

    fg_rgb = arr[..., :3].copy()
    dilated = cv2.dilate(fg_rgb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    fringe = (alpha > 0) & (~solid)
    if np.any(fringe):
        arr[..., :3] = np.where(fringe[..., None], dilated, fg_rgb)
    return Image.fromarray(arr, mode="RGBA")


def prepare_premultiplied_supersampled_sprite(
    cutout_rgba: Image.Image,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """Prepare a 2x supersampled premultiplied-alpha RGB+A float32 sprite in [0..1] range.

    Prevents dark outline bleeding and double-resampling blur during sub-pixel affine animation.
    """
    clean = defringe_cutout_rgba(cutout_rgba)
    sw2 = max(4, target_w * 2)
    sh2 = max(4, target_h * 2)
    pad = max(16, int(round(max(sw2, sh2) * 0.06)))

    rgba_2x = np.array(clean.resize((sw2, sh2), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    padded = cv2.copyMakeBorder(rgba_2x, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0.0, 0.0, 0.0, 0.0))
    # Premultiply RGB by alpha so linear/cubic interpolation never pulls transparent black
    padded[..., :3] *= padded[..., 3:4]
    return padded


def composite_subpixel_premul_sprite(
    canvas_rgb_f32: np.ndarray,
    sprite_2x_premul_rgba: np.ndarray,
    cx: float,
    cy: float,
    scale: float = 1.0,
    angle_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """Project the premultiplied sprite into the canvas at a subpixel position.

    Modifies only the tight bounding ROI around the sprite; never rounds center position to int.
    """
    h, w = canvas_rgb_f32.shape[:2]
    sh2, sw2 = sprite_2x_premul_rgba.shape[:2]

    eff_scale = 0.5 * float(scale)
    out_w = sw2 * eff_scale
    out_h = sh2 * eff_scale
    rad = math.radians(abs(angle_deg))
    rot_w = out_w * math.cos(rad) + out_h * math.sin(rad)
    rot_h = out_w * math.sin(rad) + out_h * math.cos(rad)
    yaw = math.radians(yaw_deg)
    perspective_pad = 1.0 / (1.0 - abs(math.sin(yaw)) / 3.0)
    rot_w *= perspective_pad
    rot_h *= perspective_pad

    rx0 = max(0, int(math.floor(cx - rot_w * 0.5)) - 2)
    ry0 = max(0, int(math.floor(cy - rot_h * 0.5)) - 2)
    rx1 = min(w, int(math.ceil(cx + rot_w * 0.5)) + 2)
    ry1 = min(h, int(math.ceil(cy + rot_h * 0.5)) + 2)
    roi_w = rx1 - rx0
    roi_h = ry1 - ry0
    if roi_w <= 0 or roi_h <= 0:
        return canvas_rgb_f32

    # Single affine matrix from 2x padded sprite center -> exact sub-pixel destination inside ROI
    src_cx = (sw2 - 1) * 0.5
    src_cy = (sh2 - 1) * 0.5
    dst_cx = cx - rx0
    dst_cy = cy - ry0

    theta = math.radians(angle_deg)
    a = eff_scale * math.cos(theta)
    b = eff_scale * math.sin(theta)
    # OpenCV affine: x' = a*x + b*y + tx, y' = -b*x + a*y + ty for CCW positive angle
    tx = dst_cx - (a * src_cx + b * src_cy)
    ty = dst_cy - (-b * src_cx + a * src_cy)
    mat = np.array([[a, b, tx], [-b, a, ty]], dtype=np.float32)

    interp = cv2.INTER_AREA if (abs(angle_deg) < 1e-4 and eff_scale <= 0.75) else cv2.INTER_CUBIC
    if abs(yaw) > 1e-5:
        corners = np.array([[0, 0], [sw2 - 1, 0], [sw2 - 1, sh2 - 1], [0, sh2 - 1]], dtype=np.float32)
        centered = corners - np.array([src_cx, src_cy], dtype=np.float32)
        focal = 1.5 * sw2
        depth_scale = focal / (focal - centered[:, 0] * math.sin(yaw))
        centered[:, 0] *= math.cos(yaw)
        projected = (centered * depth_scale[:, None]) @ mat[:, :2].T
        projected += (dst_cx, dst_cy)
        transform = cv2.getPerspectiveTransform(corners, projected.astype(np.float32))
        warped = cv2.warpPerspective(sprite_2x_premul_rgba, transform, (roi_w, roi_h), flags=cv2.INTER_CUBIC)
    else:
        warped = cv2.warpAffine(sprite_2x_premul_rgba, mat, (roi_w, roi_h), flags=interp)

    alpha = np.clip(warped[..., 3:4], 0.0, 1.0)
    premul_rgb = np.minimum(np.clip(warped[..., :3], 0.0, 1.0) * 255.0, alpha * 255.0)
    roi_bg = canvas_rgb_f32[ry0:ry1, rx0:rx1]
    canvas_rgb_f32[ry0:ry1, rx0:rx1] = roi_bg * (1.0 - alpha) + premul_rgb
    return canvas_rgb_f32


def render_supersampled_text_overlay(
    width: int,
    height: int,
    text: str,
    font_loader: Callable[[int], ImageFont.FreeTypeFont | ImageFont.ImageFont],
    font_size_px: int,
    tx: float,
    ty: float,
    color_rgb: tuple[int, int, int],
    alpha: int = 242,
    supersample: int = 2,
) -> np.ndarray:
    """Render 2x supersampled crisp caption overlay and return premultiplied float32 RGBA [0..1]."""
    ss = max(1, supersample)
    pad = max(8, font_size_px // 2)
    dummy = Image.new("RGBA", (8, 8))
    d_draw = ImageDraw.Draw(dummy)
    font_ss = font_loader(font_size_px * ss)
    bbox = d_draw.textbbox((0, 0), text, font=font_ss)
    tw_ss = max(4, bbox[2] - bbox[0] + pad * 2 * ss)
    th_ss = max(4, bbox[3] - bbox[1] + pad * 2 * ss)

    ov_ss = Image.new("RGBA", (tw_ss, th_ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov_ss)
    draw.text((pad * ss - bbox[0], pad * ss - bbox[1]), text, fill=(*color_rgb, alpha), font=font_ss)

    down_w = max(2, int(round(tw_ss / ss)))
    down_h = max(2, int(round(th_ss / ss)))
    ov = ov_ss.resize((down_w, down_h), Image.Resampling.LANCZOS)
    arr = np.array(ov, dtype=np.float32) / 255.0
    arr[..., :3] *= arr[..., 3:4]
    return arr  # caller pastes near (tx - pad, ty - pad)


def _parse_r_frame_rate(rate_str: str | None) -> float:
    if not rate_str:
        return 0.0
    if "/" in rate_str:
        num_s, den_s = rate_str.split("/", 1)
        den = float(den_s) if float(den_s) != 0 else 1.0
        return float(num_s) / den
    return float(rate_str)


def validate_mp4_with_ffprobe(
    mp4_path: Path,
    expected_width: int,
    expected_height: int,
    expected_fps: int,
    expected_duration_s: float,
    max_duration_drift_s: float = 0.1,
) -> VideoProbeResult:
    """Run ffprobe on an encoded MP4 and raise RuntimeError if any stream invariant fails."""
    if not mp4_path.exists():
        raise RuntimeError(f"Encoded video file is missing: {mp4_path}")
    file_bytes = mp4_path.stat().st_size
    if file_bytes <= 0:
        raise RuntimeError(f"Encoded video file is empty (0 bytes): {mp4_path}")

    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise RuntimeError("ffprobe binary is not installed or not found on PATH for video validation.")

    proc = subprocess.run(
        [
            ffprobe_bin,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed (exit {proc.returncode}) on {mp4_path.name}: {proc.stderr[:400]}")

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {mp4_path.name}: {exc}") from exc

    v_streams = [s for s in payload.get("streams", []) if s.get("codec_type") == "video"]
    if not v_streams:
        raise RuntimeError(f"No video stream found in {mp4_path.name}.")

    st = v_streams[0]
    fmt = payload.get("format", {})
    w = int(st.get("width", 0))
    h = int(st.get("height", 0))
    codec = str(st.get("codec_name", ""))
    pix_fmt = str(st.get("pix_fmt", ""))
    fps_val = _parse_r_frame_rate(st.get("r_frame_rate"))
    duration_val = float(fmt.get("duration") or st.get("duration") or 0.0)

    if w % 2 != 0 or h % 2 != 0:
        raise RuntimeError(f"Video dimensions must be even, got {w}x{h}.")
    if w != expected_width or h != expected_height:
        raise RuntimeError(
            f"Video resolution mismatch in {mp4_path.name}: expected {expected_width}x{expected_height}, got {w}x{h}."
        )
    if codec != "h264":
        raise RuntimeError(f"Expected H.264 codec in {mp4_path.name}, got '{codec}'.")
    if pix_fmt != "yuv420p":
        raise RuntimeError(f"Expected yuv420p pixel format in {mp4_path.name}, got '{pix_fmt}'.")
    if abs(fps_val - float(expected_fps)) > 0.5:
        raise RuntimeError(f"FPS mismatch in {mp4_path.name}: expected {expected_fps}, got {fps_val:.3f}.")
    if abs(duration_val - expected_duration_s) > max_duration_drift_s:
        raise RuntimeError(
            f"Duration mismatch in {mp4_path.name}: expected {expected_duration_s:.3f}s, got {duration_val:.3f}s."
        )

    bit_rate = int(fmt["bit_rate"]) if fmt.get("bit_rate") else None
    nb_frames = int(st["nb_frames"]) if st.get("nb_frames") else None
    return VideoProbeResult(
        width=w,
        height=h,
        codec_name=codec,
        profile=st.get("profile"),
        level=int(st["level"]) if st.get("level") is not None else None,
        pix_fmt=pix_fmt,
        fps=round(fps_val, 3),
        duration_s=round(duration_val, 4),
        bit_rate=bit_rate,
        nb_frames=nb_frames,
        file_bytes=file_bytes,
    )


def decode_video_frame_rgb(mp4_path: Path, frame_index: int = 0) -> np.ndarray:
    """Decode a single frame cleanly via OpenCV VideoCapture for SSIM/loop verification."""
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open encoded video for quality check: {mp4_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_index))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            raise RuntimeError(f"Unable to decode frame {frame_index} from {mp4_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def compute_full_frame_ssim(ref_rgb: np.ndarray, dec_rgb: np.ndarray) -> float:
    """Compute Wang et al. (2004) luminance SSIM between a master RGB frame and decoded MP4 frame."""
    if ref_rgb.shape[:2] != dec_rgb.shape[:2]:
        raise ValueError(f"Frame shape mismatch for SSIM: {ref_rgb.shape[:2]} vs {dec_rgb.shape[:2]}")
    g1 = cv2.cvtColor(ref_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    g2 = cv2.cvtColor(dec_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(g1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(g2, (11, 11), 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    s1 = cv2.GaussianBlur(g1 * g1, (11, 11), 1.5) - mu1_sq
    s2 = cv2.GaussianBlur(g2 * g2, (11, 11), 1.5) - mu2_sq
    s12 = cv2.GaussianBlur(g1 * g2, (11, 11), 1.5) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * s12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (s1 + s2 + c2)
    return float(np.clip(np.mean(num / np.maximum(den, 1e-12)), 0.0, 1.0))


def video_encode_params(spec: VideoEncodeSpec) -> list[str]:
    """Return H.264 encoder flags shared identically across master and every tile output."""
    params = [
        "-c:v",
        "libx264",
        "-preset",
        spec.preset,
        "-crf",
        str(spec.crf),
        "-profile:v",
        spec.profile,
        "-level:v",
        spec.level,
        "-pix_fmt",
        spec.pix_fmt,
        "-g",
        str(spec.fps),
        "-movflags",
        "+faststart",
    ]
    return params


def stream_encode_video_and_tiles(
    spec: VideoEncodeSpec,
    frame_generator: Callable[[], Iterable[np.ndarray]],
    tile_rects: list[TileRect] | None = None,
    wall: VideoWallConfig | None = None,
    app_settings: Settings | None = None,
    progress_cb: Callable[[str, int], None] | None = None,
    verify_ssim_threshold: float | None = None,
    rgb_to_bt709: bool = False,
) -> EncodedVideoResult:
    """Stream lossless RGB frames via pipe to ffmpeg, enforce ffprobe validation, and check SSIM.

    Never holds all frames in RAM; frees per-frame buffers immediately after piping to stdin.
    Supports optional multi-tile crop from the exact same master frames with identical settings.
    """
    cfg = app_settings or get_settings()
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary is not installed or not found on PATH.")

    scaled_tiles: list[tuple[str, int, int, int, int]] = []
    if tile_rects and wall and (wall.rows > 1 or wall.cols > 1):
        base_w = wall.cols * wall.screen_width + max(0, wall.cols - 1) * wall.bezel_gap_px
        base_h = wall.rows * wall.screen_height + max(0, wall.rows - 1) * wall.bezel_gap_px
        sx = spec.width / float(max(1, base_w))
        sy = spec.height / float(max(1, base_h))
        for rect in tile_rects:
            tw = make_even_dim(int(round(rect.width * sx)))
            th = make_even_dim(int(round(rect.height * sy)))
            tx = min(max(0, int(round(rect.x0 * sx))), max(0, spec.width - tw))
            ty = min(max(0, int(round(rect.y0 * sy))), max(0, spec.height - th))
            scaled_tiles.append((rect.label, tw, th, tx, ty))

    def _run_once(cur_spec: VideoEncodeSpec) -> EncodedVideoResult:
        with tempfile.TemporaryDirectory(prefix="sf_video_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            master_path = tmp_path / "master.mp4"
            stderr_log = tmp_path / "ffmpeg_stderr.log"

            cmd: list[str] = [
                ffmpeg_bin,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{cur_spec.width}x{cur_spec.height}",
                "-r",
                str(cur_spec.fps),
                "-i",
                "-",
            ]
            if cfg.ffmpeg_threads > 0:
                cmd.extend(["-threads", str(cfg.ffmpeg_threads)])

            tile_paths: dict[str, tuple[Path, int, int]] = {}
            enc_flags = video_encode_params(cur_spec)
            if rgb_to_bt709:
                enc_flags.extend(BT709_COLOR_FLAGS)
            if not scaled_tiles:
                if rgb_to_bt709:
                    cmd.extend(["-vf", BT709_RGB_FILTER])
                cmd.extend(enc_flags)
                cmd.append(str(master_path))
            else:
                split_n = 1 + len(scaled_tiles)
                split_lbls = ["[vm]"] + [f"[vt{i}]" for i in range(len(scaled_tiles))]
                split_input = f"[0:v]{BT709_RGB_FILTER},format=yuv420p," if rgb_to_bt709 else "[0:v]"
                filters = [f"{split_input}split={split_n}{''.join(split_lbls)}"]
                out_lbls: list[tuple[str, str, int, int]] = []
                for i, (lbl, tw, th, tx, ty) in enumerate(scaled_tiles):
                    ol = f"[ot{i}]"
                    out_lbls.append((lbl, ol, tw, th))
                    filters.append(f"[vt{i}]crop={tw}:{th}:{tx}:{ty}{ol}")
                cmd.extend(["-filter_complex", ";".join(filters)])
                cmd.extend(["-map", "[vm]", *enc_flags, str(master_path)])
                for lbl, ol, tw, th in out_lbls:
                    tp = tmp_path / f"{lbl}.mp4"
                    tile_paths[lbl] = (tp, tw, th)
                    cmd.extend(["-map", ol, *enc_flags, str(tp)])

            logger.info("Executing ffmpeg (%dx%d %s crf=%d %s): %s",
                        cur_spec.width, cur_spec.height, cur_spec.preset, cur_spec.crf,
                        cur_spec.profile, " ".join(cmd))

            first_ref: np.ndarray | None = None
            last_ref: np.ndarray | None = None
            written_count = 0

            with stderr_log.open("wb") as err_fh:
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.DEVNULL,
                        stderr=err_fh,
                    )
                except OSError as spawn_exc:
                    raise RuntimeError(f"Failed to launch ffmpeg binary '{ffmpeg_bin}': {spawn_exc}") from spawn_exc
                assert proc.stdin is not None
                try:
                    for frame_idx, frame_rgb in enumerate(frame_generator()):
                        if frame_rgb.shape[:2] != (cur_spec.height, cur_spec.width):
                            raise RuntimeError(
                                f"Generated frame {frame_idx} shape {frame_rgb.shape[:2]} != {(cur_spec.height, cur_spec.width)}"
                            )
                        contig = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
                        if frame_idx == 0:
                            first_ref = contig.copy()
                        if frame_idx == cur_spec.total_frames - 1:
                            last_ref = contig.copy()

                        try:
                            proc.stdin.write(memoryview(contig).cast("B"))
                        except BrokenPipeError as pipe_exc:
                            raise RuntimeError(
                                "ffmpeg closed stdin unexpectedly while streaming frames."
                            ) from pipe_exc
                        written_count += 1
                        if progress_cb and (frame_idx % max(1, cur_spec.total_frames // 6) == 0):
                            pct = int(round(((frame_idx + 1) / float(cur_spec.total_frames)) * 75))
                            progress_cb("render", pct)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=5)
                    except Exception:
                        pass
                    err_txt = stderr_log.read_text(encoding="utf-8", errors="ignore").strip()
                    raise RuntimeError(
                        f"Video frame streaming failed at frame {written_count}/{cur_spec.total_frames}: {err_txt[-500:]}"
                    )

                try:
                    proc.stdin.close()
                except Exception:
                    pass

                if progress_cb:
                    progress_cb("encode", 82)

                try:
                    rc = proc.wait(timeout=cfg.ffmpeg_timeout_seconds)
                except subprocess.TimeoutExpired as to_exc:
                    proc.kill()
                    proc.wait(timeout=5)
                    raise RuntimeError(
                        f"ffmpeg timed out after {cfg.ffmpeg_timeout_seconds}s encoding {cur_spec.width}x{cur_spec.height}."
                    ) from to_exc

                if rc != 0:
                    err_txt = stderr_log.read_text(encoding="utf-8", errors="ignore").strip()
                    raise RuntimeError(
                        f"ffmpeg exited with code {rc}: {err_txt[-600:] if err_txt else 'no stderr output'}"
                    )

            if written_count != cur_spec.total_frames:
                raise RuntimeError(
                    f"Frame count mismatch: streamed {written_count}, expected {cur_spec.total_frames}."
                )

            if progress_cb:
                progress_cb("validate", 92)

            master_probe = validate_mp4_with_ffprobe(
                master_path,
                expected_width=cur_spec.width,
                expected_height=cur_spec.height,
                expected_fps=cur_spec.fps,
                expected_duration_s=cur_spec.target_duration_s,
                max_duration_drift_s=cfg.video_max_duration_drift_s,
            )

            tile_probes: dict[str, VideoProbeResult] = {}
            tile_bytes: dict[str, bytes] = {}
            for lbl, (tp, tw, th) in tile_paths.items():
                tile_probes[lbl] = validate_mp4_with_ffprobe(
                    tp,
                    expected_width=tw,
                    expected_height=th,
                    expected_fps=cur_spec.fps,
                    expected_duration_s=cur_spec.target_duration_s,
                    max_duration_drift_s=cfg.video_max_duration_drift_s,
                )
                tile_bytes[lbl] = tp.read_bytes()

            # Quality gates: SSIM vs master + loop continuity
            ssim_val: float | None = None
            loop_mae: float | None = None
            if first_ref is not None:
                dec_0 = decode_video_frame_rgb(master_path, 0)
                ssim_val = round(compute_full_frame_ssim(first_ref, dec_0), 4)
                eff_thresh = verify_ssim_threshold
                if eff_thresh is None and cur_spec.quality != "preview":
                    eff_thresh = cfg.video_ssim_threshold_1080p if max(cur_spec.width, cur_spec.height) >= 1080 else 0.95
                if eff_thresh is not None and ssim_val < eff_thresh:
                    raise RuntimeError(
                        f"Encoded video quality below SSIM threshold ({ssim_val:.4f} < {eff_thresh:.2f})."
                    )
                if last_ref is not None:
                    loop_mae = round(float(np.mean(np.abs(last_ref.astype(np.float32) - first_ref.astype(np.float32)))), 3)

            if progress_cb:
                progress_cb("complete", 100)

            return EncodedVideoResult(
                master_bytes=master_path.read_bytes(),
                master_probe=master_probe,
                tile_bytes=tile_bytes,
                tile_probes=tile_probes,
                spec=cur_spec,
                ssim_vs_master=ssim_val,
                loop_diff_mae=loop_mae,
            )

    attempts = max(1, 1 + cfg.ffmpeg_max_retries)
    last_exc: Exception | None = None
    cur_spec = spec
    for attempt in range(attempts):
        try:
            return _run_once(cur_spec)
        except Exception as exc:
            last_exc = exc
            logger.warning("Video encode attempt %d/%d failed: %s", attempt + 1, attempts, exc)
            # If High profile/level failed and compatibility fallback is enabled, retry in Main L4.0
            if (
                attempt + 1 < attempts
                and cfg.video_compatibility_fallback
                and not cur_spec.compatibility_mode
            ):
                logger.info("Retrying encode with H.264 compatibility mode (Main Profile L4.0, <=30 fps)...")
                cur_spec = resolve_encode_spec(
                    requested_width=spec.width,
                    requested_height=spec.height,
                    quality=spec.quality,
                    fps=min(spec.fps, 30),
                    duration_s=spec.duration_s,
                    compatibility_mode=True,
                )
            else:
                time.sleep(0.2)

    assert last_exc is not None
    raise last_exc


def verify_tile_mp4s_reassemble(
    master_mp4_bytes: bytes,
    tile_mp4_bytes: dict[str, bytes],
    wall: VideoWallConfig,
    frame_index: int = 0,
    min_ssim: float = 0.96,
) -> float:
    """Decode master + tiles at `frame_index`, reassemble bezel-compensated canvas, and check SSIM."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        m_path = tmp / "master.mp4"
        m_path.write_bytes(master_mp4_bytes)
        master_frame = decode_video_frame_rgb(m_path, frame_index)
        mh, mw = master_frame.shape[:2]

        base_w = wall.cols * wall.screen_width + max(0, wall.cols - 1) * wall.bezel_gap_px
        base_h = wall.rows * wall.screen_height + max(0, wall.rows - 1) * wall.bezel_gap_px
        sx = mw / float(max(1, base_w))
        sy = mh / float(max(1, base_h))

        reassembled = master_frame.copy()
        for r in range(wall.rows):
            for c in range(wall.cols):
                lbl = f"tile_r{r + 1}_c{c + 1}"
                if lbl not in tile_mp4_bytes:
                    raise AssertionError(f"Missing tile MP4 '{lbl}' for reassembly check.")
                tp = tmp / f"{lbl}.mp4"
                tp.write_bytes(tile_mp4_bytes[lbl])
                t_frame = decode_video_frame_rgb(tp, frame_index)
                th, tw = t_frame.shape[:2]
                x0 = c * (wall.screen_width + wall.bezel_gap_px)
                y0 = r * (wall.screen_height + wall.bezel_gap_px)
                tx = min(max(0, int(round(x0 * sx))), max(0, mw - tw))
                ty = min(max(0, int(round(y0 * sy))), max(0, mh - th))
                reassembled[ty : ty + th, tx : tx + tw] = t_frame

        score = compute_full_frame_ssim(master_frame, reassembled)
        if score < min_ssim:
            raise AssertionError(f"Reassembled tile SSIM ({score:.4f}) fell below {min_ssim:.2f}.")
        return score
