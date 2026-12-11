"""Black/dark-background video keyer and 3D SpaceFrame video-in-box compositor."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.core.config import get_settings

from app.pipeline.compositor import (
    PlacementPlan,
    _apply_floor_reflection,
    _apply_floor_shadow,
    resolve_hybrid_palette,
)
from app.pipeline.cutout import clean_cutout_edges, get_rembg_session
from app.pipeline.effects import render_procedural_effect
from app.pipeline.palette import apply_product_rim_light
from app.pipeline.video import _apply_premul_caption_2x
from app.pipeline.video_core import (
    BT709_COLOR_FLAGS,
    BT709_RGB_FILTER,
    EncodedVideoResult,
    resolve_encode_spec,
    stream_encode_video_and_tiles,
)
from app.pipeline.video_matte import (
    recover_video_effects, repair_subject_keyframes, stabilize_subject_mask, video_shot_boundaries,
)
from app.pipeline.video_preserved import _screen_recess_shade, _screen_source_info, export_preserved_video
from app.pipeline.video_subject_framing import SubjectMotion
from app.schemas.job import RenderSettings, VideoItemOptions
from app.schemas.palette import PaletteSuggestion
from app.templates.generator import (
    build_spaceframe_template_with_backdrop,
    compute_video_geometry,
)
from app.templates.specs import get_canvas_size, hex_to_rgb

logger = logging.getLogger(__name__)

_VIDEO_EXTS = (".mp4", ".mov", ".webm")
_DARK_CHAMBER_COLOR = "#141A25"


def is_video_asset(filename: str | None, content_type: str | None = None) -> bool:
    """Return True when filename or MIME type represents a supported video upload."""
    fn = (filename or "").lower().strip()
    ct = (content_type or "").lower().strip()
    return fn.endswith(_VIDEO_EXTS) or ct.startswith("video/")


def extract_video_frames_with_fps(
    video_bytes: bytes,
    max_frames: int = 900,
    max_edge: int | None = None,
) -> tuple[list[np.ndarray], int]:
    """Decode an uploaded MP4/MOV/WEBM clip into RGB numpy frames plus rounded FPS."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        tmp.write(video_bytes)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            raise ValueError("Unable to open uploaded video clip.")
        try:
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            fps = max(15, min(60, int(round(raw_fps if raw_fps > 1.0 else 30.0))))
            frames: list[np.ndarray] = []
            while len(frames) < min(max_frames, 30 * fps):
                ok, bgr = cap.read()
                if not ok:
                    break
                h, w = bgr.shape[:2]
                if max_edge is not None and max(h, w) > max_edge:
                    scale = max_edge / max(h, w)
                    bgr = cv2.resize(bgr, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()

    if not frames:
        raise ValueError("Uploaded video contains no readable frames.")
    return frames, fps


def detect_dark_background(sample_frames_rgb: list[np.ndarray]) -> tuple[bool, np.ndarray]:
    """Inspect outer perimeter border pixels to detect a dark/black studio backdrop."""
    border_pixels: list[np.ndarray] = []
    for fr in sample_frames_rgb:
        h, w = fr.shape[:2]
        bw = max(6, min(18, w // 24))
        bh = max(6, min(18, h // 24))
        border_pixels.extend(
            [
                fr[:bh, :, :].reshape(-1, 3),
                fr[-bh:, :, :].reshape(-1, 3),
                fr[:, :bw, :].reshape(-1, 3),
                fr[:, -bw:, :].reshape(-1, 3),
            ]
        )
    stacked = np.concatenate(border_pixels, axis=0).astype(np.float32)
    bg_rgb = np.median(stacked, axis=0)
    bg_luma = float(0.299 * bg_rgb[0] + 0.587 * bg_rgb[1] + 0.114 * bg_rgb[2])
    luma_all = 0.299 * stacked[:, 0] + 0.587 * stacked[:, 1] + 0.114 * stacked[:, 2]
    dark_frac = float((luma_all <= 42.0).mean())
    bg_std = float(np.mean(np.std(stacked, axis=0)))
    is_dark = (bg_luma <= 42.0 and dark_frac >= 0.78) or (bg_luma <= 65.0 and bg_std <= 20.0)
    return is_dark, bg_rgb.astype(np.float32)


def _inspect_ad_source(
    path: Path, *, sample_full_clip: bool = False, sample_count: int = 7, sample_max_edge: int | None = None,
) -> tuple[int, float, list[np.ndarray]]:
    """Seek a few frames for automatic routing without decoding the full upload."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("Unable to open uploaded video clip.")
        stream_rate = float(cap.get(cv2.CAP_PROP_FPS))
        rate = stream_rate if np.isfinite(stream_rate) and stream_rate > 0 else 30.0
        fps = max(15, min(60, round(rate)))
        stream_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        count = max(0, int(stream_count)) if np.isfinite(stream_count) else 0
        samples = []
        sampled_count = count if sample_full_clip else min(count, int(rate * 30))
        for i in np.linspace(0, max(0, sampled_count - 1), min(sample_count, max(1, sampled_count)), dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if ok:
                height, width = frame.shape[:2]
                if sample_max_edge and max(height, width) > sample_max_edge:
                    scale = sample_max_edge / max(height, width)
                    frame = cv2.resize(
                        frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                samples.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not samples:
            raise ValueError("Uploaded video contains no readable frames.")
        return fps, count / rate, samples
    finally:
        cap.release()


def _shadow_subject_bounds(alpha: np.ndarray) -> tuple[float, float, float] | None:
    """Locate the solid product for lighting without tracking detached smoke and particles."""
    height, width = alpha.shape
    scale = min(1.0, 240 / max(height, width))
    sample_w, sample_h = max(1, round(width * scale)), max(1, round(height * scale))
    sample = cv2.resize(alpha, (sample_w, sample_h), interpolation=cv2.INTER_AREA)
    count, _, stats, centroids = cv2.connectedComponentsWithStats((sample >= 200).astype(np.uint8))
    if count < 2:
        return None
    primary = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    _, top, subject_w, subject_h, _ = stats[primary]
    return (
        float(centroids[primary, 0]) * width / sample_w,
        subject_w * width / sample_w,
        (top + subject_h) * height / sample_h,
    )


def key_dark_background_frame(
    frame_rgb: np.ndarray,
    bg_rgb: np.ndarray,
    low_thresh: float = 14.0,
    high_thresh: float = 64.0,
    preserve_effects: bool = False,
    *,
    background_threshold: float = 22.0,
    seal_gaps: int = 0,
) -> Image.Image:
    """Remove exterior dark/black background and smooth glow halos while keeping interior subject details 100% solid."""
    h, w = frame_rgb.shape[:2]
    f = frame_rgb.astype(np.float32)
    diff_vec = f - bg_rgb[None, None, :]
    dist = np.linalg.norm(np.maximum(diff_vec, 0.0), axis=2)
    max_c = np.max(np.abs(diff_vec), axis=2)
    sig = 0.65 * dist + 0.35 * max_c

    # 1. Border-connected exterior background flood fill so enclosed dark body details
    #    (eyes, open mouth, black tiger stripes, dark chest/belly) NEVER become transparent holes.
    visible = (sig > background_threshold).astype(np.uint8)
    if seal_gaps:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (seal_gaps, seal_gaps))
        visible = cv2.morphologyEx(visible, cv2.MORPH_CLOSE, kernel)
    bg_candidate = 1 - visible
    padded = np.pad(bg_candidate, ((1, 1), (1, 1)), mode="constant", constant_values=1)
    ff_mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 2, flags=4)
    ext_bg = (padded[1:-1, 1:-1] == 2)

    # 2. Remove stray distant watermarks / compression confetti while keeping hero object & nearby sparks
    raw_fg = ~ext_bg
    max_rgb = np.max(f, axis=2)
    if not preserve_effects:
        num_lbl, labels, stats, centroids = cv2.connectedComponentsWithStats(raw_fg.astype(np.uint8), connectivity=8)
        if num_lbl > 1:
            areas = stats[:, cv2.CC_STAT_AREA]
            hero_lbl = int(np.argmax(areas[1:])) + 1
            hero_radius = 0.65 * max(stats[hero_lbl, cv2.CC_STAT_WIDTH], stats[hero_lbl, cv2.CC_STAT_HEIGHT])
            offsets = centroids - centroids[hero_lbl]
            nearby = np.sum(offsets * offsets, axis=1) <= hero_radius ** 2
            keep = (areas >= max(260, int(h * w * 0.002))) | ((areas >= 48) & nearby)
            bright_labels = labels[max_rgb >= 180.0]
            keep[bright_labels] |= ((areas >= 14) & nearby)[bright_labels]
            keep[hero_lbl] = True
            keep[0] = False
            raw_fg = keep[labels]

    # 3. Preserve ALL interior subject pixels (including black tiger stripes, dark fur, dark shell,
    #    eyes) at 100% opacity and original RGB! Only pixels within ~2.5px of the exterior background
    #    boundary or in unenclosed faint outer glow halos are feathered.
    closed_fg = cv2.morphologyEx(raw_fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8))
    dist_inside = cv2.distanceTransform(closed_fg, cv2.DIST_L2, 5)
    core_opaque = ((dist_inside >= 2.5) & raw_fg) | ((sig >= 78.0) & raw_fg)

    t = np.clip((sig - low_thresh) / max(1.0, high_thresh - low_thresh), 0.0, 1.0)
    luma_alpha = t * t * (3.0 - 2.0 * t)

    dist_from_fg = cv2.distanceTransform((~raw_fg).astype(np.uint8), cv2.DIST_L2, 5)
    near_glow = dist_from_fg <= 14.0

    chroma = max_rgb - np.min(f, axis=2)
    warm_glow = (chroma >= 26.0) & (max_rgb >= 72.0) & (f[..., 0] >= f[..., 2]) & (~core_opaque)
    outer_dim = (~core_opaque) & (max_rgb < 72.0)

    soft_a = np.where(
        warm_glow,
        np.clip((sig - 22.0) / 88.0, 0.0, 0.92),
        np.where(outer_dim, luma_alpha * 0.25, luma_alpha),
    ).astype(np.float32)

    alpha = np.where(
        core_opaque,
        1.0,
        np.where(raw_fg, np.maximum(soft_a, np.clip(dist_inside / 2.5, 0.0, 1.0)), np.where(near_glow, soft_a * 0.75, 0.0)),
    ).astype(np.float32)

    alpha_blur = cv2.GaussianBlur(alpha, (3, 3), 0)
    alpha = np.where(core_opaque, 1.0, alpha_blur)
    alpha = np.where((dist_from_fg > 14.0) & (~raw_fg), 0.0, alpha)
    if seal_gaps:
        # The gap seal restores dark body detail, but its synthetic boundary
        # can leave a black halo around luminous fur and whiskers.
        sigma = max(0.8, seal_gaps * 0.12)
        feathered = cv2.GaussianBlur(alpha, (0, 0), sigmaX=sigma)
        alpha = np.minimum(alpha, feathered)
    if preserve_effects:
        alpha = np.maximum(alpha, luma_alpha)

    # Only unmix translucent outer edge pixels; keep all interior pixels 100% original RGB
    border_band = (~core_opaque) & (alpha > 0.03)
    fg = f.copy()
    floor_min = np.where(warm_glow[border_band], 0.45, 0.72)[..., None]
    a_safe = np.maximum(alpha[border_band][..., None], floor_min)
    unmixed = (f[border_band] - bg_rgb[None, :] * (1.0 - alpha[border_band][..., None])) / a_safe
    fg[border_band] = np.clip(unmixed, 0.0, 255.0)

    rgba = np.dstack(
        [
            np.clip(fg, 0.0, 255.0).astype(np.uint8),
            np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8),
        ]
    )
    return Image.fromarray(rgba, mode="RGBA")


def _replacement_cutout(frame: np.ndarray, background_rgb: np.ndarray) -> Image.Image:
    # Retain dim highlights and enclosed black details as well as solid subjects.
    pure_black = background_rgb.max() < 8
    gap_width = 0.038 if pure_black else 0.016
    return key_dark_background_frame(
        frame, background_rgb, low_thresh=7.0, high_thresh=45.0, preserve_effects=True,
        background_threshold=4.0 if pure_black else 8.0,
        seal_gaps=max(3, round(min(frame.shape[:2]) * gap_width) | 1),
    )


def _detect_isolated_black_backdrop(
    samples: list[np.ndarray], *, minimum_matching_fraction: float = 0.76,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Recognize a flat neutral backdrop across the clip, including inside its outer borders."""
    dark, background = detect_dark_background(samples)
    if not dark or background.max() > 36 or np.ptp(background) > 14:
        return None

    matching_frames = 0
    subjects = []
    for frame in samples:
        height, width = frame.shape[:2]
        dy, dx = max(1, round(height * 0.055)), max(1, round(width * 0.055))
        deviation = np.max(np.abs(frame.astype(np.float32) - background), axis=2)
        close = deviation <= 8
        # Three sides must agree beyond the outermost pixels. Black letterbox
        # bars alone cannot make a finished ad look like an isolated subject.
        edges = (close[dy, :], close[-dy - 1, :], close[:, dx], close[:, -dx - 1])
        if close.mean() < 0.28 or sum(edge.mean() >= 0.66 for edge in edges) < 3:
            continue
        matching_frames += 1
        foreground = float((deviation >= 24).mean())
        if foreground >= 0.004:
            subjects.append((foreground, frame))

    if matching_frames < minimum_matching_fraction * len(samples) or len(subjects) < 0.55 * len(samples):
        return None
    subjects.sort(key=lambda subject: subject[0])
    return subjects[len(subjects) // 2][1], background


def choose_automatic_video_options(video_bytes: bytes, settings: RenderSettings) -> VideoItemOptions:
    """Preserve finished videos and pick a contrasting chamber color for black backdrops."""
    with tempfile.TemporaryDirectory(prefix="sf_auto_scene_") as tmp:
        source = Path(tmp) / "source"
        source.write_bytes(video_bytes)
        _, _, samples = _inspect_ad_source(
            source, sample_full_clip=True, sample_count=13, sample_max_edge=400,
        )
    detected = _detect_isolated_black_backdrop(samples)
    if detected is None:
        return VideoItemOptions(source_type="normal")
    frame, background = detected
    palette_settings = settings.model_copy(update={
        "background_config": settings.background_config.model_copy(update={"mode": "auto", "strategy": "auto"}),
    })
    cutout = _replacement_cutout(frame, background)
    palette, _ = resolve_hybrid_palette(cutout, palette_settings)
    if palette is None:
        return VideoItemOptions(source_type="black_background", background_color="#203849")

    # Keep the palette hue in a subdued wall finish, with a lighter chamber for
    # dark subjects and a darker chamber for bright subjects.
    pixels = np.asarray(cutout)
    foreground = pixels[pixels[..., 3] >= 128, :3].astype(np.float32)
    luma_weights = np.array([0.2126, 0.7152, 0.0722])
    luma = float(np.median(np.sum(foreground * luma_weights, axis=1))) if foreground.size else 128.0
    if luma <= 24 and background.max() <= 8:
        # A bright wall washes out the low-key lighting of illuminated outlines.
        return VideoItemOptions(source_type="black_background", background_color=_DARK_CHAMBER_COLOR)
    wall_luma = 140 + 0.32 * luma if luma <= 104 else 48 + 0.10 * (luma - 104)
    tint = np.array(hex_to_rgb(palette.bg_color_1), dtype=np.float32)
    tint_scale = min(3.0, 40.0 / max(1.0, float(np.ptp(tint))))
    wall = np.clip(np.rint(wall_luma + (tint - np.sum(tint * luma_weights)) * tint_scale), 0, 255).astype(int)
    return VideoItemOptions(
        source_type="black_background",
        background_color="#{:02X}{:02X}{:02X}".format(*wall),
    )


def _stream_black_cutouts(
    video_bytes: bytes, size: tuple[int, int], fps: int, frame_count: int, background_rgb: np.ndarray,
) -> Iterator[Image.Image]:
    """Decode at the export rate and keep only one keyed frame in memory."""
    width, height = size
    frame_bytes = width * height * 3
    with tempfile.TemporaryDirectory(prefix="sf_black_") as tmp:
        source = Path(tmp) / "source"
        source.write_bytes(video_bytes)
        with tempfile.TemporaryFile() as errors, subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(source),
                "-map", "0:v:0", "-vf", f"fps={fps},scale={width}:{height}:flags=lanczos,"
                "tpad=stop_mode=clone:stop_duration=1",
                "-frames:v", str(frame_count), "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
            ],
            stdout=subprocess.PIPE, stderr=errors,
        ) as decoder:
            try:
                assert decoder.stdout is not None
                for _ in range(frame_count):
                    raw = decoder.stdout.read(frame_bytes)
                    if len(raw) != frame_bytes:
                        errors.seek(0)
                        detail = errors.read().decode(errors="replace").strip()
                        raise RuntimeError(f"Could not decode the full black-background clip. {detail}")
                    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
                    yield _replacement_cutout(pixels, background_rgb)
                if decoder.wait(timeout=10):
                    errors.seek(0)
                    raise RuntimeError(f"Video decoding failed: {errors.read().decode(errors='replace').strip()}")
            finally:
                if decoder.poll() is None:
                    decoder.kill()


def _extract_universal_video_keyed_frames(
    raw_frames: list[np.ndarray],
    rembg_model: str = "isnet-general-use",
    progress_cb: Callable[[str, int], None] | None = None,
    preserve_effects: bool = False,
    quality: str = "preview",
    black_background: np.ndarray | None = None,
) -> list[Image.Image]:
    """Extract clean foreground RGBA frames from arbitrary video backgrounds using
    keyframe ONNX segmentation (CoreML/CPU) + bidirectional DIS optical-flow alpha warping.
    """
    n_frames = len(raw_frames)
    if n_frames == 0:
        return []

    h, w = raw_frames[0].shape[:2]
    sess = get_rembg_session(rembg_model)

    if preserve_effects:
        # Use optical flow between masks and leave per-frame effects to the RGB residual.
        target_keyframes = {"preview": 24, "standard": 32, "high": 44}[quality]
        stride = max(1, (n_frames + target_keyframes - 1) // target_keyframes)
    elif n_frames <= 12:
        stride = 1
    elif n_frames <= 45:
        stride = 2
    elif n_frames <= 135:
        stride = 3
    else:
        stride = max(4, (n_frames + 44) // 45)

    boundaries = video_shot_boundaries(raw_frames) if preserve_effects else [0, n_frames]
    shots = list(zip(boundaries, boundaries[1:]))
    shot_keys = [
        list(range(start, end - 1, stride)) + [end - 1]
        for start, end in shots
    ]
    key_indices = [i for keys in shot_keys for i in keys]

    key_alphas: dict[int, np.ndarray] = {}
    for k_i, idx in enumerate(key_indices):
        pil_rgb = Image.fromarray(raw_frames[idx], mode="RGB")
        preds = sess.predict(pil_rgb)
        mask_img = preds[0] if isinstance(preds, list) else preds
        if mask_img.size != (w, h):
            mask_img = mask_img.resize((w, h), Image.Resampling.LANCZOS)
        mask = np.asarray(mask_img.convert("L"), dtype=np.float32)
        if preserve_effects:
            mask = stabilize_subject_mask(mask)
        key_alphas[idx] = mask
        if progress_cb and (k_i % 3 == 0 or k_i == len(key_indices) - 1):
            pct = 15 + int(round((k_i + 1) / max(1, len(key_indices)) * 18))
            progress_cb("keying", min(34, pct))

    # Downscaled grayscale frames for ultra-fast DIS optical-flow warping across gaps
    max_flow_dim = {"preview": 256, "standard": 320, "high": 420}[quality] if preserve_effects else 480
    scale_f = min(1.0, max_flow_dim / float(max(w, h)))
    fw = max(32, int(round(w * scale_f)))
    fh = max(32, int(round(h * scale_f)))
    dis = cv2.DISOpticalFlow_create(
        cv2.DISOPTICAL_FLOW_PRESET_FAST if preserve_effects else cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    )

    if stride > 1 and n_frames > 2:
        grays_s = [
            cv2.resize(cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY), (fw, fh), interpolation=cv2.INTER_AREA)
            for fr in raw_frames
        ]
    else:
        grays_s = []

    if preserve_effects and grays_s:
        for keys in shot_keys:
            local_keys = {i: key_alphas[i] for i in keys}
            repair_subject_keyframes(local_keys, grays_s, dis)
            key_alphas.update(local_keys)

    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

    def _warp_alpha(src_alpha: np.ndarray, flow_s: np.ndarray) -> np.ndarray:
        # flow_s points from current frame t -> neighbor frame src so remap pulls directly
        flow_full = cv2.resize(flow_s, (w, h), interpolation=cv2.INTER_LINEAR)
        flow_full[..., 0] *= w / float(fw)
        flow_full[..., 1] *= h / float(fh)
        map_x = gx + flow_full[..., 0]
        map_y = gy + flow_full[..., 1]
        return cv2.remap(
            src_alpha,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )

    dense_alphas = [key_alphas[0]] * n_frames
    for idx, ka in key_alphas.items():
        dense_alphas[idx] = ka

    for seg_i in range(len(key_indices) - 1):
        k0 = key_indices[seg_i]
        k1 = key_indices[seg_i + 1]
        span = k1 - k0
        if span <= 1:
            continue

        # Forward chain: k0 -> k0+1 -> ... -> k1-1
        fwd_chain: dict[int, np.ndarray] = {k0: key_alphas[k0]}
        for t in range(k0 + 1, k1):
            flow_t_prev = dis.calc(grays_s[t], grays_s[t - 1], None)
            fwd_chain[t] = _warp_alpha(fwd_chain[t - 1], flow_t_prev)

        # Backward chain: k1 -> k1-1 -> ... -> k0+1
        bwd_chain: dict[int, np.ndarray] = {k1: key_alphas[k1]}
        for t in range(k1 - 1, k0, -1):
            flow_t_next = dis.calc(grays_s[t], grays_s[t + 1], None)
            bwd_chain[t] = _warp_alpha(bwd_chain[t + 1], flow_t_next)

        for t in range(k0 + 1, k1):
            u = (t - k0) / float(span)
            dense_alphas[t] = (1.0 - u) * fwd_chain[t] + u * bwd_chain[t]

    if preserve_effects:
        return [
            frame
            for (start, end), keys in zip(shots, shot_keys)
            for frame in recover_video_effects(
                raw_frames[start:end], dense_alphas[start:end], [i - start for i in keys], black_background,
            )
        ]

    keyed_frames: list[Image.Image] = []
    for i in range(n_frames):
        alpha_f32 = dense_alphas[i]
        alpha_u8 = np.clip(np.round(alpha_f32), 0, 255).astype(np.uint8)
        # Fill small enclosed interior holes inside shiny metallic/glossy subject silhouettes
        core_bin = (alpha_u8 >= 95).astype(np.uint8)
        contours, hierarchy = cv2.findContours(core_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is not None:
            max_hole_area = max(400.0, float(h * w) * 0.035)
            for c_idx, hier in enumerate(hierarchy[0]):
                if hier[3] >= 0 and abs(cv2.contourArea(contours[c_idx])) <= max_hole_area:
                    cv2.drawContours(alpha_u8, contours, c_idx, 255, thickness=-1)
        pil_rgb = Image.fromarray(raw_frames[i], mode="RGB")
        try:
            cleaned = clean_cutout_edges(pil_rgb, alpha_u8, feather_px=1.5)
        except ValueError:
            rgba = np.dstack([raw_frames[i], alpha_u8])
            cleaned = Image.fromarray(rgba, mode="RGBA")
        keyed_frames.append(cleaned)

    return keyed_frames


def _encode_transparent_video(
    frames: list[Image.Image], fps: int, quality: str = "standard",
    source_video: bytes | None = None, *, lossless_rgb: bool = False,
) -> bytes:
    """Encode a source-aligned alpha clip for playback or lossless RGB editing."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg binary is not installed or not found on PATH.")
    width, height = frames[0].size
    with tempfile.TemporaryDirectory(prefix="sf_alpha_") as tmp:
        output = Path(tmp) / ("cutout.mov" if lossless_rgb else "cutout.webm")
        error_log = Path(tmp) / "ffmpeg.log"
        audio_options = ["-an"]
        if source_video is not None:
            source = Path(tmp) / "source"
            source.write_bytes(source_video)
            audio_codec, bitrate = ("aac", "192k") if lossless_rgb else ("libopus", "128k")
            audio_options = [
                "-i", str(source), "-map", "0:v:0", "-map", "1:a:0?",
                "-c:a", audio_codec, "-b:a", bitrate, "-t", str(len(frames) / fps),
            ]
        if lossless_rgb:
            video_options = ["-c:v", "qtrle", "-pix_fmt", "argb"]
        else:
            crf = {"preview": 22, "standard": 17, "high": 11}[quality]
            speed = ["-deadline", "good", "-cpu-used", "4"] if quality == "high" else [
                "-deadline", "realtime", "-cpu-used", "6", "-lag-in-frames", "0",
            ]
            video_options = [
                "-vf", f"{BT709_RGB_FILTER},format=yuva420p", *BT709_COLOR_FLAGS,
                "-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-b:v", "0", "-crf", str(crf),
                *speed, "-row-mt", "1",
            ]
        command = [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgba", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "-", *audio_options,
            *video_options, str(output),
        ]
        with error_log.open("w+b") as errors, subprocess.Popen(
            command, stdin=subprocess.PIPE, stderr=errors,
        ) as process:
            try:
                for frame in frames:
                    process.stdin.write(frame.tobytes())
                process.stdin.close()
                return_code = process.wait(timeout=get_settings().ffmpeg_timeout_seconds)
            except subprocess.TimeoutExpired:
                process.kill()
                raise RuntimeError(f"Transparent {output.suffix[1:].upper()} encoding timed out.") from None
            except BrokenPipeError:
                return_code = process.wait()
            if return_code:
                errors.seek(0)
                raise RuntimeError(f"Transparent {output.suffix[1:].upper()} encoding failed: {errors.read().decode(errors='replace')[-500:]}")
        return output.read_bytes()


def _restore_mp4_soundtrack(encoded: EncodedVideoResult, source_video: bytes) -> EncodedVideoResult:
    """Attach the source soundtrack without re-encoding the validated H.264 frames."""
    with tempfile.TemporaryDirectory(prefix="sf_soundtrack_") as tmp:
        source = Path(tmp) / "source"
        silent = Path(tmp) / "silent.mp4"
        output = Path(tmp) / "master.mp4"
        source.write_bytes(source_video)
        silent.write_bytes(encoded.master_bytes)
        result = subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(silent), "-i", str(source),
            "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-t", str(encoded.spec.target_duration_s), "-movflags", "+faststart", str(output),
        ], capture_output=True, text=True, timeout=get_settings().ffmpeg_timeout_seconds)
        if result.returncode:
            raise RuntimeError(f"Could not attach the source soundtrack: {result.stderr[-500:]}")
        master = output.read_bytes()
    return replace(encoded, master_bytes=master, master_probe=replace(encoded.master_probe, file_bytes=len(master)))


def export_video_with_enclosure(
    video_bytes: bytes,
    settings: RenderSettings,
    caption: str | None = None,
    custom_bg_image: Image.Image | None = None,
    rembg_model: str = "isnet-general-use",
    progress_cb: Callable[[str, int], None] | None = None,
) -> tuple[Image.Image, PlacementPlan, Image.Image, PaletteSuggestion | None, EncodedVideoResult, Image.Image | None]:
    """Composite an uploaded video inside the 3D SpaceFrame enclosure and return enclosure + result."""
    if progress_cb:
        progress_cb("decode", 10)
    bg_cfg = settings.background_config
    spatial_display = bg_cfg.image_display_profile == "spatial_portrait"
    video_mode = bg_cfg.video_display_mode
    dark_chamber = False
    if video_mode in ("screen_playback", "auto_ad"):
        with tempfile.TemporaryDirectory(prefix="sf_ad_") as tmp:
            source = Path(tmp) / "uploaded-video"
            source.write_bytes(video_bytes)
            fps, duration_s, samples = _inspect_ad_source(
                source, sample_full_clip=video_mode == "screen_playback", sample_max_edge=640,
            )
            if video_mode == "screen_playback":
                if (
                    0 < duration_s <= 30 and bg_cfg.display_mount == "recessed" and bg_cfg.video_depth > 0
                    and bg_cfg.video_treatment == "original" and not bg_cfg.video_frameless
                    and not bg_cfg.uniform_box and custom_bg_image is None
                    and detect_dark_background(samples)[0]
                ):
                    _, _, full_samples = _inspect_ad_source(
                        source, sample_full_clip=True, sample_count=13, sample_max_edge=400,
                    )
                    isolated = _detect_isolated_black_backdrop(full_samples, minimum_matching_fraction=1.0)
                    dark_chamber = isolated is not None and isolated[1].max() <= 8
                if not dark_chamber:
                    return export_preserved_video(
                        source, samples[len(samples) // 3], fps, duration_s,
                        settings, caption, custom_bg_image, progress_cb,
                        background_samples=samples,
                    )
                video_mode = "replace_black"
            else:
                is_dark, black = detect_dark_background(samples)
                should_preserve = not is_dark or black.max() > 24.0
                if duration_s > 0 and should_preserve:
                    return export_preserved_video(
                        source, samples[len(samples) // 3], fps, duration_s,
                        settings, caption, custom_bg_image, progress_cb,
                    )
                video_mode = "original_in_box" if should_preserve else "transparent_effects"

    replace_black = video_mode == "replace_black"
    if replace_black:
        max_edge = 960 if settings.video_quality == "preview" else 1280
        with tempfile.TemporaryDirectory(prefix="sf_black_probe_") as tmp:
            source = Path(tmp) / "uploaded-video"
            source.write_bytes(video_bytes)
            src_fps, duration_s, samples = _inspect_ad_source(
                source, sample_full_clip=True, sample_count=28, sample_max_edge=max_edge,
            )
            is_dark_bg, bg_rgb = detect_dark_background(samples)
            if not is_dark_bg or bg_rgb.max() > 48 or np.ptp(bg_rgb) > 18:
                raise ValueError("Replace Black requires a plain black or near-black backdrop.")
            rep_index = len(samples) // 3
            rep_time = rep_index / max(1, len(samples) - 1)
            sample = samples[rep_index]
            src_fps, duration_s, display_aspect = _screen_source_info(source, sample, src_fps, duration_s)
        subject_h = min(max_edge, round(max_edge / display_aspect), sample.shape[0])
        subject_size = (max(2, round(subject_h * display_aspect)), max(2, subject_h))
        n_frames = round(duration_s * src_fps)
    else:
        raw_frames, src_fps = extract_video_frames_with_fps(
            video_bytes,
            max_edge=1280 if settings.video_quality == "preview" and not bg_cfg.video_lossless_export else None,
        )
        n_frames = len(raw_frames)
        sample_step = max(1, n_frames // 8)
        is_dark_bg, bg_rgb = detect_dark_background(raw_frames[::sample_step][:8])

    logger.info(
        "SpaceFrame video-in-box: %d frames @ %dfps (mode=%s, dark_bg=%s)",
        n_frames,
        src_fps,
        video_mode,
        is_dark_bg,
    )

    if video_mode == "ambient_cover":
        if progress_cb:
            progress_cb("compositing", 35)
        rep_raw_idx = min(n_frames - 1, max(0, n_frames // 3))
        rep_raw_img = Image.fromarray(raw_frames[rep_raw_idx], mode="RGB")
        resolved_palette, _ = resolve_hybrid_palette(rep_raw_img.convert("RGBA"), settings)
        eff_bg1 = resolved_palette.bg_color_1 if resolved_palette else None
        eff_bg2 = resolved_palette.bg_color_2 if resolved_palette else None
        eff_accent = resolved_palette.accent_color if resolved_palette else bg_cfg.custom_accent
        eff_cap_rgb = hex_to_rgb(resolved_palette.text_color) if resolved_palette else (245, 245, 248)
        eff_custom_bg = custom_bg_image if bg_cfg.custom_bg_mode == "image" else None

        duration_s = round(max(1.0, min(30.0, n_frames / float(src_fps))), 3)
        req_w, req_h = get_canvas_size(settings.aspect_ratio, settings.output_size)
        spec = resolve_encode_spec(
            requested_width=req_w,
            requested_height=req_h,
            quality=settings.video_quality,
            fps=src_fps,
            duration_s=duration_s,
            compatibility_mode=settings.video_compatibility_mode,
        )
        vw, vh = spec.width, spec.height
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
            custom_bg_image=eff_custom_bg,
            custom_bg_tint_strength=bg_cfg.custom_bg_tint_strength,
            uniform_box=bg_cfg.uniform_box,
            inner_box=bg_cfg.inner_box,
            spatial_display=spatial_display,
        )
        geom = template.geometry
        base_img = template.image
        if (vw, vh) != base_img.size:
            base_img = base_img.resize((vw, vh), Image.Resampling.LANCZOS)

        sx_ratio = vw / float(tpl_raw_w)
        sy_ratio = vh / float(tpl_raw_h)
        ox0 = int(round(geom.outer_box[0] * sx_ratio))
        oy0 = int(round(geom.outer_box[1] * sy_ratio))
        ox1 = int(round(geom.outer_box[2] * sx_ratio))
        oy1 = int(round(geom.outer_box[3] * sy_ratio))
        bx0 = int(round(geom.back_box[0] * sx_ratio))
        by0 = int(round(geom.back_box[1] * sy_ratio))
        bx1 = int(round(geom.back_box[2] * sx_ratio))
        back_bot = int(round(geom.back_box[3] * sy_ratio))
        bw = max(2, bx1 - bx0)
        bh = max(2, back_bot - by0)

        # Recessed corner AO seam on top of the inner back-box video so 3D side walls wrap seamlessly in front
        seam_ao = np.zeros((bh, bw), dtype=np.float32)
        seam_t = max(3, int(round(min(bw, bh) * 0.010)))
        cv2.rectangle(seam_ao, (0, 0), (bw - 1, bh - 1), 1.0, thickness=seam_t)
        seam_k = max(13, int(round(min(bw, bh) * 0.036)) | 1)
        seam_ao = cv2.GaussianBlur(seam_ao, (seam_k, seam_k), 0)
        seam_mult = np.clip(1.0 - 0.24 * seam_ao, 0.72, 1.0)[..., None]

        # Precompute subtle 3D floor-plane reflection mask directly in front of the recessed video
        floor_h = max(2, oy1 - back_bot)
        floor_w = max(2, ox1 - ox0)
        floor_poly = np.array(
            [[bx0 - ox0, 0], [bx1 - ox0, 0], [ox1 - ox0, floor_h], [0, floor_h]],
            dtype=np.int32,
        )
        floor_poly_mask = np.zeros((floor_h, floor_w), dtype=np.float32)
        cv2.fillPoly(floor_poly_mask, [floor_poly], 1.0)
        yy_f = np.linspace(1.0, 0.0, floor_h, dtype=np.float32)[:, None]
        floor_refl_alpha = (0.18 * (yy_f ** 1.8) * floor_poly_mask)[..., None]

        base_arr = np.array(base_img, dtype=np.uint8)
        base_f32 = base_arr.astype(np.float32)
        effective_caption = caption if caption is not None else settings.caption
        has_cap = bool(effective_caption)

        ap_h_full = max(2, oy1 - oy0)
        ap_w_full = max(2, ox1 - ox0)
        yy_ap, xx_ap = np.mgrid[oy0:oy1, ox0:ox1].astype(np.float32)
        left_w = max(1, bx0 - ox0)
        right_w = max(1, ox1 - bx1)
        ceil_h = max(1, by0 - oy0)
        fl_h = max(1, oy1 - back_bot)

        t_l = np.clip((xx_ap - ox0) / float(left_w), 0.0, 1.0)
        y_top_l = oy0 + t_l * (by0 - oy0)
        y_bot_l = oy1 - t_l * (oy1 - back_bot)
        left_v_map = np.clip(np.round(((yy_ap - y_top_l) / np.maximum(1.0, y_bot_l - y_top_l)) * (bh - 1)), 0, bh - 1).astype(np.int32)
        left_m = (xx_ap < bx0) & (yy_ap >= y_top_l) & (yy_ap <= y_bot_l)

        t_r = np.clip((ox1 - xx_ap) / float(right_w), 0.0, 1.0)
        y_top_r = oy0 + t_r * (by0 - oy0)
        y_bot_r = oy1 - t_r * (oy1 - back_bot)
        right_v_map = np.clip(np.round(((yy_ap - y_top_r) / np.maximum(1.0, y_bot_r - y_top_r)) * (bh - 1)), 0, bh - 1).astype(np.int32)
        right_m = (xx_ap >= bx1) & (yy_ap >= y_top_r) & (yy_ap <= y_bot_r)

        t_c = np.clip((yy_ap - oy0) / float(ceil_h), 0.0, 1.0)
        x_l_c = ox0 + t_c * (bx0 - ox0)
        x_r_c = ox1 - t_c * (ox1 - bx1)
        ceil_u_map = np.clip(np.round(((xx_ap - x_l_c) / np.maximum(1.0, x_r_c - x_l_c)) * (bw - 1)), 0, bw - 1).astype(np.int32)
        ceil_m = (yy_ap < by0) & (~left_m) & (~right_m)

        t_f = np.clip((oy1 - yy_ap) / float(fl_h), 0.0, 1.0)
        x_l_f = ox0 + t_f * (bx0 - ox0)
        x_r_f = ox1 - t_f * (ox1 - bx1)
        floor_u_map = np.clip(np.round(((xx_ap - x_l_f) / np.maximum(1.0, x_r_f - x_l_f)) * (bw - 1)), 0, bw - 1).astype(np.int32)
        floor_m = (yy_ap >= back_bot) & (~left_m) & (~right_m)

        wall_shade = np.ones((ap_h_full, ap_w_full), dtype=np.float32)
        vert_ap = np.abs(np.clip((yy_ap - oy0) / float(ap_h_full), 0.0, 1.0) - 0.42)
        horiz_ap = np.abs((xx_ap - (ox0 + ox1) * 0.5) / max(1.0, (ox1 - ox0) * 0.5))
        wall_shade[left_m] = (0.98 - 0.18 * t_l - 0.05 * vert_ap)[left_m]
        wall_shade[right_m] = (0.94 - 0.18 * t_r - 0.05 * vert_ap)[right_m]
        wall_shade[ceil_m] = (0.88 - 0.14 * t_c - 0.07 * (horiz_ap ** 1.3))[ceil_m]
        wall_shade[floor_m] = (1.02 - 0.16 * t_f - 0.06 * (horiz_ap ** 1.4))[floor_m]

        ao_ap = np.zeros((ap_h_full, ap_w_full), dtype=np.float32)
        st = max(4, int(round(min(ap_w_full, ap_h_full) * 0.006)))
        lbx0, lby0, lbx1, lby1 = bx0 - ox0, by0 - oy0, bx1 - ox0, back_bot - oy0
        cv2.rectangle(ao_ap, (lbx0, lby0), (lbx1, lby1), 1.0, thickness=st)
        for p0, p1 in [((0, 0), (lbx0, lby0)), ((ap_w_full - 1, 0), (lbx1, lby0)), ((0, ap_h_full - 1), (lbx0, lby1)), ((ap_w_full - 1, ap_h_full - 1), (lbx1, lby1))]:
            cv2.line(ao_ap, p0, p1, 0.9, thickness=st)
        ak = max(13, int(round(min(ap_w_full, ap_h_full) * 0.024)) | 1)
        ao_ap = cv2.GaussianBlur(ao_ap, (ak, ak), 0)
        lip_ap = np.zeros((ap_h_full, ap_w_full), dtype=np.float32)
        cv2.rectangle(lip_ap, (0, 0), (ap_w_full - 1, ap_h_full - 1), 1.0, thickness=max(5, st * 2))
        lip_ap = cv2.GaussianBlur(lip_ap, (ak, ak), 0)
        wall_shade = np.clip(wall_shade * (1.0 - 0.22 * ao_ap) * (1.0 - 0.20 * lip_ap), 0.50, 1.08)[..., None]

        l_idx = left_v_map[left_m]
        r_idx = right_v_map[right_m]
        c_idx = ceil_u_map[ceil_m]
        f_idx = floor_u_map[floor_m]

        src_h0, src_w0 = raw_frames[0].shape[:2]
        src_ar = src_w0 / float(max(1, src_h0))
        dst_ar = bw / float(max(1, bh))

        def _fit_video_to_back_box(raw_rgb: np.ndarray) -> np.ndarray:
            pil_fr = Image.fromarray(raw_rgb, mode="RGB")
            if src_ar > dst_ar * 1.30:
                scaled_h = max(2, min(bh, int(round(bw / max(0.1, src_ar)))))
                scaled_u8 = np.array(
                    pil_fr.resize((bw, scaled_h), Image.Resampling.LANCZOS),
                    dtype=np.uint8,
                )
                pad_top = (bh - scaled_h) // 2
                pad_bot = bh - scaled_h - pad_top
                return cv2.copyMakeBorder(
                    scaled_u8,
                    pad_top,
                    pad_bot,
                    0,
                    0,
                    borderType=cv2.BORDER_REPLICATE,
                )
            fitted = ImageOps.fit(
                pil_fr,
                (bw, bh),
                method=Image.Resampling.LANCZOS,
                centering=(0.5, 0.5),
            )
            return np.array(fitted, dtype=np.uint8)

        edge_band_x = max(8, int(round(bw * 0.045)))
        edge_band_y = max(8, int(round(bh * 0.045)))
        blur_v_k = max(25, int(round(bh * 0.14)) | 1)
        blur_h_k = max(25, int(round(bw * 0.14)) | 1)

        def _render_full_video_frame(raw_rgb: np.ndarray) -> np.ndarray:
            vid_u8 = _fit_video_to_back_box(raw_rgb)
            left_col = cv2.GaussianBlur(vid_u8[:, :edge_band_x, :].mean(axis=1, keepdims=True).astype(np.float32), (1, blur_v_k), 0)[:, 0, :]
            right_col = cv2.GaussianBlur(vid_u8[:, -edge_band_x:, :].mean(axis=1, keepdims=True).astype(np.float32), (1, blur_v_k), 0)[:, 0, :]
            top_col = cv2.GaussianBlur(vid_u8[:edge_band_y, :, :].mean(axis=0, keepdims=True).astype(np.float32), (blur_h_k, 1), 0)[0, :, :]
            bot_col = cv2.GaussianBlur(vid_u8[-edge_band_y:, :, :].mean(axis=0, keepdims=True).astype(np.float32), (blur_h_k, 1), 0)[0, :, :]

            ap_canvas = np.zeros((ap_h_full, ap_w_full, 3), dtype=np.float32)
            ap_canvas[left_m] = left_col[l_idx]
            ap_canvas[right_m] = right_col[r_idx]
            ap_canvas[ceil_m] = top_col[c_idx]
            ap_canvas[floor_m] = bot_col[f_idx]
            ap_canvas = ap_canvas * wall_shade

            ap_canvas[lby0:lby1, lbx0:lbx1] = vid_u8.astype(np.float32) * seam_mult

            out_f = base_f32.copy()
            out_f[oy0:oy1, ox0:ox1] = ap_canvas

            bot_strip = cv2.flip(vid_u8[max(0, bh - floor_h) :, :, :], 0)
            refl_full = cv2.resize(bot_strip, (floor_w, floor_h), interpolation=cv2.INTER_LINEAR)
            rk = max(15, int(round(floor_h * 0.22)) | 1)
            refl_blur = cv2.GaussianBlur(refl_full, (rk, rk), 0).astype(np.float32)
            out_f[back_bot:oy1, ox0:ox1] = (
                out_f[back_bot:oy1, ox0:ox1] * (1.0 - floor_refl_alpha)
                + refl_blur * floor_refl_alpha
            )

            if has_cap:
                _apply_premul_caption_2x(
                    out_f,
                    caption=effective_caption or "",
                    back_box=(bx0, by0, bx1, back_bot),
                    back_width=bw,
                    back_height=bh,
                    caption_color=eff_cap_rgb,
                )
            return np.clip(np.round(out_f), 0, 255).astype(np.uint8)

        rep_full_arr = _render_full_video_frame(raw_frames[rep_raw_idx])
        rep_final_img = Image.fromarray(rep_full_arr, mode="RGB")
        full_plan = PlacementPlan(
            x=bx0,
            y=by0,
            width=bw,
            height=bh,
            shadow_cx=bx0 + bw // 2,
            shadow_cy=back_bot,
            shadow_rx=max(16, bw // 2),
            shadow_ry=8,
        )
        rep_cutout_rgba = ImageOps.fit(
            rep_raw_img.convert("RGBA"),
            (bw, bh),
            method=Image.Resampling.LANCZOS,
        )

        def _full_frames() -> Iterator[np.ndarray]:
            for v_idx in range(spec.total_frames):
                k_idx = min(n_frames - 1, int(round((v_idx / float(max(1, spec.total_frames))) * n_frames)))
                yield _render_full_video_frame(raw_frames[k_idx])

        encoded_full = stream_encode_video_and_tiles(
            spec=spec,
            frame_generator=_full_frames,
            progress_cb=progress_cb,
        )
        return rep_final_img, full_plan, rep_cutout_rgba, resolved_palette, encoded_full, None

    preserve_effects = video_mode == "transparent_effects"
    if replace_black:
        rep_cutout = _replacement_cutout(cv2.resize(sample, subject_size, interpolation=cv2.INTER_AREA), bg_rgb)
        is_grounded = False
        use_keyed = True
    elif video_mode == "key_black_bg" or preserve_effects:
        if progress_cb:
            progress_cb("keying", 18)
        use_fast_dark_key = False
        if is_dark_bg and not preserve_effects:
            probe_dark = np.asarray(key_dark_background_frame(raw_frames[0], bg_rgb))
            probe_fg_frac = float((probe_dark[..., 3] > 64).mean())
            if 0.02 <= probe_fg_frac <= 0.72:
                use_fast_dark_key = True

        if use_fast_dark_key:
            keyed_frames = [
                key_dark_background_frame(fr, bg_rgb, preserve_effects=preserve_effects)
                for fr in raw_frames
            ]
        else:
            keyed_frames = _extract_universal_video_keyed_frames(
                raw_frames,
                rembg_model=rembg_model,
                progress_cb=progress_cb,
                preserve_effects=preserve_effects,
                quality=settings.video_quality,
                black_background=bg_rgb if is_dark_bg and bg_rgb.max() <= 24.0 else None,
            )
        raw_frames.clear()

        orig_h = keyed_frames[0].height
        orig_w = keyed_frames[0].width
        min_x, min_y = orig_w, orig_h
        max_x, max_y = 0, 0
        best_idx = 0
        best_fg_count = -1
        bottom_grounded_hits = 0
        for idx, frame in enumerate(keyed_frames):
            alpha = np.asarray(frame.getchannel("A"))
            fg_mask = (alpha > 56).astype(np.uint8)
            num_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)
            if num_c > 1:
                c_areas = st_c[1:, cv2.CC_STAT_AREA]
                max_c_area = int(c_areas.max())
                min_keep_area = max(32, int(max_c_area * 0.025))
                keep_ids = [cid + 1 for cid, ca in enumerate(c_areas) if int(ca) >= min_keep_area]
                if keep_ids:
                    fg_count = int(sum(int(st_c[k, cv2.CC_STAT_AREA]) for k in keep_ids))
                    for k in keep_ids:
                        kx, ky, kw_b, kh_b, _ = st_c[k]
                        min_x = min(min_x, int(kx))
                        min_y = min(min_y, int(ky))
                        max_x = max(max_x, int(kx + kw_b))
                        max_y = max(max_y, int(ky + kh_b))
                    if int((alpha[int(orig_h * 0.96) :, :] > 120).sum()) > max(40, int(orig_w * 0.36)):
                        bottom_grounded_hits += 1
                    if idx % max(1, n_frames // 24) == 0 and fg_count > best_fg_count:
                        best_fg_count = fg_count
                        best_idx = idx

        is_grounded = bottom_grounded_hits >= max(2, n_frames // 6)
        if not preserve_effects and max_x > min_x and max_y > min_y:
            pad = 10
            crop_box = (
                max(0, min_x - pad),
                max(0, min_y - pad),
                min(orig_w, max_x + pad),
                min(orig_h, max_y + pad),
            )
            keyed_frames = [fr.crop(crop_box) for fr in keyed_frames]

        rep_cutout = keyed_frames[best_idx]
        use_keyed = True
    else:
        # Default "original_in_box": play exact original uploaded video frames untouched (NO AI modification)
        # centered proportionally inside the 3D SpaceFrame enclosure with all 5 walls visible.
        if progress_cb:
            progress_cb("compositing", 30)
        rep_raw_idx = min(n_frames - 1, max(0, n_frames // 4))
        rep_cutout = Image.fromarray(raw_frames[rep_raw_idx], mode="RGB").convert("RGBA")
        keyed_frames = []
        is_grounded = False
        use_keyed = False

    display_mount = getattr(bg_cfg, "display_mount", "recessed")
    video_treatment = getattr(bg_cfg, "video_treatment", "original")
    video_depth = float(max(0.0, min(1.0, getattr(bg_cfg, "video_depth", 0.55))))
    video_frameless = bool(getattr(bg_cfg, "video_frameless", False))

    palette_settings = settings
    if replace_black:
        color = _DARK_CHAMBER_COLOR if dark_chamber else bg_cfg.black_background_color or "#203849"
        palette_settings = settings.model_copy(update={
            "background_config": bg_cfg.model_copy(update={
                "mode": "manual", "manual_bg_color_1": color, "manual_bg_color_2": color,
            }),
        })
    resolved_palette, _ = resolve_hybrid_palette(rep_cutout, palette_settings)
    eff_bg1 = resolved_palette.bg_color_1 if resolved_palette else None
    eff_bg2 = resolved_palette.bg_color_2 if resolved_palette else None
    eff_accent = resolved_palette.accent_color if resolved_palette else bg_cfg.custom_accent
    eff_cap_rgb = hex_to_rgb(resolved_palette.text_color) if resolved_palette else (42, 45, 52)
    eff_custom_bg = custom_bg_image if bg_cfg.custom_bg_mode == "image" else None

    if replace_black:
        eff_custom_bg = None
    elif video_treatment == "dark_display":
        eff_bg1 = "#0E1016"
        eff_bg2 = "#181C26"
        eff_cap_rgb = (232, 234, 242)
        eff_custom_bg = None
    elif video_treatment == "charcoal_env":
        eff_bg1 = "#232732"
        eff_bg2 = "#171A23"
        eff_cap_rgb = (232, 234, 242)
        eff_custom_bg = None
    elif video_treatment == "neutral_env":
        eff_bg1 = "#F2F4F7"
        eff_bg2 = "#DDE1E8"
        eff_cap_rgb = (38, 41, 48)
        eff_custom_bg = None
    elif video_treatment == "solid_env":
        solid_1 = bg_cfg.manual_bg_color_1 or "#141720"
        solid_2 = bg_cfg.manual_bg_color_2 or solid_1
        eff_bg1 = solid_1
        eff_bg2 = solid_2
        eff_custom_bg = None
        sr, sg, sb = hex_to_rgb(solid_1)
        luma = (0.299 * sr + 0.587 * sg + 0.114 * sb) / 255.0
        eff_cap_rgb = (36, 39, 46) if luma > 0.55 else (234, 236, 242)

    if not replace_black:
        duration_s = round(max(1.0, min(30.0, n_frames / float(src_fps))), 3)
    req_w, req_h = get_canvas_size(settings.aspect_ratio, settings.output_size)
    spec = resolve_encode_spec(
        requested_width=req_w,
        requested_height=req_h,
        quality=settings.video_quality,
        fps=src_fps,
        duration_s=duration_s,
        compatibility_mode=settings.video_compatibility_mode,
    )
    vw, vh = spec.width, spec.height

    base_size_str = "1080p" if max(vw, vh) <= 1920 else settings.output_size
    tpl_raw_w, tpl_raw_h = get_canvas_size(settings.aspect_ratio, base_size_str)
    vid_geom_override = None if use_keyed else compute_video_geometry(tpl_raw_w, tpl_raw_h)
    template = build_spaceframe_template_with_backdrop(
        frame_color=settings.frame_color,
        niche_wall_color=settings.niche_wall_color,
        aspect_ratio=settings.aspect_ratio,
        output_size=base_size_str,
        bg_color_1=eff_bg1,
        bg_color_2=eff_bg2,
        accent_color=eff_accent,
        glow_intensity=bg_cfg.glow_intensity,
        custom_bg_image=eff_custom_bg,
        custom_bg_tint_strength=bg_cfg.custom_bg_tint_strength,
        uniform_box=bg_cfg.uniform_box,
        inner_box=bg_cfg.inner_box,
        geometry_override=vid_geom_override,
        spatial_display=spatial_display,
    )
    geom = template.geometry
    base_img = template.image
    if (vw, vh) != base_img.size:
        base_img = base_img.resize((vw, vh), Image.Resampling.LANCZOS)

    sx_ratio = vw / float(tpl_raw_w)
    sy_ratio = vh / float(tpl_raw_h)
    base_arr = np.array(base_img, dtype=np.uint8)
    effective_caption = caption if caption is not None else settings.caption

    ps = float(settings.product_scale)
    cover_t = max(0.0, min(1.0, (ps - 0.80) / 0.20))
    bx0, by0, bx1, by1 = geom.back_box
    ox0, oy0, ox1, oy1 = geom.outer_box
    if use_keyed:
        # Treat the 5-wall SpaceFrame as a 3D depth illusion: the keyed 3D subject floats in the
        # entire interior chamber (outer_box with a clean breathing margin so tails/leaves never touch frame edges).
        pad_x = max(12, int(round((ox1 - ox0) * 0.045)))
        pad_y = max(16, int(round((oy1 - oy0) * 0.045)))
        ref_x0, ref_y0, ref_x1, ref_y1 = ox0 + pad_x, oy0 + pad_y, ox1 - pad_x, oy1 - pad_y
    else:
        ref_x0, ref_y0, ref_x1, ref_y1 = bx0, by0, bx1, by1
    ap_w_raw = max(1, ref_x1 - ref_x0)
    ap_h_raw = max(1, ref_y1 - ref_y0)
    cap_off_raw = int(round(ap_h_raw * 0.08)) if effective_caption else 0
    usable_h_raw = max(1, ap_h_raw - cap_off_raw)
    cw_raw, ch_raw = rep_cutout.size

    if use_keyed:
        max_cap = 0.92 if bg_cfg.inner_box else 0.95
        # Smooth monotonic response across 35%..100% of the entire box with clean edge clearance
        lin_frac = 0.44 + (max_cap - 0.44) * max(0.0, min(1.0, (ps - 0.35) / 0.65))
        vid_scale_h = min(max_cap, lin_frac)
        vid_scale_w = min(max_cap, lin_frac)
        box_fit_scale = min(
            (usable_h_raw * vid_scale_h) / max(1, ch_raw),
            (ap_w_raw * vid_scale_w) / max(1, cw_raw),
        )
        nat_w = max(2, int(round(cw_raw * box_fit_scale)))
        nat_h = max(2, int(round(ch_raw * box_fit_scale)))
        nat_px = ref_x0 + (ap_w_raw - nat_w) // 2
        pad_frac = 0.02 * (1.0 - cover_t) + 0.01 * cover_t
        top_lim = ref_y0 + cap_off_raw + int(round(ap_h_raw * pad_frac))
        bot_lim = ref_y1 - int(round(ap_h_raw * pad_frac))
        slack_y = max(0, bot_lim - top_lim - nat_h)
        nat_py = top_lim + (int(round(slack_y * 0.68)) if (is_grounded and cover_t < 0.5) else slack_y // 2)
    else:
        # Proportional scaling using actual back interior aperture while preserving original aspect ratio.
        if display_mount == "full_interior":
            target_frac = min(0.98, max(0.76, 0.80 + 0.18 * ps))
        elif display_mount == "floating":
            target_frac = min(0.97, max(0.34, 0.40 + 0.57 * max(0.0, (ps - 0.35) / 0.65)))
        else:
            target_frac = min(0.98, max(0.40, 0.45 + 0.53 * max(0.0, (ps - 0.35) / 0.65)))
        box_fit_scale = min(
            (usable_h_raw * target_frac) / max(1, ch_raw),
            (ap_w_raw * target_frac) / max(1, cw_raw),
        )
        nat_w = max(2, int(round(cw_raw * box_fit_scale)))
        nat_h = max(2, int(round(ch_raw * box_fit_scale)))
        nat_px = ref_x0 + (ap_w_raw - nat_w) // 2
        nat_py = ref_y0 + cap_off_raw + max(0, (usable_h_raw - nat_h) // 2)

    nat_plan = PlacementPlan(
        x=nat_px,
        y=nat_py,
        width=nat_w,
        height=nat_h,
        shadow_cx=nat_px + nat_w // 2,
        shadow_cy=geom.floor_center_y,
        shadow_rx=min(max(16, int(round(geom.back_width * 0.44))), max(16, int(round(nat_w * 0.44)))),
        shadow_ry=max(6, int(round((geom.outer_box[3] - geom.back_box[3]) * 0.16))),
    )

    sw = max(2, int(round(nat_plan.width * sx_ratio)))
    sh = max(2, int(round(nat_plan.height * sy_ratio)))
    px = int(round(nat_plan.x * sx_ratio))
    py = int(round(nat_plan.y * sy_ratio))
    scaled_plan = PlacementPlan(
        x=px,
        y=py,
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
    if replace_black and video_depth > 0 and not bg_cfg.uniform_box and not spatial_display:
        ox0, oy0, ox1, oy1 = scaled_outer
        shade = _screen_recess_shade(
            ox1 - ox0, oy1 - oy0, video_depth,
            rear=(bx0 - ox0, by0 - oy0, bx1 - ox0, back_bot - oy0),
            template_lit=True,
        )
        chamber = Image.fromarray(base_arr[oy0:oy1, ox0:ox1]).convert("RGBA")
        base_arr[oy0:oy1, ox0:ox1] = np.asarray(Image.alpha_composite(chamber, shade).convert("RGB"))
    if use_keyed:
        # Clip strictly inside the full box opening with breathing margin (never touching/overlapping outer frame)
        ox0_s, oy0_s, ox1_s, oy1_s = scaled_outer
        pad_sx = 0 if replace_black else max(12, int(round((ox1_s - ox0_s) * 0.045)))
        pad_sy = 0 if replace_black else max(16, int(round((oy1_s - oy0_s) * 0.045)))
        clip_x0, clip_y0, clip_x1, clip_y1 = ox0_s + pad_sx, oy0_s + pad_sy, ox1_s - pad_sx, oy1_s - pad_sy
    else:
        clip_x0, clip_y0, clip_x1, clip_y1 = bx0, by0, bx1, back_bot

    if eff_accent and bg_cfg.effect_type != "none":
        ox0, oy0, ox1, oy1 = scaled_outer
        roi_luma = float(base_arr[oy0:oy1, ox0:ox1].mean()) / 255.0 if (oy1 > oy0 and ox1 > ox0) else 0.5
        # Suppress additive glow on bright/light chambers so it never blows out to a white oval
        eff_glow = float(bg_cfg.glow_intensity) * (1.0 if roi_luma < 0.45 else 0.15)
        if eff_glow > 0.02:
            base_arr[oy0:oy1, ox0:ox1] = render_procedural_effect(
                canvas_rgb=base_arr[oy0:oy1, ox0:ox1],
                effect_type=bg_cfg.effect_type,
                accent_color=eff_accent,
                glow_intensity=eff_glow,
                focus_center=(px + sw // 2 - ox0, py + sh // 2 - oy0),
            )

    if effective_caption:
        tmp_f32 = base_arr.astype(np.float32)
        _apply_premul_caption_2x(
            tmp_f32,
            caption=effective_caption,
            back_box=(bx0, by0, bx1, back_bot),
            back_width=max(1, bx1 - bx0),
            back_height=max(1, back_bot - by0),
            caption_color=eff_cap_rgb,
        )
        base_arr = np.clip(np.round(tmp_f32), 0, 255).astype(np.uint8)

    bg_with_shadow = _apply_floor_shadow(
        base_arr.copy(),
        plan=scaled_plan,
        shadow_strength=settings.shadow_strength,
        geom_outer=scaled_outer,
        back_bottom_y=back_bot,
    )

    if not use_keyed:
        # Physical integration of the untouched original video inside the 3D Space Frame chamber
        cy0, cy1 = max(clip_y0, py), min(clip_y1, py + sh)
        cx0, cx1 = max(clip_x0, px), min(clip_x1, px + sw)
        ox0, oy0, ox1, oy1 = scaled_outer

        # Only floating panels cast a detached oval floor shadow; recessed & full-interior walls use base seam + live floor reflection
        base_surface = bg_with_shadow if display_mount == "floating" else base_arr
        enclosure_f32 = base_surface.astype(np.float32)

        if cy1 > cy0 and cx1 > cx0:
            if display_mount == "full_interior":
                # Full Interior Display: subtly recess unused back-wall margin strips around the aspect-locked
                # video so it integrates seamlessly into the rear cavity without a harsh black box cutout.
                back_strip_mask = np.zeros((vh, vw), dtype=np.bool_)
                back_strip_mask[by0:back_bot, bx0:bx1] = True
                back_strip_mask[cy0:cy1, cx0:cx1] = False
                enclosure_f32[back_strip_mask] *= 0.72
                lip_h = max(3, int(round(sh * 0.008)))
                if by0 + lip_h <= cy1:
                    enclosure_f32[by0:by0 + lip_h, bx0:bx1] *= 0.80
            elif display_mount == "recessed":
                # Recessed Display Mode: sculpt an architectural reveal pocket inside the rear wall,
                # deep directional top-left overhang contact shadow, soft chamfered pocket walls,
                # bottom-right sill catchlight, and flush hairline seam with zero floating poster drop shadow.
                recess_pad = max(5, int(round(min(sw, sh) * (0.012 + 0.013 * video_depth))))
                bezel_px = 0 if video_frameless else max(1, int(round(min(vw, vh) * 0.0018)))
                total_pad = recess_pad + bezel_px
                rx0 = max(bx0 + 1, cx0 - total_pad)
                ry0 = max(by0 + 1, cy0 - total_pad)
                rx1 = min(bx1 - 1, cx1 + total_pad)
                ry1 = min(back_bot - 1, cy1 + total_pad)

                if rx1 > rx0 and ry1 > ry0:
                    # 1. Soft recessed bevel ramp across pocket perimeter into rear wall
                    pocket_sil = np.zeros((vh, vw), dtype=np.float32)
                    pocket_sil[ry0:ry1, rx0:rx1] = 1.0
                    pocket_sil[cy0:cy1, cx0:cx1] = 0.0
                    sub_y0, sub_y1 = max(by0, ry0 - 10), min(back_bot, ry1 + 10)
                    sub_x0, sub_x1 = max(bx0, rx0 - 10), min(bx1, rx1 + 10)
                    rk = max(5, int(round(recess_pad * 1.05)) | 1)
                    soft_pocket = cv2.GaussianBlur(pocket_sil[sub_y0:sub_y1, sub_x0:sub_x1], (rk, rk), 0)
                    pocket_dark = 0.20 + 0.26 * video_depth
                    enclosure_f32[sub_y0:sub_y1, sub_x0:sub_x1] *= (1.0 - pocket_dark * soft_pocket[..., None])

                    # 2. Directional top & left overhang contact shadow cast by front lip (top-left studio key)
                    oh_h = max(4, int(round(recess_pad * (1.40 + 0.50 * video_depth))))
                    oh_w = max(4, int(round(recess_pad * (1.25 + 0.45 * video_depth))))
                    top_end = min(cy0, ry0 + oh_h)
                    if top_end > ry0:
                        t_grad = np.linspace(0.48 + 0.24 * video_depth, 0.14, top_end - ry0, dtype=np.float32)[:, None, None]
                        enclosure_f32[ry0:top_end, rx0:rx1] *= (1.0 - t_grad)
                    left_end = min(cx0, rx0 + oh_w)
                    if left_end > rx0:
                        l_grad = np.linspace(0.44 + 0.22 * video_depth, 0.12, left_end - rx0, dtype=np.float32)[None, :, None]
                        enclosure_f32[ry0:ry1, rx0:left_end] *= (1.0 - l_grad)

                    # 3. Bottom & right inner sill chamfer catchlight (physical bevel catching overhead light)
                    sill_b0 = max(cy1 + bezel_px, ry1 - max(2, recess_pad // 2))
                    if ry1 > sill_b0:
                        enclosure_f32[sill_b0:ry1, rx0:rx1] += 14.0 * (0.45 + 0.55 * video_depth)
                    sill_r0 = max(cx1 + bezel_px, rx1 - max(2, recess_pad // 2))
                    if rx1 > sill_r0:
                        enclosure_f32[ry0:ry1, sill_r0:rx1] += 9.0 * (0.45 + 0.55 * video_depth)

                    # 4. Crisp flush machined crevice seam strictly outside [cx0:cx1, cy0:cy1]
                    if bezel_px > 0:
                        bx_o0 = max(bx0, cx0 - bezel_px)
                        by_o0 = max(by0, cy0 - bezel_px)
                        bx_o1 = min(bx1, cx1 + bezel_px)
                        by_o1 = min(back_bot, cy1 + bezel_px)
                        bezel_mask = np.zeros((by_o1 - by_o0, bx_o1 - bx_o0), dtype=np.bool_)
                        bezel_mask[:, :] = True
                        bezel_mask[cy0 - by_o0:cy1 - by_o0, cx0 - bx_o0:cx1 - bx_o0] = False
                        bezel_col = np.array([24.0, 26.0, 32.0], dtype=np.float32)
                        enclosure_f32[by_o0:by_o1, bx_o0:bx_o1][bezel_mask] = (
                            enclosure_f32[by_o0:by_o1, bx_o0:bx_o1][bezel_mask] * 0.22 + bezel_col * 0.78
                        )
            else:
                # Floating Display Mode: spatial depth separation drop shadow + machined 3D bevel edge
                if settings.shadow_strength > 0.0:
                    sh_dx = max(4, int(round(sw * (0.010 + 0.024 * video_depth))))
                    sh_dy = max(6, int(round(sh * (0.012 + 0.028 * video_depth))))
                    sil = np.zeros((vh, vw), dtype=np.float32)
                    sy0 = max(by0, cy0 + sh_dy)
                    sy1 = min(back_bot, cy1 + sh_dy)
                    sx0 = max(bx0, cx0 + sh_dx)
                    sx1 = min(bx1, cx1 + sh_dx)
                    if sy1 > sy0 and sx1 > sx0:
                        sil[sy0:sy1, sx0:sx1] = 1.0
                    box_sy0 = max(by0, cy0 - int(round(sh * 0.08)))
                    box_sy1 = min(back_bot, cy1 + sh_dy + int(round(sh * 0.12)))
                    box_sx0 = max(bx0, cx0 - int(round(sw * 0.08)))
                    box_sx1 = min(bx1, cx1 + sh_dx + int(round(sw * 0.12)))
                    blur_k = max(21, int(round(min(vw, vh) * (0.022 + 0.032 * video_depth))) | 1)
                    soft_sh = cv2.GaussianBlur(sil[box_sy0:box_sy1, box_sx0:box_sx1], (blur_k, blur_k), 0)
                    drop_alpha = min(0.36, (0.16 + 0.16 * video_depth) * float(settings.shadow_strength))
                    enclosure_f32[box_sy0:box_sy1, box_sx0:box_sx1] *= (1.0 - drop_alpha * soft_sh[..., None])

                if not video_frameless:
                    bezel_px = max(1, int(round(min(vw, vh) * 0.0018)))
                    bx_o0, by_o0 = max(bx0, cx0 - bezel_px), max(by0, cy0 - bezel_px)
                    bx_o1, by_o1 = min(bx1, cx1 + bezel_px), min(back_bot, cy1 + bezel_px)
                    bezel_mask = np.zeros((by_o1 - by_o0, bx_o1 - bx_o0), dtype=np.bool_)
                    bezel_mask[:, :] = True
                    bezel_mask[cy0 - by_o0:cy1 - by_o0, cx0 - bx_o0:cx1 - bx_o0] = False
                    enclosure_f32[by_o0:by_o1, bx_o0:bx_o1][bezel_mask] = np.array([30.0, 32.0, 38.0], dtype=np.float32)
                    # Top/left subtle glass specular rim highlight strictly outside screen bounds
                    if cy0 > by0:
                        enclosure_f32[max(by0, cy0 - 1):cy0, bx_o0:bx_o1] = np.array([78.0, 82.0, 94.0], dtype=np.float32)
                    if cx0 > bx0:
                        enclosure_f32[by_o0:by_o1, max(bx0, cx0 - 1):cx0] = np.array([72.0, 76.0, 88.0], dtype=np.float32)

        enclosure_u8 = np.clip(np.round(enclosure_f32), 0, 255).astype(np.uint8)
        enclosure_img = Image.fromarray(enclosure_u8, mode="RGB")

        # Precompute floor reflection mask clipped strictly inside angled bottom chamber floor trapezoid
        # with soft horizontal edge feathering so there are zero straight vertical stripes on the floor.
        floor_h = max(2, oy1 - back_bot)
        floor_w = max(2, ox1 - ox0)
        floor_poly = np.array(
            [[bx0 - ox0, 0], [bx1 - ox0, 0], [floor_w, floor_h], [0, floor_h]],
            dtype=np.int32,
        )
        floor_poly_mask = np.zeros((floor_h, floor_w), dtype=np.float32)
        cv2.fillPoly(floor_poly_mask, [floor_poly], 1.0)
        horiz_band = np.zeros((floor_h, floor_w), dtype=np.float32)
        fl_c0, fl_c1 = max(0, cx0 - ox0), min(floor_w, cx1 - ox0)
        if fl_c1 > fl_c0:
            edge_span = max(12.0, (fl_c1 - fl_c0) * 0.14)
            xs_fl = np.arange(fl_c0, fl_c1, dtype=np.float32)
            edge_d = np.minimum(xs_fl - fl_c0, (fl_c1 - 1.0) - xs_fl)
            t_in = np.clip(edge_d / edge_span, 0.0, 1.0)
            horiz_band[:, fl_c0:fl_c1] = (t_in * t_in * (3.0 - 2.0 * t_in))[None, :]
        yy_f = np.linspace(1.0, 0.0, floor_h, dtype=np.float32)[:, None]
        floor_refl_alpha_val = 0.09 if display_mount == "floating" else 0.12
        floor_refl_mask = (floor_refl_alpha_val * (yy_f ** 2.0) * floor_poly_mask * horiz_band)[..., None]
        floor_rk = max(11, int(round(floor_h * 0.18)) | 1)

        # Precompute downsampled wall light-spill attenuation masks (zero interior clipping / distortion,
        # contrast-aware so bright white galleries stay clean while showcase walls pick up subtle live light).
        spill_w = max(64, vw // 4)
        spill_h = max(64, vh // 4)
        sx_s = spill_w / float(vw)
        sy_s = spill_h / float(vh)
        s_bx0, s_by0 = int(round(bx0 * sx_s)), int(round(by0 * sy_s))
        s_bx1, s_by1 = int(round(bx1 * sx_s)), int(round(back_bot * sy_s))
        s_ox0, s_oy0 = max(0, int(round(ox0 * sx_s))), max(0, int(round(oy0 * sy_s)))
        s_ox1, s_oy1 = min(spill_w, int(round(ox1 * sx_s))), min(spill_h, int(round(oy1 * sy_s)))

        yy_s, xx_s = np.mgrid[0:spill_h, 0:spill_w]
        in_outer_s = (xx_s >= s_ox0) & (xx_s < s_ox1) & (yy_s >= s_oy0) & (yy_s < s_oy1)

        # Exact mitered trapezoid masks for Left, Right, Ceiling, and Floor angled walls (zero rectangular corner seams)
        wall_l_w = np.zeros((spill_h, spill_w), dtype=np.float32)
        wall_r_w = np.zeros((spill_h, spill_w), dtype=np.float32)
        wall_t_w = np.zeros((spill_h, spill_w), dtype=np.float32)
        wall_b_w = np.zeros((spill_h, spill_w), dtype=np.float32)

        dl = np.where(s_bx0 > s_ox0, (xx_s - s_ox0) / float(max(1, s_bx0 - s_ox0)), 2.0)
        dr = np.where(s_ox1 > s_bx1, (s_ox1 - xx_s) / float(max(1, s_ox1 - s_bx1)), 2.0)
        dt = np.where(s_by0 > s_oy0, (yy_s - s_oy0) / float(max(1, s_by0 - s_oy0)), 2.0)
        db = np.where(s_oy1 > s_by1, (s_oy1 - yy_s) / float(max(1, s_oy1 - s_by1)), 2.0)

        in_back_s = (xx_s >= s_bx0) & (xx_s < s_bx1) & (yy_s >= s_by0) & (yy_s < s_by1)
        wall_zone = in_outer_s & (~in_back_s)

        if s_bx0 > s_ox0:
            is_l = wall_zone & (dl <= dr) & (dl <= dt) & (dl <= db)
            y_band_l = np.clip(1.0 - np.abs((yy_s - 0.5 * (s_by0 + s_by1)) / max(1.0, 0.72 * (s_oy1 - s_oy0))), 0.0, 1.0)
            wall_l_w = np.where(is_l, (np.clip(dl, 0.0, 1.0) ** 1.30) * (0.52 + 0.48 * y_band_l), 0.0).astype(np.float32)
        if s_ox1 > s_bx1:
            is_r = wall_zone & (dr < dl) & (dr <= dt) & (dr <= db)
            y_band_r = np.clip(1.0 - np.abs((yy_s - 0.5 * (s_by0 + s_by1)) / max(1.0, 0.72 * (s_oy1 - s_oy0))), 0.0, 1.0)
            wall_r_w = np.where(is_r, (np.clip(dr, 0.0, 1.0) ** 1.30) * (0.52 + 0.48 * y_band_r), 0.0).astype(np.float32)
        if s_by0 > s_oy0:
            is_t = wall_zone & (dt < dl) & (dt < dr) & (dt <= db)
            x_band_t = np.clip(1.0 - np.abs((xx_s - 0.5 * (s_bx0 + s_bx1)) / max(1.0, 0.72 * (s_ox1 - s_ox0))), 0.0, 1.0)
            wall_t_w = np.where(is_t, (np.clip(dt, 0.0, 1.0) ** 1.35) * (0.52 + 0.48 * x_band_t), 0.0).astype(np.float32)
        if s_oy1 > s_by1:
            is_b = wall_zone & (db < dl) & (db < dr) & (db < dt)
            x_band_b = np.clip(1.0 - np.abs((xx_s - 0.5 * (s_bx0 + s_bx1)) / max(1.0, 0.65 * (s_ox1 - s_ox0))), 0.0, 1.0)
            wall_b_w = np.where(is_b, (np.clip(db, 0.0, 1.0) ** 1.20) * (0.45 + 0.55 * x_band_b), 0.0).astype(np.float32)

        # Smooth diagonal transitions gently with a small blur clipped strictly to wall_zone
        wall_l_w = cv2.GaussianBlur(wall_l_w, (7, 7), 0) * wall_zone.astype(np.float32)
        wall_r_w = cv2.GaussianBlur(wall_r_w, (7, 7), 0) * wall_zone.astype(np.float32)
        wall_t_w = cv2.GaussianBlur(wall_t_w, (7, 7), 0) * wall_zone.astype(np.float32)
        wall_b_w = cv2.GaussianBlur(wall_b_w, (7, 7), 0) * wall_zone.astype(np.float32)

        wall_sum = np.maximum(1.0, wall_l_w + wall_r_w + wall_t_w + wall_b_w)
        wall_l_w /= wall_sum
        wall_r_w /= wall_sum
        wall_t_w /= wall_sum
        wall_b_w /= wall_sum
        wall_any_w = wall_l_w + wall_r_w + wall_t_w + wall_b_w

        enc_small_f32 = cv2.resize(enclosure_u8, (spill_w, spill_h), interpolation=cv2.INTER_AREA).astype(np.float32)
        enc_luma = (0.299 * enc_small_f32[..., 0] + 0.587 * enc_small_f32[..., 1] + 0.114 * enc_small_f32[..., 2]) / 255.0
        # Restrained contrast-aware screen spill: stronger in dark chambers (~15%), very gentle on white gallery walls (~4.5%)
        base_spill_gain = 0.165 if display_mount == "floating" else 0.135
        spill_strength_map = (base_spill_gain * (1.0 - 0.68 * enc_luma))[..., None]
        if display_mount == "floating":
            # Subtle ambient rear halo immediately around the floating slab on the back wall
            s_cx0, s_cy0 = int(round(cx0 * sx_s)), int(round(cy0 * sy_s))
            s_cx1, s_cy1 = int(round(cx1 * sx_s)), int(round(cy1 * sy_s))
            halo_m = np.zeros((spill_h, spill_w), dtype=np.float32)
            if s_cy1 > s_cy0 and s_cx1 > s_cx0:
                halo_m[s_cy0:s_cy1, s_cx0:s_cx1] = 1.0
                halo_m = cv2.GaussianBlur(halo_m, (15, 15), 0)
                halo_m[s_cy0:s_cy1, s_cx0:s_cx1] = 0.0
                back_mask_s = ((xx_s >= s_bx0) & (xx_s < s_bx1) & (yy_s >= s_by0) & (yy_s < s_by1)).astype(np.float32)
                wall_b_halo = halo_m * back_mask_s * 0.45
            else:
                wall_b_halo = None
        else:
            wall_b_halo = None

        has_any_spill = float(np.max(wall_any_w)) > 0.0

        def _render_original_frame(raw_rgb: np.ndarray) -> np.ndarray:
            frame_out = enclosure_u8.copy()
            if has_any_spill and cy1 > cy0 and cx1 > cx0:
                # 1. Sample a 12x12 light-field grid from the current untouched video frame
                lf = cv2.resize(raw_rgb, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32)
                edge_top = lf[:2, :, :].mean(axis=(0, 1))
                edge_bot = lf[-2:, :, :].mean(axis=(0, 1))
                edge_left = lf[:, :2, :].mean(axis=(0, 1))
                edge_right = lf[:, -2:, :].mean(axis=(0, 1))
                center_avg = lf[2:-2, 2:-2, :].mean(axis=(0, 1))

                # 2. Compute smooth per-wall bounce tint in quarter-res (fast & artifact-free)
                spill_rgb = (
                    wall_l_w[..., None] * edge_left
                    + wall_r_w[..., None] * edge_right
                    + wall_t_w[..., None] * edge_top
                    + wall_b_w[..., None] * edge_bot
                )
                if wall_b_halo is not None:
                    spill_rgb += wall_b_halo[..., None] * center_avg

                delta_small = (spill_rgb - enc_small_f32) * spill_strength_map * (wall_any_w[..., None] if wall_b_halo is None else np.clip(wall_any_w + wall_b_halo, 0.0, 1.0)[..., None])
                delta_full = cv2.resize(delta_small, (vw, vh), interpolation=cv2.INTER_LINEAR)
                # Blend delta only over interior region [oy0:oy1, ox0:ox1] cleanly
                roi = frame_out[oy0:oy1, ox0:ox1].astype(np.float32) + delta_full[oy0:oy1, ox0:ox1]
                frame_out[oy0:oy1, ox0:ox1] = np.clip(np.round(roi), 0, 255).astype(np.uint8)

            if cy1 > cy0 and cx1 > cx0:
                resized_rgb = np.array(
                    Image.fromarray(raw_rgb, mode="RGB").resize((sw, sh), Image.Resampling.LANCZOS),
                    dtype=np.uint8,
                )
                py0, px0 = cy0 - py, cx0 - px
                py1, px1 = py0 + (cy1 - cy0), px0 + (cx1 - cx0)
                vid_patch = resized_rgb[py0:py1, px0:px1]

                # Restrained perspective floor bounce reflection directly off the bottom fifth of the live video frame
                if oy1 > back_bot and (cy1 - cy0) >= 8:
                    src_bot_h = max(4, (cy1 - cy0) // 4)
                    bot_strip = cv2.flip(vid_patch[-src_bot_h:, :, :], 0)
                    refl_w = max(2, cx1 - cx0)
                    refl_resized = cv2.resize(bot_strip, (refl_w, floor_h), interpolation=cv2.INTER_LINEAR)
                    refl_blur = cv2.GaussianBlur(refl_resized, (floor_rk, floor_rk), 0).astype(np.float32)
                    fl_x0, fl_x1 = cx0 - ox0, cx1 - ox0
                    rm = floor_refl_mask[:, fl_x0:fl_x1]
                    floor_roi = frame_out[back_bot:oy1, cx0:cx1].astype(np.float32)
                    frame_out[back_bot:oy1, cx0:cx1] = np.clip(
                        np.round(floor_roi * (1.0 - rm) + refl_blur * rm), 0, 255
                    ).astype(np.uint8)

                frame_out[cy0:cy1, cx0:cx1] = vid_patch
            return frame_out

        rep_composite_arr = _render_original_frame(raw_frames[n_frames // 4 if n_frames >= 4 else 0])
        rep_final_img = Image.fromarray(rep_composite_arr, mode="RGB")
        rep_resized_cutout = rep_cutout.resize((sw, sh), Image.Resampling.LANCZOS)

        def _orig_frames() -> Iterator[np.ndarray]:
            for v_idx in range(spec.total_frames):
                k_idx = min(n_frames - 1, int(round((v_idx / float(max(1, spec.total_frames))) * n_frames)))
                yield _render_original_frame(raw_frames[k_idx])

        encoded = stream_encode_video_and_tiles(
            spec=spec,
            frame_generator=_orig_frames,
            progress_cb=progress_cb,
        )
        return rep_final_img, scaled_plan, rep_resized_cutout, resolved_palette, encoded, enclosure_img

    motion = None
    if replace_black:
        analysis_scale = min(1.0, 480 / max(subject_size))
        analysis_size = tuple(max(2, round(dim * analysis_scale)) for dim in subject_size)
        motion = SubjectMotion.from_samples(
            [_replacement_cutout(cv2.resize(frame, analysis_size, interpolation=cv2.INTER_AREA), bg_rgb)
             for frame in samples],
            (clip_x0, clip_y0 + round(cap_off_raw * sy_ratio), clip_x1, clip_y1),
            back_bot, min(clip_y1, outer_bot), subject_size, ps,
        )

    def _composite_single(fg_rgba: Image.Image, time: float = 0) -> np.ndarray:
        if motion is not None:
            placement, resized_fg, present = motion.place(fg_rgba, time)
            if not present and resized_fg.getbbox() is None:
                return base_arr.copy()
        else:
            placement = scaled_plan
            resized_fg = fg_rgba.resize((placement.width, placement.height), Image.Resampling.LANCZOS)
            present = True
        px, py, sw, sh = placement.x, placement.y, placement.width, placement.height
        fg_arr = np.asarray(resized_fg)
        alpha = fg_arr[..., 3]
        rgb = fg_arr[..., :3]

        # Base the moving floor shadow on the opaque subject instead of its effects.
        subject_bounds = _shadow_subject_bounds(alpha)
        if subject_bounds is not None:
            center_x, subject_w, bottom_y = subject_bounds
            sub_cx = px + round(center_x)
            sub_span_w = max(18, round(subject_w * 0.52))
            sub_bot_y = py + round(bottom_y)
        else:
            sub_cx = placement.shadow_cx
            sub_span_w = placement.shadow_rx
            sub_bot_y = py + sh

        elev_frac = max(0.0, min(0.45, (back_bot - sub_bot_y) / float(max(1, back_bot - by0))))
        if motion is not None and motion.grounded:
            sub_cx = placement.shadow_cx
            sub_span_w = placement.shadow_rx
            elev_frac = 0.0
        dyn_plan = PlacementPlan(
            x=px,
            y=py,
            width=sw,
            height=sh,
            shadow_cx=sub_cx,
            shadow_cy=placement.shadow_cy,
            shadow_rx=int(round(max(placement.shadow_rx * 0.65, sub_span_w) * (1.0 + 0.30 * elev_frac))),
            shadow_ry=max(4, int(round(placement.shadow_ry * (1.0 + 0.35 * elev_frac)))),
        )

        # Render dynamic per-frame chamber floor contact shadow directly onto clean base_arr
        eff_sh_strength = max(0.38 if settings.shadow_strength > 0 else 0.0, float(settings.shadow_strength))
        if not present:
            eff_sh_strength = 0.0
        if motion is not None and motion.grounded and eff_sh_strength > 0:
            eff_sh_strength = max(0.72, eff_sh_strength)
        frame_arr = _apply_floor_shadow(
            base_arr,
            plan=dyn_plan,
            shadow_strength=eff_sh_strength * (1.0 - 0.35 * elev_frac),
            geom_outer=scaled_outer,
            back_bottom_y=back_bot,
            mask_downsample=4,
        )

        # Soft mirror reflection on the 3D chamber floor beneath the animated 3D subject
        refl_strength = max(0.45 if bg_cfg.uniform_box else 0.72, eff_sh_strength) * (1.0 - 0.35 * elev_frac)
        if not present:
            refl_strength = 0.0
        elif motion is not None and not motion.grounded:
            refl_strength *= 0.22
        frame_arr = _apply_floor_reflection(
            frame_arr,
            resized_cutout=resized_fg,
            plan=dyn_plan,
            shadow_strength=refl_strength,
            back_bottom_y=back_bot,
            outer_bottom_y=outer_bot,
            contact_y=dyn_plan.shadow_cy if motion is not None and motion.grounded else None,
        )

        # Subtle contrast-aware 3D chamber glow bounce from moving cutout onto dark/showcase back wall
        ox0, oy0, ox1, oy1 = scaled_outer
        back_mean_luma = base_back_luma
        if back_mean_luma < 0.45 and subject_bounds is not None:
            fg_colors = rgb[alpha > 89]
            subj_rgb = fg_colors.mean(axis=0) if len(fg_colors) > 0 else np.array([220.0, 200.0, 175.0], dtype=np.float32)
            ap_small_y, ap_small_x = max(16, (oy1 - oy0) // 6), max(16, (ox1 - ox0) // 6)
            yg, xg = np.mgrid[0:ap_small_y, 0:ap_small_x].astype(np.float32)
            cx_n = (sub_cx - ox0) / float(max(1, ox1 - ox0)) * ap_small_x
            cy_n = (py + sh * 0.5 - oy0) / float(max(1, oy1 - oy0)) * ap_small_y
            dist2 = ((xg - cx_n) / max(1.0, ap_small_x * 0.48)) ** 2 + ((yg - cy_n) / max(1.0, ap_small_y * 0.48)) ** 2
            glow_m = np.exp(-dist2 * 1.4)[..., None] * (0.14 * (1.0 - back_mean_luma / 0.45))
            glow_full = cv2.resize(glow_m[..., 0], (ox1 - ox0, oy1 - oy0), interpolation=cv2.INTER_LINEAR)[..., None]
            roi_f = frame_arr[oy0:oy1, ox0:ox1].astype(np.float32)
            roi_f = roi_f * (1.0 - glow_full) + subj_rgb[None, None, :] * glow_full
            frame_arr[oy0:oy1, ox0:ox1] = np.clip(np.round(roi_f), 0, 255).astype(np.uint8)

        # Apply subtle 3D chamber rim glow behind cutout silhouette so 3D subject separates cleanly
        eff_rim_strength = max(0.14 if not bg_cfg.uniform_box else 0.10, float(bg_cfg.rim_light_strength))
        if eff_rim_strength > 0.0:
            frame_arr = apply_product_rim_light(
                frame_arr,
                cutout_rgba=resized_fg,
                px=px,
                py=py,
                accent_hex=(eff_accent or "#F8FAFC") if not bg_cfg.uniform_box else "#F8FAFC",
                strength=eff_rim_strength,
            )

        if frame_arr is base_arr:
            frame_arr = base_arr.copy()
        cy0, cy1 = max(clip_y0, py), min(clip_y1, py + sh)
        cx0, cx1 = max(clip_x0, px), min(clip_x1, px + sw)
        if cy1 > cy0 and cx1 > cx0:
            py0, px0 = cy0 - py, cx0 - px
            py1, px1 = py0 + (cy1 - cy0), px0 + (cx1 - cx0)
            ap = alpha[py0:py1, px0:px1].astype(np.float32) / 255.0
            roi = frame_arr[cy0:cy1, cx0:cx1]
            roi[:] = cv2.blendLinear(roi, rgb[py0:py1, px0:px1], 1.0 - ap, ap)
        return frame_arr

    base_back_luma = float(base_arr[by0:back_bot, bx0:bx1].mean()) / 255.0 if back_bot > by0 and bx1 > bx0 else 0.5
    rep_composite_arr = _composite_single(rep_cutout, rep_time if replace_black else 0)
    rep_final_img = Image.fromarray(rep_composite_arr, mode="RGB")
    if motion is not None:
        scaled_plan, rep_resized_cutout, _ = motion.place(rep_cutout, rep_time)
    else:
        rep_resized_cutout = rep_cutout.convert("RGBA").resize((sw, sh), Image.Resampling.LANCZOS)

    def _frames() -> Iterator[np.ndarray]:
        if replace_black:
            for frame_index, cutout in enumerate(
                _stream_black_cutouts(video_bytes, subject_size, spec.fps, spec.total_frames, bg_rgb)
            ):
                yield _composite_single(cutout, frame_index / max(1, spec.total_frames - 1))
            return
        for v_idx in range(spec.total_frames):
            k_idx = min(n_frames - 1, int(round((v_idx / float(max(1, spec.total_frames))) * n_frames)))
            yield _composite_single(keyed_frames[k_idx])

    def _encode_progress(stage: str, pct: int) -> None:
        if progress_cb:
            if (preserve_effects or replace_black) and stage == "complete":
                stage = "mp4_ready"
            progress_cb(stage, 35 + int(pct * (0.55 if preserve_effects else 0.65)))

    encoded = stream_encode_video_and_tiles(
        spec=spec,
        frame_generator=_frames,
        progress_cb=_encode_progress,
        rgb_to_bt709=preserve_effects or replace_black,
    )
    if preserve_effects:
        if progress_cb:
            progress_cb("transparent_export", 90)
        encoded = replace(
            _restore_mp4_soundtrack(encoded, video_bytes),
            alpha_webm_bytes=_encode_transparent_video(keyed_frames, src_fps, settings.video_quality, video_bytes),
            alpha_mov_bytes=(
                _encode_transparent_video(keyed_frames, src_fps, source_video=video_bytes, lossless_rgb=True)
                if bg_cfg.video_lossless_export else None
            ),
        )
        if progress_cb:
            progress_cb("complete", 100)
    elif replace_black:
        encoded = _restore_mp4_soundtrack(encoded, video_bytes)
        if progress_cb:
            progress_cb("complete", 100)
    return rep_final_img, scaled_plan, rep_resized_cutout, resolved_palette, encoded, None


def export_video_in_spaceframe(
    video_bytes: bytes,
    settings: RenderSettings,
    caption: str | None = None,
    custom_bg_image: Image.Image | None = None,
    rembg_model: str = "isnet-general-use",
    progress_cb: Callable[[str, int], None] | None = None,
) -> tuple[Image.Image, PlacementPlan, Image.Image, PaletteSuggestion | None, EncodedVideoResult]:
    """Composite a video inside the 3D SpaceFrame box and return standard 5-tuple result."""
    rep_img, plan, cutout, pal, enc, _ = export_video_with_enclosure(
        video_bytes=video_bytes,
        settings=settings,
        caption=caption,
        custom_bg_image=custom_bg_image,
        rembg_model=rembg_model,
        progress_cb=progress_cb,
    )
    return rep_img, plan, cutout, pal, enc
