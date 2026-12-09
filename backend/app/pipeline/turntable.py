"""Turntable 360 pipeline: frame extraction, temporal rembg, alignment, exposure, loop closure."""

from __future__ import annotations

import io
import logging
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.pipeline.cutout import (
    _default_segmenter,
    _suppress_reflections_and_keep_largest_component,
    auto_crop_rgba,
    clean_cutout_edges,
)

logger = logging.getLogger(__name__)


@dataclass
class TurntableResult:
    """Processed, aligned, and 360-loop-trimmed RGBA sequence."""

    cutout_frames: list[Image.Image]
    loop_closed_at_index: int
    raw_frame_count: int


def extract_frames_from_video(video_bytes: bytes, max_frames: int = 72) -> list[Image.Image]:
    """Extract evenly sampled RGB frames from an uploaded MP4/MOV/WEBM turntable video."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)

    try:
        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            raise ValueError("Unable to open uploaded video file.")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_frames: list[Image.Image] = []
        step = max(1, total // max_frames) if total > max_frames else 1
        idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if idx % step == 0:
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                raw_frames.append(Image.fromarray(rgb, mode="RGB"))
                if len(raw_frames) >= max_frames:
                    break
            idx += 1
        cap.release()

        if len(raw_frames) < 2:
            raise ValueError("Turntable video must contain at least 2 readable frames.")
        return raw_frames
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def load_frames_from_images(image_bytes_list: list[bytes]) -> list[Image.Image]:
    """Load and EXIF-orient multiple uploaded product rotation photos."""
    frames: list[Image.Image] = []
    for raw in image_bytes_list:
        with Image.open(io.BytesIO(raw)) as img:
            oriented = ImageOps.exif_transpose(img)
            if oriented.mode in ("RGBA", "LA"):
                frames.append(oriented.convert("RGBA"))
            else:
                frames.append(oriented.convert("RGB"))
    if len(frames) < 2:
        raise ValueError("Turntable photo mode requires at least 2 photos (24-72 recommended).")
    return frames


def extract_turntable_cutouts_temporal(
    frames: list[Image.Image],
    model_name: str = "isnet-general-use",
    segmenter: Callable[[Image.Image, str], Image.Image] | None = None,
) -> list[Image.Image]:
    """Remove background per frame with temporal alpha consistency (never alters product pixels)."""
    seg_fn = segmenter or _default_segmenter
    cutouts: list[Image.Image] = []
    prev_alpha: np.ndarray | None = None

    for frame in frames:
        has_alpha = frame.mode == "RGBA"
        orig_rgb = frame.convert("RGB")

        if has_alpha:
            raw_alpha = np.array(frame, dtype=np.uint8)[..., 3]
            if not (np.any(raw_alpha < 15) and np.any(raw_alpha > 200)):
                has_alpha = False

        if not has_alpha:
            seg = seg_fn(orig_rgb, model_name).convert("RGBA")
            raw_alpha = np.array(seg, dtype=np.uint8)[..., 3]

        # Temporal prior: suppress sudden isolated blobs outside dilated previous mask, smooth boundary
        if prev_alpha is not None and prev_alpha.shape == raw_alpha.shape:
            prior_support = cv2.dilate(
                (prev_alpha > 40).astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
                iterations=1,
            )
            constrained = np.where(prior_support > 0, raw_alpha, np.where(raw_alpha > 210, raw_alpha, 0))
            # Gentle temporal blend only in semi-transparent transition zone (never degrades opaque core)
            trans_zone = (constrained > 10) & (constrained < 235)
            blended = (0.82 * constrained.astype(np.float32) + 0.18 * prev_alpha.astype(np.float32))
            raw_alpha = np.where(trans_zone, np.clip(np.round(blended), 0, 255).astype(np.uint8), constrained)

        raw_alpha = _suppress_reflections_and_keep_largest_component(raw_alpha)
        prev_alpha = raw_alpha.copy()

        cleaned = clean_cutout_edges(orig_rgb, raw_alpha, feather_px=1.5)
        cutouts.append(auto_crop_rgba(cleaned, padding_px=4))

    return cutouts


def align_and_normalize_cutouts(cutouts: list[Image.Image]) -> list[Image.Image]:
    """Center products horizontally, align baseline, normalize scale & gentle exposure drift."""
    if not cutouts:
        return []

    max_w = max(c.width for c in cutouts)
    max_h = max(c.height for c in cutouts)
    # Use 90th-percentile height to avoid jitter from one outlier frame
    heights = [c.height for c in cutouts]
    ref_h = float(np.percentile(heights, 90))

    # Measure per-frame opaque luminance for optional exposure stabilization
    lums: list[float] = []
    for c in cutouts:
        arr = np.array(c, dtype=np.uint8)
        opaque = arr[..., 3] >= 200
        if np.any(opaque):
            lums.append(float(np.mean(arr[opaque, :3])))
        else:
            lums.append(128.0)
    median_lum = float(np.median(lums)) if lums else 128.0

    canvas_w = max(64, int(round(max_w * 1.12)))
    canvas_h = max(64, int(round(max_h * 1.12)))
    baseline_y = int(round(canvas_h * 0.92))

    aligned: list[Image.Image] = []
    for idx, c in enumerate(cutouts):
        arr = np.array(c, dtype=np.uint8)
        alpha = arr[..., 3]
        ys, xs = np.where(alpha >= 128)
        if len(xs) == 0:
            aligned.append(c.resize((canvas_w, canvas_h), Image.Resampling.LANCZOS))
            continue

        # Normalize scale gently only if frame height deviates > 6% from reference
        cur_h = float(ys.max() - ys.min() + 1)
        scale_ratio = ref_h / max(1.0, cur_h)
        if abs(scale_ratio - 1.0) > 0.06:
            scale_ratio = max(0.85, min(1.18, scale_ratio))
            nw = max(1, int(round(c.width * scale_ratio)))
            nh = max(1, int(round(c.height * scale_ratio)))
            cur_img = c.resize((nw, nh), Image.Resampling.LANCZOS)
        else:
            cur_img = c

        # Exposure normalization: only if frame brightness deviates > 4% from sequence median
        cur_lum = lums[idx]
        if cur_lum > 10.0 and abs(cur_lum - median_lum) / median_lum > 0.04:
            gain = max(0.86, min(1.15, median_lum / cur_lum))
            c_arr = np.array(cur_img, dtype=np.float32)
            c_arr[..., :3] = np.clip(c_arr[..., :3] * gain, 0, 255)
            cur_img = Image.fromarray(c_arr.astype(np.uint8), mode="RGBA")

        # Center horizontally by opaque centroid X and align bottom baseline
        c_arr2 = np.array(cur_img, dtype=np.uint8)
        ys2, xs2 = np.where(c_arr2[..., 3] >= 128)
        cx = int(round(float(np.mean(xs2)))) if len(xs2) else cur_img.width // 2
        bot = int(ys2.max()) if len(ys2) else cur_img.height

        paste_x = canvas_w // 2 - cx
        paste_y = baseline_y - bot

        canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
        canvas.alpha_composite(cur_img, dest=(paste_x, paste_y))
        aligned.append(canvas)

    return aligned


def detect_loop_closure(aligned_frames: list[Image.Image]) -> int:
    """Find the frame index in the second half that best matches frame 0 (360-degree closure).

    Returns the slice end index `trim_end` so `aligned_frames[:trim_end]` forms a seamless loop.
    """
    n = len(aligned_frames)
    if n < 8:
        return n

    def _descriptor(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        thumb = img.resize((64, 64), Image.Resampling.BILINEAR)
        arr = np.array(thumb, dtype=np.float32)
        alpha = (arr[..., 3] > 128).astype(np.float32)
        gray = cv2.cvtColor(arr[..., :3].astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        return gray * alpha, alpha

    g0, a0 = _descriptor(aligned_frames[0])
    g0_norm = g0 - np.mean(g0)
    denom0 = float(np.sqrt(np.sum(g0_norm ** 2))) + 1e-6

    start_idx = max(4, n // 2)
    best_idx = n
    best_score = -1.0

    for i in range(start_idx, n):
        gi, ai = _descriptor(aligned_frames[i])
        inter = float(np.sum(np.minimum(a0, ai)))
        union = float(np.sum(np.maximum(a0, ai))) + 1e-6
        iou = inter / union

        gi_norm = gi - np.mean(gi)
        denom_i = float(np.sqrt(np.sum(gi_norm ** 2))) + 1e-6
        ncc = float(np.sum(g0_norm * gi_norm)) / (denom0 * denom_i)

        score = 0.45 * iou + 0.55 * ncc
        if score > best_score:
            best_score = score
            best_idx = i

    # Trim at best closure point if it strongly matches frame 0 and leaves a clean rotation
    if best_score >= 0.80 and best_idx >= max(6, int(n * 0.55)):
        return best_idx
    return n


def process_turntable_sequence(
    frames: list[Image.Image],
    model_name: str = "isnet-general-use",
    segmenter: Callable[[Image.Image, str], Image.Image] | None = None,
) -> TurntableResult:
    """Run full turntable cutout + alignment + loop closure trimming."""
    cutouts = extract_turntable_cutouts_temporal(frames, model_name=model_name, segmenter=segmenter)
    aligned = align_and_normalize_cutouts(cutouts)
    trim_end = detect_loop_closure(aligned)
    trimmed = aligned[:trim_end]
    return TurntableResult(
        cutout_frames=trimmed,
        loop_closed_at_index=trim_end,
        raw_frame_count=len(frames),
    )
