"""Background removal, tight product auto-cropping, 1-2px feathering, and edge defringing."""

from __future__ import annotations

import io
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

_SESSION_LOCK = threading.Lock()
_REMBG_SESSIONS: dict[str, object] = {}


def _ensure_u2net_home() -> None:
    """Point rembg/pooch cache to workspace data/u2net when local model exists or HOME is unwritable."""
    if os.environ.get("U2NET_HOME"):
        return
    workspace_u2net = Path(__file__).resolve().parents[2] / "data" / "u2net"
    workspace_u2net.mkdir(parents=True, exist_ok=True)
    os.environ["U2NET_HOME"] = str(workspace_u2net)


_ensure_u2net_home()


def get_rembg_session(model_name: str):
    """Return a cached rembg ONNX session to keep CPU/CoreML inference fast across batches."""
    with _SESSION_LOCK:
        if model_name not in _REMBG_SESSIONS:
            _ensure_u2net_home()
            import onnxruntime as ort
            from rembg import new_session

            avail = set(ort.get_available_providers())
            providers = [
                p for p in ("CoreMLExecutionProvider", "CPUExecutionProvider") if p in avail
            ] or ["CPUExecutionProvider"]
            logger.info(
                "Initializing rembg session for model '%s' (providers=%s, U2NET_HOME=%s)...",
                model_name,
                providers,
                os.environ.get("U2NET_HOME"),
            )
            try:
                _REMBG_SESSIONS[model_name] = new_session(model_name, providers=providers)
            except TypeError:
                _REMBG_SESSIONS[model_name] = new_session(model_name)
        return _REMBG_SESSIONS[model_name]


def _default_segmenter(image: Image.Image, model_name: str) -> Image.Image:
    from rembg import remove

    session = get_rembg_session(model_name)
    result = remove(image, session=session)
    if not isinstance(result, Image.Image):
        result = Image.open(io.BytesIO(result))
    return result.convert("RGBA")


def _suppress_reflections_and_keep_largest_component(alpha: np.ndarray) -> np.ndarray:
    """Clean raw rembg alpha to strip studio floor reflections, streaks, and stray noise.

    Steps:
    1. Alpha threshold faint background haze (< 45 -> 0).
    2. Identify strong foreground cores (alpha >= 95, fallback >= 45) and keep ONLY
       the largest connected component so detached floor reflections vanish.
    3. Remove faint semi-transparent bottom residue hanging below the solid product base.
    """
    cleaned = np.where(alpha < 45, 0, alpha).astype(np.uint8)
    core_mask = (cleaned >= 95).astype(np.uint8)
    if not np.any(core_mask):
        core_mask = (cleaned >= 45).astype(np.uint8)
    if not np.any(core_mask):
        raise ValueError("Background removal produced an empty foreground mask.")

    # Keep largest connected component on core foreground mask
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(core_mask, connectivity=8)
    if num_labels <= 1:
        raise ValueError("Background removal produced an empty foreground mask.")

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    largest_mask = (labels == largest_label).astype(np.uint8)

    # Allow 2px anti-aliased fringe directly attached to the largest component
    support_mask = cv2.dilate(
        largest_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    )
    cleaned = np.where(support_mask > 0, cleaned, 0).astype(np.uint8)

    # Suppress faint semi-transparent bottom residue (e.g., weak floor reflection attached at base)
    solid_ys, _ = np.where(cleaned >= 180)
    if len(solid_ys) > 0:
        solid_top = int(solid_ys.min())
        solid_bottom = int(solid_ys.max())
        solid_height = max(1, solid_bottom - solid_top)
        # Any translucent haze (alpha < 170) below solid product base + tiny 2px bevel is reflection
        cutoff_y = min(cleaned.shape[0], solid_bottom + 2)
        if cutoff_y < cleaned.shape[0]:
            below = cleaned[cutoff_y:, :]
            cleaned[cutoff_y:, :] = np.where(below < 170, 0, below)

        # Also check the bottom 12% of the solid bounding box for thin low-alpha vertical streaks
        tail_start = solid_top + int(round(solid_height * 0.88))
        if tail_start < solid_bottom:
            row_solid_counts = np.sum(cleaned[solid_top:solid_bottom + 1, :] >= 180, axis=1)
            median_width = float(np.median(row_solid_counts)) if len(row_solid_counts) else 0.0
            if median_width > 12.0:
                for y in range(tail_start, cleaned.shape[0]):
                    opaque_in_row = int(np.sum(cleaned[y, :] >= 190))
                    translucent_in_row = int(np.sum((cleaned[y, :] > 0) & (cleaned[y, :] < 175)))
                    if opaque_in_row < median_width * 0.12 and translucent_in_row > 0:
                        cleaned[y, :] = np.where(cleaned[y, :] < 185, 0, cleaned[y, :])

    return cleaned


def clean_cutout_edges(
    original_rgb: Image.Image,
    alpha_mask: np.ndarray,
    feather_px: float = 1.5,
) -> Image.Image:
    """Clean cutout alpha edges while keeping interior opaque product pixels 100% untouched.

    - Applies alpha thresholding, largest connected component filtering, and bottom
      reflection/streak removal.
    - Applies a 1-2px inward feather strictly on the outer perimeter ring.
    - Defringes semi-transparent edge pixels (1 <= alpha < 235) by replacing their
      RGB values with the nearest opaque foreground color so background halos disappear.
    - Preserves all interior opaque pixels (alpha >= 235) bit-for-bit from `original_rgb`.
    """
    orig_arr = np.array(original_rgb.convert("RGB"), dtype=np.uint8)
    alpha = _suppress_reflections_and_keep_largest_component(alpha_mask.astype(np.uint8))

    # Heal tiny specular-reflection pinholes enclosed inside the foreground silhouette
    # (e.g., bright studio highlights on glossy cans/bottles that rembg marks transparent)
    # without filling real structural openings such as mug handles (>1% of foreground area).
    holes_inv = (alpha < 180).astype(np.uint8)
    padded_inv = np.pad(holes_inv, pad_width=1, mode="constant", constant_values=1)
    n_h, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(padded_inv, connectivity=8)
    bg_label = int(h_labels[0, 0])
    fg_area = int((alpha >= 180).sum())
    max_hole_area = max(240, int(fg_area * 0.01))
    if n_h > 2:
        inner_labels = h_labels[1:-1, 1:-1]
        for lbl in range(1, n_h):
            if lbl == bg_label:
                continue
            area = int(h_stats[lbl, cv2.CC_STAT_AREA])
            if area <= max_hole_area:
                alpha[inner_labels == lbl] = 255

    # Identify core foreground vs boundary ring
    binary_fg = (alpha > 20).astype(np.uint8)
    if not np.any(binary_fg):
        raise ValueError("Background removal produced an empty foreground mask.")

    # Erode by 2px to locate safe interior pixels whose alpha & RGB must never degrade
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(binary_fg, kernel, iterations=2)

    # Smooth alpha only along the outer edge using a small Gaussian blur
    blur_sigma = max(0.5, min(2.0, feather_px))
    blurred_alpha = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    # Keep interior opaque pixels at full opacity (255) and prevent edge bleed outside original support
    cleaned_alpha = np.where(eroded > 0, np.maximum(alpha, 255), blurred_alpha)
    cleaned_alpha = np.where(alpha == 0, 0.0, cleaned_alpha)
    cleaned_alpha_u8 = np.clip(np.round(cleaned_alpha), 0, 255).astype(np.uint8)

    # Defringe: pull RGB of semi-transparent edge pixels from nearest solid foreground pixel
    solid_mask = cleaned_alpha_u8 >= 235
    if np.any(solid_mask):
        # Dilate solid foreground RGB outward by 4px to cover halo fringes
        fg_rgb = orig_arr.copy()
        dilated_rgb = cv2.dilate(fg_rgb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
        fringe_mask = (cleaned_alpha_u8 > 0) & (~solid_mask)
        final_rgb = np.where(fringe_mask[..., None], dilated_rgb, orig_arr)
    else:
        final_rgb = orig_arr

    rgba = np.dstack([final_rgb, cleaned_alpha_u8])
    return Image.fromarray(rgba, mode="RGBA")


def auto_crop_rgba(rgba_image: Image.Image, alpha_threshold: int = 12, padding_px: int = 4) -> Image.Image:
    """Auto-crop an RGBA cutout tightly around non-transparent product bounds."""
    arr = np.array(rgba_image.convert("RGBA"), dtype=np.uint8)
    alpha = arr[..., 3]
    ys, xs = np.where(alpha > alpha_threshold)
    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("No visible product pixels detected after background removal.")

    h, w = alpha.shape
    x0 = max(0, int(xs.min()) - padding_px)
    y0 = max(0, int(ys.min()) - padding_px)
    x1 = min(w, int(xs.max()) + 1 + padding_px)
    y1 = min(h, int(ys.max()) + 1 + padding_px)
    return rgba_image.crop((x0, y0, x1, y1))


def extract_product_cutout(
    image_bytes: bytes,
    model_name: str = "isnet-general-use",
    feather_px: float = 1.5,
    segmenter: Callable[[Image.Image, str], Image.Image] | None = None,
) -> Image.Image:
    """Remove background, preserve original product pixels, defringe edges, and auto-crop.

    Args:
        image_bytes: Raw JPG/PNG/WEBP bytes.
        model_name: rembg model name (e.g., 'isnet-general-use' or 'u2net').
        feather_px: Edge feather radius in pixels (1-2 px recommended).
        segmenter: Optional custom segmentation function for testing or custom models.
    """
    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        oriented = ImageOps.exif_transpose(raw_img)
        has_alpha = oriented.mode in ("RGBA", "LA") or (
            oriented.mode == "P" and "transparency" in oriented.info
        )
        orig_rgba = oriented.convert("RGBA")
        orig_rgb = orig_rgba.convert("RGB")

    # If the user already uploaded a clean transparent PNG cutout, respect its alpha channel directly
    if has_alpha:
        alpha_arr = np.array(orig_rgba, dtype=np.uint8)[..., 3]
        if np.any(alpha_arr < 15) and np.any(alpha_arr > 200):
            cleaned = clean_cutout_edges(orig_rgb, alpha_arr, feather_px=feather_px)
            return auto_crop_rgba(cleaned)

    seg_fn = segmenter or _default_segmenter
    segmented = seg_fn(orig_rgb, model_name).convert("RGBA")
    alpha_arr = np.array(segmented, dtype=np.uint8)[..., 3]

    cleaned = clean_cutout_edges(orig_rgb, alpha_arr, feather_px=feather_px)
    return auto_crop_rgba(cleaned)

