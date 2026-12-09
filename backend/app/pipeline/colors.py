"""Dominant product color extraction (k-means) and hue-based theme ranking."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np
from PIL import Image

from app.schemas.theme import ThemeDefinition, ThemeSuggestionItem


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    clean = hex_color.lstrip("#")
    return (int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16))


def extract_dominant_colors(cutout_rgba: Image.Image, k: int = 4) -> tuple[str, list[str]]:
    """Extract dominant product color and palette using k-means on opaque cutout pixels."""
    arr = np.array(cutout_rgba.convert("RGBA"), dtype=np.uint8)
    opaque_pixels = arr[arr[..., 3] >= 200][:, :3]
    if len(opaque_pixels) == 0:
        opaque_pixels = arr[arr[..., 3] > 20][:, :3]
    if len(opaque_pixels) == 0:
        return "#808080", ["#808080"]

    # Subsample deterministically for speed (< 10ms)
    if len(opaque_pixels) > 4000:
        step = max(1, len(opaque_pixels) // 4000)
        opaque_pixels = opaque_pixels[::step]

    unique_count = len(np.unique(opaque_pixels, axis=0))
    clusters = max(1, min(k, unique_count))
    samples = opaque_pixels.astype(np.float32)

    if clusters == 1:
        mean_rgb = tuple(int(round(v)) for v in np.mean(samples, axis=0))
        hex_val = _rgb_to_hex(mean_rgb)  # type: ignore[arg-type]
        return hex_val, [hex_val]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        samples,
        clusters,
        None,
        criteria,
        attempts=3,
        flags=cv2.KMEANS_PP_CENTERS,
    )

    counts = np.bincount(labels.flatten(), minlength=clusters)
    order = np.argsort(-counts)

    palette: list[str] = []
    # Prefer a vibrant cluster if one exists with meaningful weight (>= 12%), else largest cluster
    best_vibrant: str | None = None
    total = float(np.sum(counts))
    for idx in order:
        rgb = tuple(int(np.clip(round(v), 0, 255)) for v in centers[idx])
        hex_val = _rgb_to_hex(rgb)  # type: ignore[arg-type]
        palette.append(hex_val)
        _, sat, val = colorsys.rgb_to_hsv(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
        if best_vibrant is None and (counts[idx] / total) >= 0.12 and sat >= 0.25 and val >= 0.15:
            best_vibrant = hex_val

    dominant = best_vibrant or palette[0]
    return dominant, palette


def _hsv(hex_color: str) -> tuple[float, float, float]:
    r, g, b = _hex_to_rgb(hex_color)
    return colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)


def rank_themes_by_color(
    dominant_hex: str,
    themes: list[ThemeDefinition],
) -> list[ThemeSuggestionItem]:
    """Rank themes by hue/tone similarity to the product's dominant color."""
    p_h, p_s, p_v = _hsv(dominant_hex)
    ranked: list[ThemeSuggestionItem] = []

    for theme in themes:
        candidates = [theme.accent_color, theme.gradient_colors[-1]]
        best_dist_deg = 180.0
        best_score = 0.0

        for cand in candidates:
            t_h, t_s, t_v = _hsv(cand)
            dh = abs(p_h - t_h)
            hue_deg = min(dh, 1.0 - dh) * 360.0

            if p_s < 0.18:
                # Neutral product (black/white/silver): score by value & low-saturation harmony
                val_diff = abs(p_v - t_v)
                sat_bonus = 0.25 if t_s < 0.35 else 0.0
                score = max(0.0, min(1.0, 0.78 - 0.55 * val_diff + sat_bonus))
                eff_deg = val_diff * 90.0
            else:
                hue_score = 1.0 - (hue_deg / 180.0)
                sat_align = 1.0 - 0.25 * abs(p_s - t_s)
                score = max(0.0, min(1.0, hue_score * sat_align))
                eff_deg = hue_deg

            if score > best_score:
                best_score = score
                best_dist_deg = eff_deg

        ranked.append(
            ThemeSuggestionItem(
                theme=theme,
                match_score=round(best_score, 4),
                hue_distance_deg=round(best_dist_deg, 2),
            )
        )

    ranked.sort(key=lambda item: item.match_score, reverse=True)
    return ranked

