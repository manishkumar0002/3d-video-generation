"""Procedural Campaign Creative backgrounds and looping atmospheric effects."""

from __future__ import annotations

import math

import cv2
import numpy as np

from app.pipeline.video_core import apply_tpdf_dither
from app.templates.specs import hex_to_rgb


def render_gradient_vignette_noise(
    width: int,
    height: int,
    gradient_colors: list[str],
    seed: int = 42,
) -> np.ndarray:
    """Layer 1: procedural multi-stop float32 gradient + vignette + TPDF dithering (banding-free)."""
    stops = [np.array(hex_to_rgb(c), dtype=np.float32) for c in gradient_colors]
    if len(stops) == 2:
        stops = [stops[0], (stops[0] + stops[1]) * 0.5, stops[1]]

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = xx / max(1, width - 1)
    ny = yy / max(1, height - 1)

    # Diagonal studio sweep blended with radial depth
    t = np.clip(0.58 * nx + 0.42 * ny, 0.0, 1.0)
    low_t = np.clip(t * 2.0, 0.0, 1.0)[..., None]
    high_t = np.clip((t - 0.5) * 2.0, 0.0, 1.0)[..., None]
    grad = np.where(
        t[..., None] < 0.5,
        stops[0][None, None, :] * (1.0 - low_t) + stops[1][None, None, :] * low_t,
        stops[1][None, None, :] * (1.0 - high_t) + stops[2][None, None, :] * high_t,
    )

    # Subtle radial vignette darkening corners for hero pop
    dist = np.sqrt(((nx - 0.5) * 1.35) ** 2 + ((ny - 0.45) * 1.25) ** 2)
    vignette = np.clip(1.06 - 0.32 * (dist ** 1.7), 0.62, 1.04)[..., None]
    canvas = grad * vignette

    # Triangular PDF dithering (~0.8% noise) prevents 8-bit & yuv420p gradient banding
    return apply_tpdf_dither(canvas, seed=seed, lsb_amplitude=2.0)


def _periodic_smoke_field(
    width: int,
    height: int,
    phase: float,
    seed: int,
) -> np.ndarray:
    """Generate smooth multi-octave 2D smoke/noise plumes that loop seamlessly with phase in [0, 1)."""
    # Compute at low resolution then upscale for silky smooth organic plumes and fast CPU runtime
    lw = max(96, width // 10)
    lh = max(54, height // 10)
    yy, xx = np.mgrid[0:lh, 0:lw].astype(np.float32)
    u = xx / max(1, lw)
    v = yy / max(1, lh)

    rng = np.random.default_rng(seed=seed)
    field = np.zeros((lh, lw), dtype=np.float32)
    two_pi = 2.0 * math.pi
    for octave, weight in [(1.0, 0.52), (2.2, 0.30), (4.5, 0.18)]:
        p1 = float(rng.uniform(0, two_pi))
        p2 = float(rng.uniform(0, two_pi))
        wave = (
            np.sin(two_pi * (u * octave + phase) + p1)
            * np.cos(two_pi * (v * octave - phase * 0.5) + p2)
            + 0.5 * np.sin(two_pi * ((u + v) * octave * 0.8 + phase) + p1 * 0.7)
        )
        field += weight * wave

    field = (field - field.min()) / max(1e-5, field.max() - field.min())
    field = np.power(field, 1.65)
    upscaled = cv2.resize(field, (width, height), interpolation=cv2.INTER_CUBIC)
    k = max(21, int(round(min(width, height) * 0.04)) | 1)
    return cv2.GaussianBlur(upscaled, (k, k), 0)


def render_procedural_effect(
    canvas_rgb: np.ndarray,
    effect_type: str,
    accent_color: str,
    glow_intensity: float,
    focus_center: tuple[int, int],
    phase: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """Layer 2: deterministic procedural campaign effect supporting seamless phase in [0, 1)."""
    h, w, _ = canvas_rgb.shape
    accent = np.array(hex_to_rgb(accent_color), dtype=np.float32)
    out = canvas_rgb.astype(np.float32)
    strength = float(np.clip(glow_intensity, 0.0, 1.0))

    # Base radial spotlight behind hero product (suppressed on bright backdrops to avoid white blowout)
    canvas_luma = float(out.mean()) / 255.0 if out.size > 0 else 0.5
    spot_gain = 0.42 if canvas_luma < 0.45 else (0.12 if canvas_luma < 0.65 else 0.0)
    cx, cy = focus_center
    glow_map = np.zeros((h, w), dtype=np.float32)
    rx = max(40, int(round(w * 0.28)))
    ry = max(40, int(round(h * 0.38)))
    cv2.ellipse(glow_map, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
    gk = max(51, int(round(min(w, h) * 0.18)) | 1)
    glow_map = cv2.GaussianBlur(glow_map, (gk, gk), 0)
    if spot_gain > 0.0:
        out = np.clip(out + glow_map[..., None] * accent[None, None, :] * (spot_gain * strength), 0, 255)

    if effect_type == "none" or strength <= 0.01:
        return np.clip(out, 0, 255).astype(np.uint8)

    two_pi = 2.0 * math.pi

    if effect_type == "silk_smoke":
        smoke = _periodic_smoke_field(w, h, phase=phase, seed=seed)
        # Concentrate smoke plumes behind/around the hero zone
        ribbon = np.clip(smoke * (0.55 + 0.65 * glow_map), 0.0, 1.0)
        out = out + ribbon[..., None] * (0.55 * accent + 0.45 * 255.0) * (0.36 * strength)

    elif effect_type == "particles":
        rng = np.random.default_rng(seed=seed + 7)
        layer = np.zeros((h, w), dtype=np.float32)
        count = 48
        for _ in range(count):
            bx = float(rng.uniform(0.05, 0.95)) * w
            by = float(rng.uniform(0.08, 0.92)) * h
            amp_x = float(rng.uniform(8.0, 28.0))
            amp_y = float(rng.uniform(10.0, 34.0))
            off = float(rng.uniform(0.0, two_pi))
            radius = int(rng.integers(max(2, int(w * 0.002)), max(5, int(w * 0.008))))
            bright = float(rng.uniform(0.45, 1.0))
            px_fp = int(round((bx + amp_x * math.sin(two_pi * phase + off)) * 16.0))
            py_fp = int(round((by + amp_y * math.cos(two_pi * phase + off * 1.3)) * 16.0))
            if 0 <= px_fp < w * 16 and 0 <= py_fp < h * 16:
                cv2.circle(layer, (px_fp, py_fp), radius * 16, bright, -1, lineType=cv2.LINE_AA, shift=4)
        pk = max(7, int(round(min(w, h) * 0.012)) | 1)
        bloom = cv2.GaussianBlur(layer, (pk, pk), 0)
        out = out + (0.65 * layer + 0.85 * bloom)[..., None] * (0.65 * accent + 90.0) * strength

    elif effect_type == "bokeh":
        rng = np.random.default_rng(seed=seed + 13)
        layer = np.zeros((h, w), dtype=np.float32)
        for _ in range(22):
            bx = float(rng.uniform(0.05, 0.95)) * w
            by = float(rng.uniform(0.08, 0.92)) * h
            off = float(rng.uniform(0.0, two_pi))
            rad = int(rng.uniform(min(w, h) * 0.02, min(w, h) * 0.065))
            px_fp = int(round((bx + 18.0 * math.sin(two_pi * phase + off)) * 16.0))
            py_fp = int(round((by + 12.0 * math.cos(two_pi * phase + off)) * 16.0))
            val = 0.22 + 0.14 * math.sin(two_pi * phase + off)
            cv2.circle(layer, (px_fp, py_fp), rad * 16, max(0.08, val), -1, lineType=cv2.LINE_AA, shift=4)
        bk = max(15, int(round(min(w, h) * 0.03)) | 1)
        layer = cv2.GaussianBlur(layer, (bk, bk), 0)
        out = out + layer[..., None] * (0.6 * accent + 102.0) * (0.65 * strength)

    elif effect_type == "light_rays":
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        origin_x = w * (0.18 + 0.06 * math.sin(two_pi * phase))
        origin_y = -h * 0.15
        angle = np.arctan2(yy - origin_y, xx - origin_x)
        rays = np.power(np.maximum(0.0, np.sin(angle * 11.0 + two_pi * phase)), 3.0)
        falloff = np.exp(-np.sqrt(((xx - origin_x) / w) ** 2 + ((yy - origin_y) / h) ** 2) * 1.15)
        ray_mask = rays * falloff
        out = out + ray_mask[..., None] * (0.55 * accent + 115.0) * (0.42 * strength)

    elif effect_type == "water_splash":
        layer = np.zeros((h, w), dtype=np.float32)
        rng = np.random.default_rng(seed=seed + 23)
        for i in range(6):
            r_x = int(round(rx * (0.65 + i * 0.18)))
            r_y = int(round(ry * (0.35 + i * 0.12)))
            rot = -18 + i * 7 + 4.0 * math.sin(two_pi * phase + i)
            cv2.ellipse(
                layer,
                (cx, cy + int(ry * 0.15)),
                (r_x, r_y),
                rot,
                195,
                345,
                0.55 - i * 0.06,
                thickness=max(3, int(min(w, h) * 0.008)),
                lineType=cv2.LINE_AA,
            )
        for _ in range(36):
            ang = float(rng.uniform(0.0, two_pi))
            dist_r = float(rng.uniform(0.45, 1.15))
            dx = int(round(cx + math.cos(ang) * rx * dist_r + 10.0 * math.sin(two_pi * phase + ang)))
            dy = int(round(cy + math.sin(ang) * ry * dist_r * 0.75 + 10.0 * math.cos(two_pi * phase + ang)))
            rad = int(rng.integers(max(2, int(w * 0.003)), max(6, int(w * 0.01))))
            if 0 <= dx < w and 0 <= dy < h:
                cv2.circle(layer, (dx, dy), rad, 0.75, -1, lineType=cv2.LINE_AA)
        wk = max(7, int(round(min(w, h) * 0.01)) | 1)
        layer = cv2.GaussianBlur(layer, (wk, wk), 0)
        out = out + layer[..., None] * (0.5 * accent + 128.0) * (0.55 * strength)

    elif effect_type == "grid_glow":
        layer = np.zeros((h, w), dtype=np.float32)
        horizon_y = int(round(h * 0.56))
        # Horizon glow band
        cv2.line(layer, (0, horizon_y), (w, horizon_y), 0.9, thickness=max(2, int(h * 0.004)))
        # Perspective floor grid lines
        vanish_x = w // 2
        for i in range(-10, 11):
            bx = int(round(vanish_x + i * (w * 0.14)))
            cv2.line(layer, (vanish_x, horizon_y), (bx, h), 0.55, thickness=max(1, int(w * 0.002)), lineType=cv2.LINE_AA)
        scroll = phase % 1.0
        for row in range(1, 10):
            prog = ((row - 1 + scroll) / 9.0) ** 2.1
            gy = int(round(horizon_y + prog * (h - horizon_y)))
            if horizon_y <= gy < h:
                cv2.line(layer, (0, gy), (w, gy), 0.5, thickness=max(1, int(h * 0.002)), lineType=cv2.LINE_AA)
        gk2 = max(9, int(round(min(w, h) * 0.015)) | 1)
        bloom = cv2.GaussianBlur(layer, (gk2, gk2), 0)
        out = out + (0.65 * layer + 0.75 * bloom)[..., None] * accent[None, None, :] * (0.75 * strength)

    return np.clip(out, 0, 255).astype(np.uint8)

