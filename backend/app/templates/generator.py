"""Procedural 3D one-point perspective space-frame niche generator.

Generates realistic recessed shadow-box templates (metallic/wood outer frame,
dark inner reveal groove, perspective walls, ceiling LED spotlight, and
illuminated niche floor) purely via NumPy/OpenCV/Pillow without external assets.

Can also be invoked directly as a CLI tool:
    python -m app.templates.generator --frame-color gold --aspect-ratio 9:16 --output template.png
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from app.pipeline.video_core import apply_tpdf_dither
from app.templates.specs import (
    FRAME_PALETTES,
    NicheGeometry,
    get_canvas_size,
    hex_to_rgb,
)


@dataclass(frozen=True)
class GeneratedTemplate:
    """Cached procedural background image paired with its spatial geometry."""

    image: Image.Image
    geometry: NicheGeometry


def compute_video_geometry(width: int, height: int) -> NicheGeometry:
    """Compute video-optimized 3D space-frame geometry without altering image/campaign layouts.

    Balances side vs vertical cavity depth so portrait, landscape, and square videos occupy a
    commanding interior aperture without tall empty matboard strips while keeping all 5 walls visible.
    """
    min_dim = min(width, height)
    frame_thickness = max(18, int(round(min_dim * 0.036)))
    reveal_thickness = max(4, int(round(min_dim * 0.006)))

    ox0 = frame_thickness + reveal_thickness
    oy0 = frame_thickness + reveal_thickness
    ox1 = width - frame_thickness - reveal_thickness
    oy1 = height - frame_thickness - reveal_thickness

    ap_w = ox1 - ox0
    ap_h = oy1 - oy0

    side_depth = int(round(ap_w * (0.112 if height >= width else 0.122)))
    top_depth = int(round(ap_h * 0.116))
    floor_depth = int(round(ap_h * 0.138))

    bx0 = ox0 + side_depth
    by0 = oy0 + top_depth
    bx1 = ox1 - side_depth
    by1 = oy1 - floor_depth

    ceiling_light_center = ((ox0 + ox1) // 2, int(round(oy0 + top_depth * 0.52)))
    floor_center_y = int(round(by1 + floor_depth * 0.48))

    return NicheGeometry(
        width=width,
        height=height,
        frame_thickness=frame_thickness,
        reveal_thickness=reveal_thickness,
        outer_box=(ox0, oy0, ox1, oy1),
        back_box=(bx0, by0, bx1, by1),
        ceiling_light_center=ceiling_light_center,
        floor_center_y=floor_center_y,
    )


def _compute_geometry(width: int, height: int) -> NicheGeometry:
    min_dim = min(width, height)
    frame_thickness = max(18, int(round(min_dim * 0.036)))
    reveal_thickness = max(4, int(round(min_dim * 0.006)))

    ox0 = frame_thickness + reveal_thickness
    oy0 = frame_thickness + reveal_thickness
    ox1 = width - frame_thickness - reveal_thickness
    oy1 = height - frame_thickness - reveal_thickness

    ap_w = ox1 - ox0
    ap_h = oy1 - oy0

    # Deep one-point perspective recession
    side_depth = int(round(ap_w * 0.145))
    top_depth = int(round(ap_h * 0.105))
    floor_depth = int(round(ap_h * 0.125))

    bx0 = ox0 + side_depth
    by0 = oy0 + top_depth
    bx1 = ox1 - side_depth
    by1 = oy1 - floor_depth

    ceiling_light_center = ((ox0 + ox1) // 2, int(round(oy0 + top_depth * 0.52)))
    floor_center_y = int(round(by1 + floor_depth * 0.48))

    return NicheGeometry(
        width=width,
        height=height,
        frame_thickness=frame_thickness,
        reveal_thickness=reveal_thickness,
        outer_box=(ox0, oy0, ox1, oy1),
        back_box=(bx0, by0, bx1, by1),
        ceiling_light_center=ceiling_light_center,
        floor_center_y=floor_center_y,
    )


def _spatial_portrait_geometry(width: int, height: int) -> NicheGeometry:
    """Project a 32-inch portrait cabinet and its recessed back into pixels."""
    border = round(min(width, height) * (24 / 437.7))
    reveal = max(2, round(border * 0.13))
    outer = (border, border, width - border, height - border)
    ox0, oy0, ox1, oy1 = outer
    side = round((ox1 - ox0) * 0.112)
    ceiling = round((oy1 - oy0) * 0.132)
    floor = round((oy1 - oy0) * 0.105)
    back = (ox0 + side, oy0 + ceiling, ox1 - side, oy1 - floor)
    return NicheGeometry(
        width, height, border - reveal, reveal, outer, back,
        (width // 2, oy0 + ceiling // 2), oy1 - round(floor * 0.52),
    )


def _light_product_chamber(image: np.ndarray, geom: NicheGeometry) -> np.ndarray:
    """Add soft rear creases and broad wall lighting before the product is composited."""
    ox0, oy0, ox1, oy1 = geom.outer_box
    bx0, by0, bx1, by1 = geom.back_box
    x = np.arange(ox0, ox1, dtype=np.float32)[None, :]
    y = np.arange(oy0, oy1, dtype=np.float32)[:, None]
    side = np.minimum((x - ox0) / (bx0 - ox0), (ox1 - 1 - x) / (ox1 - bx1))
    top = (y - oy0) / (by0 - oy0)
    floor = (oy1 - 1 - y) / (oy1 - by1)
    vertical = np.minimum(top, floor)
    depth = np.minimum(side, vertical)
    wall = np.clip(1 - depth, 0, 1)
    crease = np.exp(-((depth - 1) / 0.10) ** 2)
    join = np.exp(-((side - vertical) / 0.11) ** 2) * wall
    side_falloff = np.where(side < vertical, np.where(x < geom.width / 2, 0.12, 0.18), 0.06)
    shade = 1 - 0.21 * crease - 0.12 * join - side_falloff * wall
    glow = (0.035 * np.exp(-((top - 0.42) / 0.27) ** 2)
            + 0.045 * np.exp(-((floor - 0.42) / 0.32) ** 2)) * (vertical <= side)
    out = image.copy()
    region = out[oy0:oy1, ox0:ox1]
    back = image[by0:by1:8, bx0:bx1:8].mean(axis=(0, 1))
    dark_wall_gain = np.clip((140 - max(back)) / 130, 0, 1)
    face = np.where(side < vertical, np.where(x < geom.width / 2, 0.19, 0.14),
                    np.where(top < floor, 0.23, 0.27))
    wash = (face * (0.58 + 0.42 * wall) * np.clip((1 - depth) * 8, 0, 1)) * dark_wall_gain
    bounce_color = 216 + 0.55 * (back - back.mean())
    region[:] = np.clip(
        region * shade[..., None] + (255 - region) * glow[..., None] + bounce_color * wash[..., None],
        0, 255,
    )
    return out


def _shade_color(base_rgb: tuple[int, int, int], factor: float) -> np.ndarray:
    arr = np.array(base_rgb, dtype=np.float32) * factor
    return np.clip(arr, 0, 255)


def _draw_crisp_perspective_lines(canvas: np.ndarray, geom: NicheGeometry, base_rgb: tuple[int, int, int] | None = None) -> None:
    """Draw thin anti-aliased 3D inner-box crease lines without any shading or light bloom."""
    bx0, by0, bx1, by1 = geom.back_box
    ox0, oy0, ox1, oy1 = geom.outer_box
    if base_rgb is not None:
        luma = 0.299 * base_rgb[0] + 0.587 * base_rgb[1] + 0.114 * base_rgb[2]
        line_col = tuple(max(0, int(round(c * 0.88))) for c in base_rgb) if luma > 70 else tuple(min(255, int(round(c + 26))) for c in base_rgb)
    else:
        line_col = (212, 216, 222)
    thickness = max(1, int(round(min(geom.width, geom.height) * 0.0016)))
    img_u8 = np.clip(canvas, 0, 255).astype(np.uint8)
    cv2.rectangle(img_u8, (bx0, by0), (bx1, by1), line_col, thickness=thickness, lineType=cv2.LINE_AA)
    for p0, p1 in [
        ((ox0, oy0), (bx0, by0)),
        ((ox1, oy0), (bx1, by0)),
        ((ox0, oy1), (bx0, by1)),
        ((ox1, oy1), (bx1, by1)),
    ]:
        cv2.line(img_u8, p0, p1, line_col, thickness=thickness, lineType=cv2.LINE_AA)
    canvas[:] = img_u8.astype(np.float32)


def _render_niche_interior(
    geom: NicheGeometry,
    wall_rgb: tuple[int, int, int],
    bg_rgb_1: tuple[int, int, int] | None = None,
    bg_rgb_2: tuple[int, int, int] | None = None,
    accent_rgb: tuple[int, int, int] | None = None,
    glow_intensity: float = 0.35,
    uniform_box: bool = False,
) -> np.ndarray:
    """Render the recessed 3D one-point perspective walls and floor cleanly without ceiling spotlight.

    When `uniform_box=True`, removes all wall gradients, AO shades, and glows so the entire
    3D box interior keeps the exact same flat color with crisp perspective edges only.
    """
    w, h = geom.width, geom.height
    ox0, oy0, ox1, oy1 = geom.outer_box
    bx0, by0, bx1, by1 = geom.back_box

    if uniform_box:
        raw_rgb = np.array(bg_rgb_1 or wall_rgb, dtype=np.float32)
        # Keep whites/light neutrals softly matte (~214 max) to eliminate harsh contrast glare
        min_ch = float(np.min(raw_rgb))
        max_ch = float(np.max(raw_rgb))
        if min_ch >= 210.0 and (max_ch - min_ch) <= 18.0:
            raw_rgb = raw_rgb * (214.0 / max(1.0, max_ch))

        canvas = np.zeros((h, w, 3), dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        # Back wall: soft balanced studio falloff from calm center (0.91) into deeper corners (0.71)
        bw_nx = (xx - bx0) / max(1, bx1 - bx0)
        bw_ny = (yy - by0) / max(1, by1 - by0)
        rad = np.sqrt(((bw_nx - 0.5) * 1.15) ** 2 + ((bw_ny - 0.45) * 1.10) ** 2)
        edge_x = np.minimum(bw_nx, 1.0 - bw_nx)
        edge_y = np.minimum(bw_ny, 1.0 - bw_ny)
        corner_ao = 0.84 + 0.16 * np.clip(edge_x * 4.5, 0.0, 1.0) * np.clip(edge_y * 4.5, 0.0, 1.0)
        back_falloff = (0.92 - 0.14 * np.clip(rad, 0.0, 1.15)) * corner_ao
        canvas[by0:by1, bx0:bx1] = np.clip(back_falloff[by0:by1, bx0:bx1, None] * raw_rgb, 0.0, 255.0)

        # Deep smooth 3D perspective wall recession (edges formed naturally by tonal shading, no CAD lines)
        left_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(left_mask, [np.array([[ox0, oy0], [bx0, by0], [bx0, by1], [ox0, oy1]], dtype=np.int32)], 255)
        depth_l = np.clip((xx - ox0) / max(1, bx0 - ox0), 0.0, 1.0)
        vert_l = np.abs(np.clip((yy - oy0) / max(1, oy1 - oy0), 0.0, 1.0) - 0.42)
        left_col = np.clip((0.97 - 0.22 * depth_l - 0.06 * vert_l)[..., None] * raw_rgb, 0.0, 255.0)
        canvas[left_mask > 0] = left_col[left_mask > 0]

        right_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(right_mask, [np.array([[bx1, by0], [ox1, oy0], [ox1, oy1], [bx1, by1]], dtype=np.int32)], 255)
        depth_r = np.clip((ox1 - xx) / max(1, ox1 - bx1), 0.0, 1.0)
        vert_r = np.abs(np.clip((yy - oy0) / max(1, oy1 - oy0), 0.0, 1.0) - 0.42)
        right_col = np.clip((0.93 - 0.22 * depth_r - 0.06 * vert_r)[..., None] * raw_rgb, 0.0, 255.0)
        canvas[right_mask > 0] = right_col[right_mask > 0]

        # Ceiling: softly shaded architectural recess without spotlight dot
        ceil_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(ceil_mask, [np.array([[ox0, oy0], [ox1, oy0], [bx1, by0], [bx0, by0]], dtype=np.int32)], 255)
        depth_c = np.clip((yy - oy0) / max(1, by0 - oy0), 0.0, 1.0)
        horiz_c = np.abs((xx - (ox0 + ox1) * 0.5) / max(1, (ox1 - ox0) * 0.5))
        ceil_col = np.clip((0.86 - 0.16 * depth_c - 0.09 * (horiz_c ** 1.3))[..., None] * raw_rgb, 0.0, 255.0)
        canvas[ceil_mask > 0] = ceil_col[ceil_mask > 0]

        # Floor: warm clean base tapering back toward rear seam
        floor_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(floor_mask, [np.array([[bx0, by1], [bx1, by1], [ox1, oy1], [ox0, oy1]], dtype=np.int32)], 255)
        depth_f = np.clip((oy1 - yy) / max(1, oy1 - by1), 0.0, 1.0)
        horiz_f = np.abs((xx - (ox0 + ox1) * 0.5) / max(1, (ox1 - ox0) * 0.5))
        floor_col = np.clip((0.98 - 0.18 * depth_f - 0.08 * (horiz_f ** 1.4))[..., None] * raw_rgb, 0.0, 255.0)
        canvas[floor_mask > 0] = floor_col[floor_mask > 0]

        # Deep wide ambient occlusion along the 4 diagonal box corners and back wall perimeter
        ao_layer = np.zeros((h, w), dtype=np.float32)
        seam_t = max(4, int(round(min(w, h) * 0.005)))
        cv2.rectangle(ao_layer, (bx0, by0), (bx1, by1), 1.0, thickness=seam_t)
        for p0, p1 in [
            ((ox0, oy0), (bx0, by0)),
            ((ox1, oy0), (bx1, by0)),
            ((ox0, oy1), (bx0, by1)),
            ((ox1, oy1), (bx1, by1)),
        ]:
            cv2.line(ao_layer, p0, p1, 0.9, thickness=seam_t)
        ao_k = max(13, int(round(min(w, h) * 0.024)) | 1)
        ao_layer = cv2.GaussianBlur(ao_layer, (ao_k, ao_k), 0)
        canvas = canvas * (1.0 - 0.24 * ao_layer[..., None])

        ap_mask = np.zeros((h, w), dtype=np.float32)
        ap_mask[oy0:oy1, ox0:ox1] = 1.0
        dithered = apply_tpdf_dither(canvas, seed=99, lsb_amplitude=1.4).astype(np.float32)
        out_canvas = np.where(ap_mask[..., None] > 0.5, dithered, np.clip(canvas, 0.0, 255.0))
        return out_canvas.astype(np.uint8)

    canvas = np.zeros((h, w, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if bg_rgb_1 is not None and bg_rgb_2 is not None:
        c1 = np.array(bg_rgb_1, dtype=np.float32)
        c2 = np.array(bg_rgb_2, dtype=np.float32)
        base = 0.45 * c1 + 0.55 * c2
    else:
        c1 = np.array(wall_rgb, dtype=np.float32)
        c2 = np.array(wall_rgb, dtype=np.float32) * 0.90
        base = np.array(wall_rgb, dtype=np.float32)

    # 1. Back wall: radial glow behind center product + darker vignette edges + ceiling light falloff
    bw_nx = (xx - bx0) / max(1, bx1 - bx0)
    bw_ny = (yy - by0) / max(1, by1 - by0)
    center_x = 0.5
    rad_mix = np.clip(np.sqrt(((bw_nx - 0.5) * 1.45) ** 2 + ((bw_ny - 0.48) * 1.45) ** 2), 0.0, 1.0)[..., None]
    back_grad = c1[None, None, :] * (1.0 - rad_mix) + c2[None, None, :] * rad_mix

    cone_dist = np.sqrt(((bw_nx - center_x) * 1.15) ** 2 + (bw_ny * 0.85) ** 2)
    back_light = 1.05 - 0.18 * np.clip(cone_dist, 0.0, 1.35)
    edge_x = np.minimum(bw_nx, 1.0 - bw_nx)
    edge_y = np.minimum(bw_ny, 1.0 - bw_ny)
    corner_ao = 0.90 + 0.10 * np.clip(edge_x * 9.0, 0.0, 1.0) * np.clip(edge_y * 9.0, 0.0, 1.0)
    back_shade = np.clip(back_light * corner_ao, 0.68, 1.10)[..., None] * back_grad
    canvas[by0:by1, bx0:bx1] = back_shade[by0:by1, bx0:bx1]

    # Helper to fill perspective trapezoid polygons cleanly with anti-aliased depth shading
    # Left wall: (ox0, oy0) -> (bx0, by0) -> (bx0, by1) -> (ox0, oy1)
    left_mask = np.zeros((h, w), dtype=np.uint8)
    left_poly = np.array([[ox0, oy0], [bx0, by0], [bx0, by1], [ox0, oy1]], dtype=np.int32)
    cv2.fillPoly(left_mask, [left_poly], 255)
    depth_l = np.clip((xx - ox0) / max(1, bx0 - ox0), 0.0, 1.0)
    vert_l = np.clip((yy - oy0) / max(1, oy1 - oy0), 0.0, 1.0)
    left_factor = (0.98 - 0.14 * depth_l - 0.04 * np.abs(vert_l - 0.35))[..., None]
    left_color = np.clip(left_factor * base, 0, 255)
    canvas[left_mask > 0] = left_color[left_mask > 0]

    # Right wall: (bx1, by0) -> (ox1, oy0) -> (ox1, oy1) -> (bx1, by1)
    right_mask = np.zeros((h, w), dtype=np.uint8)
    right_poly = np.array([[bx1, by0], [ox1, oy0], [ox1, oy1], [bx1, by1]], dtype=np.int32)
    cv2.fillPoly(right_mask, [right_poly], 255)
    depth_r = np.clip((ox1 - xx) / max(1, ox1 - bx1), 0.0, 1.0)
    vert_r = np.clip((yy - oy0) / max(1, oy1 - oy0), 0.0, 1.0)
    right_factor = (0.94 - 0.16 * depth_r - 0.04 * np.abs(vert_r - 0.35))[..., None]
    right_color = np.clip(right_factor * base, 0, 255)
    canvas[right_mask > 0] = right_color[right_mask > 0]

    # Ceiling wall: (ox0, oy0) -> (ox1, oy0) -> (bx1, by0) -> (bx0, by0)
    ceil_mask = np.zeros((h, w), dtype=np.uint8)
    ceil_poly = np.array([[ox0, oy0], [ox1, oy0], [bx1, by0], [bx0, by0]], dtype=np.int32)
    cv2.fillPoly(ceil_mask, [ceil_poly], 255)
    depth_c = np.clip((yy - oy0) / max(1, by0 - oy0), 0.0, 1.0)
    horiz_c = np.abs((xx - (ox0 + ox1) * 0.5) / max(1, (ox1 - ox0) * 0.5))
    ceil_factor = (0.91 - 0.08 * depth_c - 0.09 * (horiz_c ** 1.4))[..., None]
    ceil_color = np.clip(ceil_factor * base, 0, 255)
    canvas[ceil_mask > 0] = ceil_color[ceil_mask > 0]

    # Floor plane: (bx0, by1) -> (bx1, by1) -> (ox1, oy1) -> (ox0, oy1)
    floor_mask = np.zeros((h, w), dtype=np.uint8)
    floor_poly = np.array([[bx0, by1], [bx1, by1], [ox1, oy1], [ox0, oy1]], dtype=np.int32)
    cv2.fillPoly(floor_mask, [floor_poly], 255)
    depth_f = np.clip((oy1 - yy) / max(1, oy1 - by1), 0.0, 1.0)
    horiz_f = np.abs((xx - (ox0 + ox1) * 0.5) / max(1, (ox1 - ox0) * 0.5))
    floor_factor = (0.99 - 0.11 * depth_f - 0.07 * (horiz_f ** 1.5))[..., None]
    floor_color = np.clip(floor_factor * base, 0, 255)
    canvas[floor_mask > 0] = floor_color[floor_mask > 0]

    # Subtle ambient occlusion along perspective edges and back seam
    ao_layer = np.zeros((h, w), dtype=np.float32)
    seam_thickness = max(2, int(round(min(w, h) * 0.0025)))
    cv2.rectangle(ao_layer, (bx0, by0), (bx1, by1), 1.0, thickness=seam_thickness)
    for p0, p1 in [
        ((ox0, oy0), (bx0, by0)),
        ((ox1, oy0), (bx1, by0)),
        ((ox0, oy1), (bx0, by1)),
        ((ox1, oy1), (bx1, by1)),
    ]:
        cv2.line(ao_layer, p0, p1, 0.8, thickness=seam_thickness)
    ao_blur = max(5, int(round(min(w, h) * 0.012)) | 1)
    ao_layer = cv2.GaussianBlur(ao_layer, (ao_blur, ao_blur), 0)
    canvas = canvas * (1.0 - 0.14 * ao_layer[..., None])

    ap_mask = np.zeros((h, w), dtype=np.float32)
    ap_mask[oy0:oy1, ox0:ox1] = 1.0

    # Subtle triangular dither inside niche aperture to eliminate dark gradient banding
    dithered = apply_tpdf_dither(canvas, seed=99, lsb_amplitude=1.8).astype(np.float32)
    out_canvas = np.where(ap_mask[..., None] > 0.5, dithered, np.clip(canvas, 0, 255))
    return out_canvas.astype(np.uint8)


def _render_outer_frame(canvas: np.ndarray, geom: NicheGeometry, frame_color: str, uniform_box: bool = False) -> np.ndarray:
    """Draw mitered metallic or wood outer frame with inner shadow reveal."""
    palette = FRAME_PALETTES[frame_color]
    w, h = geom.width, geom.height
    ft = geom.frame_thickness
    rt = geom.reveal_thickness
    ox0, oy0, ox1, oy1 = geom.outer_box

    # Deterministic brushed grain texture along frame
    rng = np.random.default_rng(seed=42)
    noise = rng.normal(0.0, 255.0 * palette.grain_strength, size=(h, w)).astype(np.float32)
    # Stretch horizontally for brushed finish
    noise = cv2.GaussianBlur(noise, (15, 1), 0)

    mid = np.array(palette.mid, dtype=np.float32)
    hi = np.array(palette.highlight, dtype=np.float32)
    sh = np.array(palette.shadow, dtype=np.float32)

    # Directional lighting across frame (top-left bright, bottom-right deeper)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    diag = np.clip(1.0 - (0.55 * (xx / max(1, w)) + 0.45 * (yy / max(1, h))), 0.0, 1.0)
    frame_tex = sh[None, None, :] * (1.0 - diag[..., None]) + hi[None, None, :] * diag[..., None]
    frame_tex = 0.55 * frame_tex + 0.45 * mid[None, None, :] + noise[..., None]
    frame_tex = np.clip(frame_tex, 0, 255).astype(np.uint8)

    # Mask out outer frame border region (outside reveal)
    rx0, ry0 = ox0 - rt, oy0 - rt
    rx1, ry1 = ox1 + rt, oy1 + rt
    frame_mask = np.ones((h, w), dtype=bool)
    frame_mask[ry0:ry1, rx0:rx1] = False
    canvas[frame_mask] = frame_tex[frame_mask]

    # Inner dark reveal groove between frame and recessed niche walls
    reveal_mask = np.zeros((h, w), dtype=bool)
    reveal_mask[ry0:ry1, rx0:rx1] = True
    reveal_mask[oy0:oy1, ox0:ox1] = False
    rev_col = np.array(palette.inner_reveal, dtype=np.float32)
    if uniform_box:
        rev_col = np.clip(rev_col + 26.0, 0.0, 255.0)
    canvas[reveal_mask] = rev_col.astype(np.uint8)

    # Crisp specular bevel highlight along outer edge and inner lip of frame
    cv2.rectangle(canvas, (2, 2), (w - 3, h - 3), palette.bevel_edge, thickness=2, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (rx0, ry0), (rx1 - 1, ry1 - 1), palette.bevel_edge, thickness=1, lineType=cv2.LINE_AA)

    # Miter lines at the 4 frame corners for architectural realism
    for p0, p1 in [
        ((0, 0), (rx0, ry0)),
        ((w - 1, 0), (rx1, ry0)),
        ((0, h - 1), (rx0, ry1)),
        ((w - 1, h - 1), (rx1, ry1)),
    ]:
        cv2.line(canvas, p0, p1, palette.shadow, thickness=1, lineType=cv2.LINE_AA)

    # Soft cast shadow from outer frame onto recessed inner niche perimeter
    inner_shadow = np.zeros((h, w), dtype=np.float32)
    shadow_w = max(5, int(round(min(w, h) * 0.011)))
    cv2.rectangle(inner_shadow, (ox0, oy0), (ox1 - 1, oy1 - 1), 1.0, thickness=shadow_w)
    k = max(13, int(round(min(w, h) * 0.028)) | 1)
    inner_shadow = cv2.GaussianBlur(inner_shadow, (k, k), 0)
    ap = np.zeros((h, w), dtype=np.float32)
    ap[oy0:oy1, ox0:ox1] = 1.0
    lip_strength = 0.22 if uniform_box else 0.16
    canvas = np.clip(canvas.astype(np.float32) * (1.0 - lip_strength * inner_shadow[..., None] * ap[..., None]), 0, 255)

    return canvas.astype(np.uint8)


FRAME_COLOR_ALIASES: dict[str, str] = {
    "gold": "gold",
    "brushed_gold": "gold",
    "brushed gold": "gold",
    "black": "black",
    "matte_black": "black",
    "matte black": "black",
    "charcoal": "black",
    "silver": "silver",
    "brushed_silver": "silver",
    "brushed silver": "silver",
    "wood": "wood",
    "warm_wood": "wood",
    "warm wood": "wood",
    "teak": "wood",
    "teak wood": "wood",
    "natural_wood": "natural_wood",
    "natural wood": "natural_wood",
    "black_walnut": "black_walnut",
    "black walnut": "black_walnut",
}


def normalize_frame_color(frame_color: str) -> str:
    """Normalize UI/API frame material labels onto canonical palette keys."""
    key = frame_color.strip().lower().replace("-", "_")
    resolved = FRAME_COLOR_ALIASES.get(key) or FRAME_COLOR_ALIASES.get(key.replace("_", " "))
    if not resolved or resolved not in FRAME_PALETTES:
        raise ValueError(f"Unsupported frame_color '{frame_color}'. Allowed: {list(FRAME_PALETTES)}")
    return resolved


def _render_template_core(
    canonical_frame: str,
    width: int,
    height: int,
    wall_rgb: tuple[int, int, int],
    bg_rgb_1: tuple[int, int, int] | None,
    bg_rgb_2: tuple[int, int, int] | None,
    acc_rgb: tuple[int, int, int] | None,
    glow_intensity: float,
    uniform_box: bool,
    inner_box: bool,
    geom: NicheGeometry,
    product_lighting: bool = False,
) -> GeneratedTemplate:
    niche_rgb = _render_niche_interior(
        geom,
        wall_rgb,
        bg_rgb_1=bg_rgb_1,
        bg_rgb_2=bg_rgb_2,
        accent_rgb=acc_rgb,
        glow_intensity=glow_intensity,
        uniform_box=uniform_box,
    )
    framed_rgb = _render_outer_frame(niche_rgb, geom, canonical_frame, uniform_box=uniform_box)
    target_geom = geom
    if inner_box:
        framed_rgb, target_geom = _apply_nested_inner_box(
            outer_rgb=framed_rgb,
            outer_geom=geom,
            canonical_frame=canonical_frame,
            wall_rgb=wall_rgb,
            bg_rgb_1=bg_rgb_1,
            bg_rgb_2=bg_rgb_2,
            accent_rgb=acc_rgb,
            glow_intensity=glow_intensity,
            uniform_box=uniform_box,
        )
    if product_lighting and not uniform_box:
        framed_rgb = _light_product_chamber(framed_rgb, target_geom)
    return GeneratedTemplate(image=Image.fromarray(framed_rgb, mode="RGB"), geometry=target_geom)


@lru_cache(maxsize=32)
def generate_template(
    frame_color: str = "gold",
    niche_wall_color: str = "#F4F5F7",
    aspect_ratio: str = "9:16",
    output_size: str = "1080p",
    bg_color_1: str | None = None,
    bg_color_2: str | None = None,
    accent_color: str | None = None,
    glow_intensity: float = 0.35,
    uniform_box: bool = False,
    inner_box: bool = False,
    product_lighting: bool = False,
) -> GeneratedTemplate:
    """Generate and cache a procedural 3D space-frame template."""
    canonical_frame = normalize_frame_color(frame_color)

    width, height = get_canvas_size(aspect_ratio, output_size)
    wall_rgb = hex_to_rgb(niche_wall_color)
    bg_rgb_1 = hex_to_rgb(bg_color_1) if bg_color_1 else None
    bg_rgb_2 = hex_to_rgb(bg_color_2) if bg_color_2 else None
    acc_rgb = hex_to_rgb(accent_color) if accent_color else None
    geom = _compute_geometry(width, height)
    return _render_template_core(
        canonical_frame=canonical_frame,
        width=width,
        height=height,
        wall_rgb=wall_rgb,
        bg_rgb_1=bg_rgb_1,
        bg_rgb_2=bg_rgb_2,
        acc_rgb=acc_rgb,
        glow_intensity=glow_intensity,
        uniform_box=uniform_box,
        inner_box=inner_box,
        geom=geom,
        product_lighting=product_lighting,
    )


def _compute_inner_casing_geometry(
    case_w: int,
    case_h: int,
) -> NicheGeometry:
    """Compute local geometry for a sleek nested showcase box casing."""
    min_dim = min(case_w, case_h)
    ft = max(8, int(round(min_dim * 0.028)))
    rt = max(2, int(round(min_dim * 0.005)))
    ox0 = ft + rt
    oy0 = ft + rt
    ox1 = case_w - ft - rt
    oy1 = case_h - ft - rt
    ap_w = ox1 - ox0
    ap_h = oy1 - oy0
    side_depth = int(round(ap_w * 0.135))
    top_depth = int(round(ap_h * 0.095))
    floor_depth = int(round(ap_h * 0.115))
    bx0 = ox0 + side_depth
    by0 = oy0 + top_depth
    bx1 = ox1 - side_depth
    by1 = oy1 - floor_depth
    return NicheGeometry(
        width=case_w,
        height=case_h,
        frame_thickness=ft,
        reveal_thickness=rt,
        outer_box=(ox0, oy0, ox1, oy1),
        back_box=(bx0, by0, bx1, by1),
        ceiling_light_center=((ox0 + ox1) // 2, int(round(oy0 + top_depth * 0.52))),
        floor_center_y=int(round(by1 + floor_depth * 0.48)),
    )


def _apply_nested_inner_box(
    outer_rgb: np.ndarray,
    outer_geom: NicheGeometry,
    canonical_frame: str,
    wall_rgb: tuple[int, int, int],
    bg_rgb_1: tuple[int, int, int] | None,
    bg_rgb_2: tuple[int, int, int] | None,
    accent_rgb: tuple[int, int, int] | None,
    glow_intensity: float,
    uniform_box: bool,
    inner_ap_rgb: np.ndarray | None = None,
) -> tuple[np.ndarray, NicheGeometry]:
    """Composite a 3D recessed inner showcase box inside the outer SpaceFrame chamber."""
    bx0, by0, bx1, by1 = outer_geom.back_box
    bw = bx1 - bx0
    bh = by1 - by0

    case_w = max(180, int(round(bw * 0.80)))
    case_h = max(180, int(round(bh * 0.78)))
    cx0 = bx0 + (bw - case_w) // 2
    cy0 = by0 + int(round((bh - case_h) * 0.45))
    cx1 = cx0 + case_w
    cy1 = cy0 + case_h

    # Soft ambient drop shadow behind/below inner showcase box onto outer walls
    out_f32 = outer_rgb.astype(np.float32)
    h, w, _ = outer_rgb.shape
    sh_mask = np.zeros((h, w), dtype=np.float32)
    sh_dx = max(6, int(round(case_w * 0.016)))
    sh_dy = max(10, int(round(case_h * 0.018)))
    cv2.rectangle(
        sh_mask,
        (max(0, cx0 + sh_dx), max(0, cy0 + sh_dy)),
        (min(w - 1, cx1 + sh_dx), min(h - 1, cy1 + sh_dy)),
        1.0,
        thickness=-1,
    )
    k_sh = max(21, int(round(min(bw, bh) * 0.045)) | 1)
    sh_mask = cv2.GaussianBlur(sh_mask, (k_sh, k_sh), 0)
    ox0, oy0, ox1, oy1 = outer_geom.outer_box
    ap_mask = np.zeros((h, w), dtype=np.float32)
    ap_mask[oy0:oy1, ox0:ox1] = 1.0
    out_f32 = out_f32 * (1.0 - 0.34 * sh_mask[..., None] * ap_mask[..., None])

    local_geom = _compute_inner_casing_geometry(case_w, case_h)
    if inner_ap_rgb is not None:
        in_ox0, in_oy0, in_ox1, in_oy1 = local_geom.outer_box
        in_bx0, in_by0, in_bx1, in_by1 = local_geom.back_box
        local_canvas = np.zeros((case_h, case_w, 3), dtype=np.float32)
        in_ap = np.array(
            Image.fromarray(inner_ap_rgb, mode="RGB").resize(
                (in_ox1 - in_ox0, in_oy1 - in_oy0), Image.Resampling.LANCZOS
            ),
            dtype=np.float32,
        )
        local_canvas[in_oy0:in_oy1, in_ox0:in_ox1] = in_ap
        yy, xx = np.mgrid[0:case_h, 0:case_w].astype(np.float32)
        depth_l = np.clip((xx - in_ox0) / max(1, in_bx0 - in_ox0), 0.0, 1.0)
        depth_r = np.clip((in_ox1 - xx) / max(1, in_ox1 - in_bx1), 0.0, 1.0)
        depth_c = np.clip((yy - in_oy0) / max(1, in_by0 - in_oy0), 0.0, 1.0)
        depth_f = np.clip((in_oy1 - yy) / max(1, in_oy1 - in_by1), 0.0, 1.0)
        for pts, factor_map in [
            ([[in_ox0, in_oy0], [in_bx0, in_by0], [in_bx0, in_by1], [in_ox0, in_oy1]], 0.96 - 0.22 * depth_l),
            ([[in_bx1, in_by0], [in_ox1, in_oy0], [in_ox1, in_oy1], [in_bx1, in_by1]], 0.92 - 0.22 * depth_r),
            ([[in_ox0, in_oy0], [in_ox1, in_oy0], [in_bx1, in_by0], [in_bx0, in_by0]], 0.86 - 0.18 * depth_c),
            ([[in_bx0, in_by1], [in_bx1, in_by1], [in_ox1, in_oy1], [in_ox0, in_oy1]], 0.98 - 0.18 * depth_f),
        ]:
            m = np.zeros((case_h, case_w), dtype=np.uint8)
            cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 255)
            local_canvas[m > 0] = np.clip(local_canvas[m > 0] * factor_map[m > 0, None], 0.0, 255.0)
        inner_niche = np.clip(local_canvas, 0, 255).astype(np.uint8)
    else:
        inner_niche = _render_niche_interior(
            local_geom,
            wall_rgb,
            bg_rgb_1=bg_rgb_1,
            bg_rgb_2=bg_rgb_2,
            accent_rgb=accent_rgb,
            glow_intensity=glow_intensity,
            uniform_box=uniform_box,
        )

    inner_framed = _render_outer_frame(inner_niche, local_geom, canonical_frame, uniform_box=uniform_box)
    out_f32[cy0:cy1, cx0:cx1] = inner_framed.astype(np.float32)

    inner_canvas_geom = NicheGeometry(
        width=outer_geom.width,
        height=outer_geom.height,
        frame_thickness=local_geom.frame_thickness,
        reveal_thickness=local_geom.reveal_thickness,
        outer_box=(
            cx0 + local_geom.outer_box[0],
            cy0 + local_geom.outer_box[1],
            cx0 + local_geom.outer_box[2],
            cy0 + local_geom.outer_box[3],
        ),
        back_box=(
            cx0 + local_geom.back_box[0],
            cy0 + local_geom.back_box[1],
            cx0 + local_geom.back_box[2],
            cy0 + local_geom.back_box[3],
        ),
        ceiling_light_center=(
            cx0 + local_geom.ceiling_light_center[0],
            cy0 + local_geom.ceiling_light_center[1],
        ),
        floor_center_y=cy0 + local_geom.floor_center_y,
    )
    return np.clip(out_f32, 0, 255).astype(np.uint8), inner_canvas_geom


def build_spaceframe_template_with_backdrop(
    frame_color: str = "gold",
    niche_wall_color: str = "#FFFFFF",
    aspect_ratio: str = "9:16",
    output_size: str = "1080p",
    bg_color_1: str | None = None,
    bg_color_2: str | None = None,
    accent_color: str | None = None,
    glow_intensity: float = 0.35,
    custom_bg_image: Image.Image | None = None,
    custom_bg_tint_strength: float = 0.0,
    uniform_box: bool = False,
    inner_box: bool = False,
    geometry_override: NicheGeometry | None = None,
    spatial_display: bool = False,
    product_lighting: bool = False,
) -> GeneratedTemplate:
    """Build a SpaceFrame 3D shadow-box template, optionally backed by a custom uploaded image."""
    canonical_frame = normalize_frame_color(frame_color)
    w, h = get_canvas_size(aspect_ratio, output_size)
    if spatial_display:
        geometry_override = _spatial_portrait_geometry(w, h)
    if custom_bg_image is None:
        if geometry_override is None:
            return generate_template(
                frame_color=frame_color,
                niche_wall_color=niche_wall_color,
                aspect_ratio=aspect_ratio,
                output_size=output_size,
                bg_color_1=bg_color_1,
                bg_color_2=bg_color_2,
                accent_color=accent_color,
                glow_intensity=glow_intensity,
                uniform_box=uniform_box,
                inner_box=inner_box,
                product_lighting=product_lighting,
            )
        return _render_template_core(
            canonical_frame=canonical_frame,
            width=w,
            height=h,
            wall_rgb=hex_to_rgb(niche_wall_color),
            bg_rgb_1=hex_to_rgb(bg_color_1) if bg_color_1 else None,
            bg_rgb_2=hex_to_rgb(bg_color_2) if bg_color_2 else None,
            acc_rgb=hex_to_rgb(accent_color) if accent_color else None,
            glow_intensity=glow_intensity,
            uniform_box=uniform_box,
            inner_box=inner_box,
            geom=geometry_override,
            product_lighting=product_lighting or spatial_display,
        )

    geom = geometry_override or _compute_geometry(w, h)
    ox0, oy0, ox1, oy1 = geom.outer_box
    bx0, by0, bx1, by1 = geom.back_box

    ap_w = max(1, ox1 - ox0)
    ap_h = max(1, oy1 - oy0)
    fitted = ImageOps.fit(
        custom_bg_image.convert("RGB"),
        (ap_w, ap_h),
        method=Image.Resampling.LANCZOS,
    )
    canvas = np.zeros((h, w, 3), dtype=np.float32)
    ap_rgb = np.array(fitted, dtype=np.float32)

    tint_alpha = float(max(0.0, min(0.85, custom_bg_tint_strength)))
    if tint_alpha > 0.01 and (bg_color_1 or bg_color_2 or niche_wall_color):
        c1 = np.array(hex_to_rgb(bg_color_1 or niche_wall_color), dtype=np.float32)
        c2 = np.array(hex_to_rgb(bg_color_2 or bg_color_1 or niche_wall_color), dtype=np.float32)
        yy_a, xx_a = np.mgrid[0:ap_h, 0:ap_w].astype(np.float32)
        rad = np.clip(
            np.sqrt(((xx_a / max(1, ap_w) - 0.5) * 1.4) ** 2 + ((yy_a / max(1, ap_h) - 0.48) * 1.4) ** 2),
            0.0,
            1.0,
        )[..., None]
        grad_tint = c1[None, None, :] * (1.0 - rad) + c2[None, None, :] * rad
        ap_rgb = ap_rgb * (1.0 - tint_alpha) + grad_tint * tint_alpha

    canvas[oy0:oy1, ox0:ox1] = ap_rgb

    if uniform_box:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        depth_l = np.clip((xx - ox0) / max(1, bx0 - ox0), 0.0, 1.0)
        depth_r = np.clip((ox1 - xx) / max(1, ox1 - bx1), 0.0, 1.0)
        depth_c = np.clip((yy - oy0) / max(1, by0 - oy0), 0.0, 1.0)
        depth_f = np.clip((oy1 - yy) / max(1, oy1 - by1), 0.0, 1.0)

        for pts, factor_map in [
            ([[ox0, oy0], [bx0, by0], [bx0, by1], [ox0, oy1]], 0.96 - 0.22 * depth_l),
            ([[bx1, by0], [ox1, oy0], [ox1, oy1], [bx1, by1]], 0.92 - 0.22 * depth_r),
            ([[ox0, oy0], [ox1, oy0], [bx1, by0], [bx0, by0]], 0.86 - 0.18 * depth_c),
            ([[bx0, by1], [bx1, by1], [ox1, oy1], [ox0, oy1]], 0.98 - 0.18 * depth_f),
        ]:
            m = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(m, [np.array(pts, dtype=np.int32)], 255)
            canvas[m > 0] = np.clip(canvas[m > 0] * factor_map[m > 0, None], 0.0, 255.0)

        ao_layer = np.zeros((h, w), dtype=np.float32)
        seam_t = max(4, int(round(min(w, h) * 0.005)))
        cv2.rectangle(ao_layer, (bx0, by0), (bx1, by1), 1.0, thickness=seam_t)
        for p0, p1 in [
            ((ox0, oy0), (bx0, by0)),
            ((ox1, oy0), (bx1, by0)),
            ((ox0, oy1), (bx0, by1)),
            ((ox1, oy1), (bx1, by1)),
        ]:
            cv2.line(ao_layer, p0, p1, 0.9, thickness=seam_t)
        ao_k = max(13, int(round(min(w, h) * 0.024)) | 1)
        ao_layer = cv2.GaussianBlur(ao_layer, (ao_k, ao_k), 0)
        canvas = canvas * (1.0 - 0.24 * ao_layer[..., None])

        niche_rgb = np.clip(canvas, 0, 255).astype(np.uint8)
        framed_rgb = _render_outer_frame(niche_rgb, geom, canonical_frame, uniform_box=True)
        target_geom = geom
        if inner_box:
            framed_rgb, target_geom = _apply_nested_inner_box(
                outer_rgb=framed_rgb,
                outer_geom=geom,
                canonical_frame=canonical_frame,
                wall_rgb=hex_to_rgb(niche_wall_color),
                bg_rgb_1=hex_to_rgb(bg_color_1) if bg_color_1 else None,
                bg_rgb_2=hex_to_rgb(bg_color_2) if bg_color_2 else None,
                accent_rgb=hex_to_rgb(accent_color) if accent_color else None,
                glow_intensity=glow_intensity,
                uniform_box=True,
                inner_ap_rgb=np.clip(ap_rgb, 0, 255).astype(np.uint8),
            )
        return GeneratedTemplate(image=Image.fromarray(framed_rgb, mode="RGB"), geometry=target_geom)

    # Subtle recessed 3D perspective wall shading around back_box
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    wall_shade = np.ones((h, w), dtype=np.float32)

    left_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(left_mask, [np.array([[ox0, oy0], [bx0, by0], [bx0, by1], [ox0, oy1]], dtype=np.int32)], 255)
    right_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(right_mask, [np.array([[bx1, by0], [ox1, oy0], [ox1, oy1], [bx1, by1]], dtype=np.int32)], 255)
    ceil_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(ceil_mask, [np.array([[ox0, oy0], [ox1, oy0], [bx1, by0], [bx0, by0]], dtype=np.int32)], 255)
    floor_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(floor_mask, [np.array([[bx0, by1], [bx1, by1], [ox1, oy1], [ox0, oy1]], dtype=np.int32)], 255)

    wall_shade[left_mask > 0] = 0.86 - 0.10 * np.clip((xx - ox0) / max(1, bx0 - ox0), 0.0, 1.0)[left_mask > 0]
    wall_shade[right_mask > 0] = 0.82 - 0.10 * np.clip((ox1 - xx) / max(1, ox1 - bx1), 0.0, 1.0)[right_mask > 0]
    wall_shade[ceil_mask > 0] = 0.80
    wall_shade[floor_mask > 0] = 0.92 - 0.08 * np.clip((oy1 - yy) / max(1, oy1 - by1), 0.0, 1.0)[floor_mask > 0]
    canvas = canvas * wall_shade[..., None]

    # Ambient occlusion along recessed creases
    ao_layer = np.zeros((h, w), dtype=np.float32)
    seam_t = max(2, int(round(min(w, h) * 0.0025)))
    cv2.rectangle(ao_layer, (bx0, by0), (bx1, by1), 1.0, thickness=seam_t)
    for p0, p1 in [
        ((ox0, oy0), (bx0, by0)),
        ((ox1, oy0), (bx1, by0)),
        ((ox0, oy1), (bx0, by1)),
        ((ox1, oy1), (bx1, by1)),
    ]:
        cv2.line(ao_layer, p0, p1, 0.85, thickness=seam_t)
    ao_k = max(5, int(round(min(w, h) * 0.012)) | 1)
    ao_layer = cv2.GaussianBlur(ao_layer, (ao_k, ao_k), 0)
    canvas = canvas * (1.0 - 0.16 * ao_layer[..., None])

    ap_mask = np.zeros((h, w), dtype=np.float32)
    ap_mask[oy0:oy1, ox0:ox1] = 1.0

    dithered = apply_tpdf_dither(canvas, seed=101, lsb_amplitude=1.4).astype(np.float32)
    niche_rgb = np.where(ap_mask[..., None] > 0.5, dithered, np.clip(canvas, 0, 255)).astype(np.uint8)
    framed_rgb = _render_outer_frame(niche_rgb, geom, canonical_frame)
    target_geom = geom
    if inner_box:
        framed_rgb, target_geom = _apply_nested_inner_box(
            outer_rgb=framed_rgb,
            outer_geom=geom,
            canonical_frame=canonical_frame,
            wall_rgb=hex_to_rgb(niche_wall_color),
            bg_rgb_1=hex_to_rgb(bg_color_1) if bg_color_1 else None,
            bg_rgb_2=hex_to_rgb(bg_color_2) if bg_color_2 else None,
            accent_rgb=hex_to_rgb(accent_color) if accent_color else None,
            glow_intensity=glow_intensity,
            uniform_box=False,
            inner_ap_rgb=np.clip(ap_rgb, 0, 255).astype(np.uint8),
        )
    if spatial_display or product_lighting:
        framed_rgb = _light_product_chamber(framed_rgb, target_geom)
    return GeneratedTemplate(image=Image.fromarray(framed_rgb, mode="RGB"), geometry=target_geom)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a procedural SpaceFrame 3D shadow-box template.")
    parser.add_argument("--frame-color", choices=list(FRAME_PALETTES), default="gold")
    parser.add_argument("--wall-color", default="#F4F5F7")
    parser.add_argument("--aspect-ratio", choices=["9:16", "16:9", "1:1", "4:5"], default="9:16")
    parser.add_argument("--output-size", choices=["1080p", "4K"], default="1080p")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG file path")
    args = parser.parse_args()

    result = generate_template(
        frame_color=args.frame_color,
        niche_wall_color=args.wall_color,
        aspect_ratio=args.aspect_ratio,
        output_size=args.output_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.image.save(args.output, format="PNG")
    print(f"Generated {result.geometry.width}x{result.geometry.height} template -> {args.output}")


if __name__ == "__main__":
    main()

