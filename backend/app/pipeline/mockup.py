"""Architectural lobby/mall scene mockup generator using OpenCV perspective warp."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.schemas.campaign import MockupScene, VideoWallConfig


@dataclass(frozen=True)
class MockupSceneTemplate:
    """Bundled procedural architectural scene with a defined 4-point screen perspective quad."""

    id: MockupScene
    label: str
    width: int
    height: int
    background_rgb: np.ndarray
    screen_quad: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]
    floor_y: int


def _build_scene_background(scene_id: MockupScene, width: int = 1600, height: int = 1000) -> MockupSceneTemplate:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = xx / width
    ny = yy / height

    if scene_id == "luxury_mall_atrium":
        # Warm stone/champagne architectural atrium + reflective marble floor
        wall_top = np.array([34, 32, 36], dtype=np.float32)
        wall_bot = np.array([68, 62, 56], dtype=np.float32)
        bg = wall_top[None, None, :] * (1.0 - ny[..., None]) + wall_bot[None, None, :] * ny[..., None]
        floor_y = 700
        floor_mask = yy >= floor_y
        floor_t = np.clip((yy - floor_y) / max(1, height - floor_y), 0.0, 1.0)
        floor_col = (
            np.array([48, 44, 42], dtype=np.float32)[None, None, :] * (1.0 - floor_t[..., None])
            + np.array([22, 20, 22], dtype=np.float32)[None, None, :] * floor_t[..., None]
        )
        bg[floor_mask] = floor_col[floor_mask]
        # Architectural pillars & warm recessed cove strips
        bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)
        cv2.rectangle(bg_u8, (0, 0), (190, floor_y), (28, 26, 30), -1)
        cv2.rectangle(bg_u8, (1390, 0), (width, floor_y), (24, 22, 26), -1)
        cv2.line(bg_u8, (190, 0), (190, floor_y), (180, 152, 98), 3)
        cv2.line(bg_u8, (1390, 0), (1390, floor_y), (180, 152, 98), 3)
        cv2.line(bg_u8, (0, floor_y), (width, floor_y), (22, 20, 22), 3)
        quad = ((320, 145), (1240, 175), (1240, 620), (320, 650))
        label = "Luxury Mall Atrium"

    elif scene_id == "modern_corporate_lobby":
        # Cool slate concrete wall + polished dark terrazzo floor
        wall_top = np.array([20, 26, 36], dtype=np.float32)
        wall_bot = np.array([42, 50, 64], dtype=np.float32)
        bg = wall_top[None, None, :] * (1.0 - ny[..., None]) + wall_bot[None, None, :] * ny[..., None]
        floor_y = 710
        floor_mask = yy >= floor_y
        bg[floor_mask] = np.array([18, 22, 28], dtype=np.float32)
        bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)
        # Architectural glass mullion accents
        for gx in (140, 260, 1340, 1460):
            cv2.line(bg_u8, (gx, 0), (gx, floor_y), (62, 74, 92), 4)
        cv2.line(bg_u8, (0, floor_y), (width, floor_y), (14, 17, 22), 3)
        quad = ((370, 160), (1290, 135), (1290, 630), (370, 610))
        label = "Modern Corporate Lobby"

    else:  # flagship_retail_store
        # Minimalist warm gallery plaster + oak/stone plinth floor
        bg = np.full((height, width, 3), (218, 214, 208), dtype=np.float32)
        vign = np.clip(1.04 - 0.25 * np.sqrt((nx - 0.5) ** 2 + (ny - 0.45) ** 2), 0.72, 1.04)[..., None]
        bg = bg * vign
        floor_y = 720
        bg[yy >= floor_y] = np.array([152, 144, 134], dtype=np.float32)
        bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)
        cv2.line(bg_u8, (0, floor_y), (width, floor_y), (110, 102, 94), 3)
        quad = ((330, 150), (1270, 150), (1270, 640), (330, 640))
        label = "Flagship Retail Store"

    return MockupSceneTemplate(
        id=scene_id,
        label=label,
        width=width,
        height=height,
        background_rgb=bg_u8,
        screen_quad=quad,
        floor_y=floor_y,
    )


@lru_cache(maxsize=4)
def get_mockup_scene(scene_id: MockupScene) -> MockupSceneTemplate:
    return _build_scene_background(scene_id)


def render_lobby_mockup(
    master_rgb: Image.Image,
    wall: VideoWallConfig,
    scene_id: MockupScene = "luxury_mall_atrium",
) -> Image.Image:
    """Perspective-warp the video-wall master image into a lobby/mall scene mockup preview."""
    scene = get_mockup_scene(scene_id)
    w, h = scene.width, scene.height
    canvas = scene.background_rgb.astype(np.float32)

    mw, mh = master_rgb.size
    src_pts = np.array([[0, 0], [mw - 1, 0], [mw - 1, mh - 1], [0, mh - 1]], dtype=np.float32)
    dst_pts = np.array(scene.screen_quad, dtype=np.float32)

    # Outer architectural display housing bezel behind screen quad
    pad = 14
    outer_quad = np.array(
        [
            [dst_pts[0][0] - pad, dst_pts[0][1] - pad],
            [dst_pts[1][0] + pad, dst_pts[1][1] - pad],
            [dst_pts[2][0] + pad, dst_pts[2][1] + pad],
            [dst_pts[3][0] - pad, dst_pts[3][1] + pad],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [outer_quad], (16, 18, 22))

    # Perspective warp master artwork into the scene quad
    master_np = np.array(master_rgb.convert("RGB"), dtype=np.uint8)
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(master_np, matrix, (w, h), flags=cv2.INTER_LINEAR)

    quad_mask = np.zeros((h, w), dtype=np.float32)
    cv2.fillPoly(quad_mask, [dst_pts.astype(np.int32)], 1.0)
    canvas = canvas * (1.0 - quad_mask[..., None]) + warped.astype(np.float32) * quad_mask[..., None]

    # Overlay crisp physical bezel grid lines inside the warped quad
    if wall.rows > 1 or wall.cols > 1:
        bezel_mask = np.zeros((h, w), dtype=np.float32)
        tl, tr, br, bl = dst_pts
        for c in range(1, wall.cols):
            u = c / float(wall.cols)
            top_pt = tuple(int(round(v)) for v in (tl * (1 - u) + tr * u))
            bot_pt = tuple(int(round(v)) for v in (bl * (1 - u) + br * u))
            cv2.line(bezel_mask, top_pt, bot_pt, 1.0, thickness=4, lineType=cv2.LINE_AA)
        for r in range(1, wall.rows):
            v = r / float(wall.rows)
            left_pt = tuple(int(round(val)) for val in (tl * (1 - v) + bl * v))
            right_pt = tuple(int(round(val)) for val in (tr * (1 - v) + br * v))
            cv2.line(bezel_mask, left_pt, right_pt, 1.0, thickness=4, lineType=cv2.LINE_AA)
        canvas = canvas * (1.0 - 0.85 * bezel_mask[..., None])

    # Subtle diagonal ambient glass reflection across display
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sheen = np.clip(1.0 - ((xx / w) * 0.8 + (yy / h) * 0.6), 0.0, 1.0) ** 2.2
    canvas = np.clip(canvas + (sheen * quad_mask)[..., None] * 26.0, 0, 255)

    # Ambient screen glow spill onto the lobby floor directly beneath the wall
    mean_screen_rgb = np.mean(master_np, axis=(0, 1)).astype(np.float32)
    fx0 = int(min(dst_pts[3][0], dst_pts[2][0]))
    fx1 = int(max(dst_pts[3][0], dst_pts[2][0]))
    floor_glow = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        floor_glow,
        ((fx0 + fx1) // 2, min(h - 30, scene.floor_y + 95)),
        (max(80, (fx1 - fx0) // 2), 95),
        0,
        0,
        360,
        0.38,
        -1,
    )
    floor_glow = cv2.GaussianBlur(floor_glow, (121, 121), 0)
    floor_only = (yy >= scene.floor_y).astype(np.float32)
    canvas = np.clip(
        canvas + (floor_glow * floor_only)[..., None] * mean_screen_rgb[None, None, :] * 0.42,
        0,
        255,
    )

    out_pil = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    badge = Image.new("RGBA", out_pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(badge)
    badge_text = f"PREVIEW MOCKUP ({scene.label.upper()}) — NOT FOR DISPLAY PLAYBACK"
    draw.rounded_rectangle((24, 24, 620, 62), radius=8, fill=(9, 13, 22, 200), outline=(212, 168, 83, 220))
    draw.text((40, 37), badge_text, fill=(248, 250, 252, 255))
    return Image.alpha_composite(out_pil, badge).convert("RGB")

