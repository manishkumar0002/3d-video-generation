"""Unit tests for Campaign Creative themes, k-means colors, Unicode text, video wall, and mockups."""

import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.core.config import get_settings
from app.pipeline.campaign import compute_campaign_plan, render_campaign_creative
from app.pipeline.campaign_video import export_campaign_mp4s
from app.pipeline.colors import extract_dominant_colors, rank_themes_by_color
from app.pipeline.mockup import render_lobby_mockup
from app.pipeline.quality import compute_masked_ssim
from app.pipeline.typography import (
    TextBlockLayout,
    check_text_seam_safety,
    fit_text_blocks,
    is_rtl_text,
    resolve_effective_layout,
)
from app.pipeline.videowall import compute_tile_rects, split_master_into_tiles
from app.schemas.campaign import CampaignConfig, VideoWallConfig
from app.schemas.job import RenderSettings
from app.schemas.theme import ThemeDefinition
from app.services.theme_service import load_system_themes
from tests.conftest import make_synthetic_product_png


def test_all_ten_shipped_themes_validate_with_pydantic():
    themes_dir = get_settings().resolved_themes_dir
    themes = load_system_themes(str(themes_dir))
    assert len(themes) == 10
    names = {t.name for t in themes}
    expected = {
        "Blue-Luxury Watch",
        "Red-Perfume",
        "Orange-Audio",
        "Purple-Jewellery",
        "Black-Automotive",
        "Green-Nature",
        "White-Fashion",
        "Cyber Blue-Tech",
        "Gold-Real Estate",
        "Pink-Cosmetics",
    }
    assert expected.issubset(names)
    for t in themes:
        assert isinstance(t, ThemeDefinition)


def test_dominant_color_and_theme_suggestion():
    themes = list(load_system_themes(str(get_settings().resolved_themes_dir)))

    # Bright crimson-red product
    red_bytes = make_synthetic_product_png(size=(300, 400), transparent_bg=True, body_color=(215, 25, 45))
    with Image.open(io.BytesIO(red_bytes)) as img:
        dom_red, _ = extract_dominant_colors(img)
    ranked_red = rank_themes_by_color(dom_red, themes)
    top3_red = {s.theme.id for s in ranked_red[:3]}
    assert "red-perfume" in top3_red

    # Bright blue product
    blue_bytes = make_synthetic_product_png(size=(300, 400), transparent_bg=True, body_color=(20, 90, 230))
    with Image.open(io.BytesIO(blue_bytes)) as img:
        dom_blue, _ = extract_dominant_colors(img)
    ranked_blue = rank_themes_by_color(dom_blue, themes)
    top3_blue = {s.theme.id for s in ranked_blue[:3]}
    assert "blue-luxury-watch" in top3_blue or "cyber-blue-tech" in top3_blue


def test_text_auto_fit_english_devanagari_and_rtl_mirror():
    themes = list(load_system_themes(str(get_settings().resolved_themes_dir)))
    theme = next(t for t in themes if t.id == "red-perfume")

    # English long copy fits safely inside region
    region = (80, 80, 820, 960)
    blocks_en = fit_text_blocks(
        canvas_size=(1920, 1080),
        text_region=region,
        theme=theme,
        headline="Extraordinary Fragrance Collection For Every Evening",
        subtext="Crafted with rare botanicals and crystal glass flacon precision.",
        cta_tag="NEW COLLECTION",
    )
    assert len(blocks_en) == 4  # cta, headline, divider, subtext
    for b in blocks_en:
        assert b.box[0] >= region[0]
        assert b.box[2] <= region[2]
        assert b.box[3] <= region[3]

    # Hindi / Devanagari Unicode text fits cleanly without crashing
    blocks_hi = fit_text_blocks(
        canvas_size=(1920, 1080),
        text_region=region,
        theme=theme,
        headline="नया प्रीमियम कलेक्शन",
        subtext="बेजोड़ गुणवत्ता और आधुनिक स्टाइल।",
        cta_tag="अभी देखें",
    )
    assert len(blocks_hi) == 4

    # RTL detection & layout mirroring
    assert is_rtl_text("مجموعة فاخرة جديدة") is True
    assert is_rtl_text("New Collection") is False
    assert resolve_effective_layout("text_left_product_right", rtl=True) == "product_left_text_right"
    assert resolve_effective_layout("product_left_text_right", rtl=True) == "text_left_product_right"


def test_seam_safe_zone_check():
    wall = VideoWallConfig(rows=2, cols=2, screen_width=1920, screen_height=1080, bezel_gap_px=20)
    crossing_block = TextBlockLayout(
        kind="headline",
        lines=("CROSSES SEAM",),
        font_path="unused",
        font_size=60,
        weight="bold",
        box=(1700, 400, 2200, 520),  # crosses vertical seam at x=1920
        align="left",
        line_height=70,
    )
    warnings = check_text_seam_safety([crossing_block], wall)
    assert len(warnings) >= 1

    safe_block = TextBlockLayout(
        kind="headline",
        lines=("SAFE IN TILE",),
        font_path="unused",
        font_size=60,
        weight="bold",
        box=(100, 100, 1400, 300),  # strictly inside tile_r1_c1
        align="left",
        line_height=70,
    )
    assert check_text_seam_safety([safe_block], wall) == []


def test_videowall_tile_split_and_bezel_compensation():
    # 1) Zero bezel: reassembling 2x2 tiles must match master pixel-for-pixel
    wall_zero = VideoWallConfig(rows=2, cols=2, screen_width=640, screen_height=360, bezel_gap_px=0)
    master = Image.new("RGB", (1280, 720))
    arr = np.zeros((720, 1280, 3), dtype=np.uint8)
    arr[..., 0] = np.linspace(0, 255, 1280, dtype=np.uint8)[None, :]
    arr[..., 1] = np.linspace(0, 255, 720, dtype=np.uint8)[:, None]
    master = Image.fromarray(arr, mode="RGB")

    tiles = split_master_into_tiles(master, wall_zero)
    assert len(tiles) == 4
    assert [t.rect.label for t in tiles] == ["tile_r1_c1", "tile_r1_c2", "tile_r2_c1", "tile_r2_c2"]

    reassembled = Image.new("RGB", (1280, 720))
    reassembled.paste(tiles[0].image, (0, 0))
    reassembled.paste(tiles[1].image, (640, 0))
    reassembled.paste(tiles[2].image, (0, 360))
    reassembled.paste(tiles[3].image, (640, 360))
    assert np.array_equal(np.array(master), np.array(reassembled))

    # 2) Non-zero bezel gap compensation: tile rects skip exact bezel_gap_px
    wall_gap = VideoWallConfig(rows=2, cols=2, screen_width=640, screen_height=360, bezel_gap_px=24)
    rects = compute_tile_rects(wall_gap)
    assert rects[0].x0 == 0 and rects[0].x1 == 640
    assert rects[1].x0 == 664 and rects[1].x1 == 1304  # 640 + 24px bezel skipped
    assert rects[2].y0 == 384 and rects[2].y1 == 744  # 360 + 24px bezel skipped


def test_lobby_mockup_perspective_warp_all_scenes():
    wall = VideoWallConfig(rows=2, cols=2, screen_width=640, screen_height=360, bezel_gap_px=12)
    master = Image.new("RGB", (1292, 732), (180, 30, 60))
    for scene in ("luxury_mall_atrium", "modern_corporate_lobby", "flagship_retail_store"):
        mockup = render_lobby_mockup(master, wall, scene_id=scene)  # type: ignore[arg-type]
        assert mockup.size == (1600, 1000)


def test_campaign_batch_consistency_and_pixel_exact_logos():
    themes = list(load_system_themes(str(get_settings().resolved_themes_dir)))
    theme = next(t for t in themes if t.id == "red-perfume")
    campaign = CampaignConfig(
        theme_id="red-perfume",
        headline="ROYAL ELIXIR",
        subtext="Intense velvet rose and amber woods.",
        cta_tag="NEW COLLECTION",
        video_wall=VideoWallConfig(rows=1, cols=1, screen_width=1280, screen_height=720),
    )
    settings = RenderSettings(mode="campaign", aspect_ratio="16:9", campaign_config=campaign)

    corners = []
    for idx in range(10):
        raw = make_synthetic_product_png(
            size=(300 + idx * 10, 440),
            transparent_bg=True,
            body_color=(200, 30 + idx * 15, 60),
        )
        with Image.open(io.BytesIO(raw)) as img:
            cutout = img.convert("RGBA")
        rendered, plan, resized_cutout = render_campaign_creative(cutout, theme, settings, campaign)
        assert rendered.size == (1280, 720)
        px, py, pw, ph = plan.product_box
        region = rendered.crop((px, py, px + pw, py + ph))
        assert compute_masked_ssim(resized_cutout, region) > 0.999
        # Top-left background corner stays consistent across all 10 renders
        corners.append(np.array(rendered)[:40, :40, :])

    for c in corners[1:]:
        assert np.array_equal(corners[0], c)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_campaign_video_master_and_tile_mp4_smoke():
    themes = list(load_system_themes(str(get_settings().resolved_themes_dir)))
    theme = next(t for t in themes if t.id == "red-perfume")
    wall = VideoWallConfig(rows=2, cols=2, screen_width=640, screen_height=360, bezel_gap_px=12)
    campaign = CampaignConfig(
        theme_id="red-perfume",
        headline="RED EDITION",
        subtext="2x2 Synchronized Wall",
        cta_tag="LIMITED",
        video_wall=wall,
    )
    settings = RenderSettings(mode="campaign", export_mp4=True, campaign_config=campaign)
    with Image.open(io.BytesIO(make_synthetic_product_png(size=(300, 440), transparent_bg=True))) as img:
        cutout = img.convert("RGBA")

    _, plan, resized_cutout = render_campaign_creative(cutout, theme, settings, campaign)
    master_bytes, tile_map = export_campaign_mp4s(
        cutout_rgba=resized_cutout,
        theme=theme,
        settings=settings,
        campaign=campaign,
        plan=plan,
        duration_seconds=0.4,
        fps=10,
    )
    assert b"ftyp" in master_bytes[:64]
    assert set(tile_map.keys()) == {"tile_r1_c1", "tile_r1_c2", "tile_r2_c1", "tile_r2_c2"}
    for mp4 in tile_map.values():
        assert b"ftyp" in mp4[:64]

