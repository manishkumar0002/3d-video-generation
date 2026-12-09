"""Unit tests for procedural 3D space-frame template generation."""

import numpy as np

from app.schemas.job import RenderSettings
from app.templates.generator import generate_template, normalize_frame_color
from app.templates.specs import FRAME_PALETTES, get_canvas_size


def test_all_four_frame_materials_and_aliases():
    assert normalize_frame_color("Matte Black") == "black"
    assert normalize_frame_color("matte_black") == "black"
    assert RenderSettings(frame_color="Matte Black").frame_color == "black"

    # Verify outer frame top border RGB profiles are strictly distinct per material
    samples: dict[str, np.ndarray] = {}
    for mat in ("gold", "black", "silver", "wood"):
        tpl = generate_template(frame_color=mat, niche_wall_color="#F4F5F7", aspect_ratio="1:1", output_size="1080p")
        arr = np.array(tpl.image)
        # Sample top frame border region (inside bevel edge, outside inner reveal)
        samples[mat] = arr[8:26, 200:880].mean(axis=(0, 1))

    # Matte Black must be dark and neutral (never brown/wood where R >> B)
    r_b, g_b, b_b = samples["black"]
    assert max(r_b, g_b, b_b) < 55.0
    assert abs(r_b - b_b) < 8.0

    # Wood must be warm brown (R > G > B) and clearly brighter/warmer than black
    r_w, g_w, b_w = samples["wood"]
    assert r_w > g_w > b_w
    assert (r_w - b_w) > 45.0

    # Gold must have warm yellow metallic signature (R > G > B and bright)
    r_g, g_g, b_g = samples["gold"]
    assert r_g > g_g > b_g
    assert r_g > 150.0

    # Silver must be bright neutral gray
    r_s, g_s, b_s = samples["silver"]
    assert min(r_s, g_s, b_s) > 140.0
    assert abs(r_s - b_s) < 15.0


def test_canvas_dimensions_for_all_ratios():
    assert get_canvas_size("9:16", "1080p") == (1080, 1920)
    assert get_canvas_size("9:16", "4K") == (2160, 3840)
    assert get_canvas_size("16:9", "1080p") == (1920, 1080)
    assert get_canvas_size("1:1", "1080p") == (1080, 1080)
    assert get_canvas_size("4:5", "1080p") == (1080, 1350)


def test_template_generation_all_frames_and_caching():
    for frame_color in FRAME_PALETTES:
        tpl = generate_template(
            frame_color=frame_color,
            niche_wall_color="#F4F5F7",
            aspect_ratio="9:16",
            output_size="1080p",
        )
        assert tpl.image.size == (1080, 1920)
        arr = np.array(tpl.image)
        assert arr.shape == (1920, 1080, 3)

        # Ceiling wall remains cleanly lit without top LED spotlight puck
        lx, ly = tpl.geometry.ceiling_light_center
        assert float(arr[ly, lx].mean()) > 195.0

    # Caching check: repeated call with identical arguments returns same cached object
    t1 = generate_template("gold", "#F4F5F7", "1:1", "1080p")
    t2 = generate_template("gold", "#F4F5F7", "1:1", "1080p")
    assert t1 is t2


def test_uniform_box_removes_top_light_and_shades():
    tpl = generate_template(
        frame_color="gold",
        niche_wall_color="#FFFFFF",
        aspect_ratio="9:16",
        output_size="1080p",
        bg_color_1="#FFFFFF",
        bg_color_2="#FFFFFF",
        uniform_box=True,
    )
    arr = np.array(tpl.image)
    lx, ly = tpl.geometry.ceiling_light_center
    bx0, by0, bx1, by1 = tpl.geometry.back_box
    ox0, oy0, ox1, oy1 = tpl.geometry.outer_box
    ceil_px = arr[ly, lx]
    back_px = arr[(by0 + by1) // 2, (bx0 + bx1) // 2]
    floor_px = arr[(by1 + oy1) // 2, (bx0 + bx1) // 2]
    # Soft low-contrast matte studio white (<= 225) with smooth 3D perspective depth & zero spotlight puck
    assert 175 <= int(back_px.min()) and int(back_px.max()) <= 225
    assert abs(float(arr[ly, lx].mean()) - float(arr[ly, max(ox0 + 40, lx - 120)].mean())) < 10.0
    assert float(ceil_px.mean()) < float(back_px.mean()) < float(arr[oy1 - 24, (ox0 + ox1) // 2].mean())

