"""Unit tests for cutout cleanup, placement, shadow rendering, SSIM, and MP4 export."""

import io
import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.pipeline.compositor import composite_product_into_spaceframe
from app.pipeline.cutout import clean_cutout_edges, extract_product_cutout
from app.pipeline.quality import compute_masked_ssim
from app.pipeline.video import export_floating_mp4
from app.schemas.job import RenderSettings
from tests.conftest import make_synthetic_product_png


def test_default_render_settings_are_62_scale_and_70_shadow():
    defaults = RenderSettings()
    assert defaults.product_scale == 0.62
    assert defaults.shadow_strength == 0.70


def test_cutout_removes_floor_reflection_and_bottom_streaks():
    # Build product (y=80..360) plus detached floor reflection (y=410..520) and faint bottom streak
    w, h = 400, 600
    rgb = Image.new("RGB", (w, h), (235, 240, 245))
    d_rgb = ImageDraw.Draw(rgb)
    d_rgb.rounded_rectangle((120, 80, 280, 360), radius=20, fill=(25, 95, 210))
    d_rgb.rectangle((160, 190, 240, 250), fill=(255, 255, 255))
    # Floor reflection pixels in source image
    d_rgb.rounded_rectangle((125, 410, 275, 520), radius=16, fill=(70, 115, 190))

    raw_buf = io.BytesIO()
    rgb.save(raw_buf, format="PNG")

    def segmenter_with_reflection(img: Image.Image, model_name: str) -> Image.Image:
        alpha = np.zeros((h, w), dtype=np.uint8)
        # Main product solid alpha
        alpha[80:360, 120:280] = 255
        # Faint semi-transparent streak attached directly below base
        alpha[360:390, 140:260] = 110
        # Detached semi-transparent floor reflection island below product
        alpha[410:520, 125:275] = 140
        out = img.convert("RGBA")
        out.putalpha(Image.fromarray(alpha, mode="L"))
        return out

    cutout = extract_product_cutout(raw_buf.getvalue(), segmenter=segmenter_with_reflection)
    # Cropped height must match only main product (~280px + padding), NOT include reflection down to y=520!
    assert cutout.height <= 300
    arr = np.array(cutout)
    # Ensure interior logo pixel at center of product remains intact
    assert np.all(arr[cutout.height // 2 - 10 : cutout.height // 2 + 10, cutout.width // 2 - 10 : cutout.width // 2 + 10, 3] == 255)


def test_cutout_preserves_interior_pixels_and_autocrops():
    raw_bytes = make_synthetic_product_png(size=(400, 600), transparent_bg=False)
    with Image.open(io.BytesIO(raw_bytes)) as img:
        orig_rgb = img.convert("RGB")
        orig_arr = np.array(orig_rgb)

    # Deterministic mock segmenter masking the central product silhouette
    def fake_segmenter(rgb_img: Image.Image, model_name: str) -> Image.Image:
        w, h = rgb_img.size
        alpha = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(alpha)
        d.rounded_rectangle((int(w * 0.25), int(h * 0.15), int(w * 0.75), int(h * 0.85)), radius=24, fill=255)
        out = rgb_img.convert("RGBA")
        out.putalpha(alpha)
        return out

    cutout = extract_product_cutout(raw_bytes, segmenter=fake_segmenter)
    # Tightly cropped around product (originally 200x420 + 4px padding each side)
    assert cutout.width < 230
    assert cutout.height < 440

    # Interior opaque pixels (center logo region) must match original RGB bit-for-bit
    cut_arr = np.array(cutout)
    ch, cw = cut_arr.shape[:2]
    center_cut = cut_arr[ch // 2 - 20 : ch // 2 + 20, cw // 2 - 20 : cw // 2 + 20, :3]
    center_orig = orig_arr[300 - 20 : 300 + 20, 200 - 20 : 200 + 20]
    assert np.array_equal(center_cut, center_orig)


def test_clean_cutout_edges_feathers_without_alpha_loss_inside():
    rgb = Image.new("RGB", (100, 100), (30, 100, 200))
    alpha = np.zeros((100, 100), dtype=np.uint8)
    alpha[20:80, 20:80] = 255
    cleaned = clean_cutout_edges(rgb, alpha, feather_px=1.5)
    arr = np.array(cleaned)
    # Deep interior remains 255 alpha and exact RGB
    assert np.all(arr[30:70, 30:70, 3] == 255)
    assert np.all(arr[30:70, 30:70, :3] == np.array([30, 100, 200]))
    # Boundary has smooth transition
    assert 0 < int(arr[20, 50, 3]) < 255


def test_compositor_shadow_placement_and_pixel_identical_logo():
    cutout_bytes = make_synthetic_product_png(size=(360, 540), transparent_bg=True)
    cutout = extract_product_cutout(cutout_bytes)

    settings_shadow = RenderSettings(
        frame_color="gold",
        aspect_ratio="9:16",
        output_size="1080p",
        shadow_strength=0.85,
        product_scale=0.60,
        color_grade_strength=0.0,
        caption="NEW ARRIVAL",
    )
    settings_no_shadow = settings_shadow.model_copy(update={"shadow_strength": 0.0})

    rendered_with_shadow, plan, resized_cutout, _ = composite_product_into_spaceframe(cutout, settings_shadow)
    rendered_no_shadow, _, _, _ = composite_product_into_spaceframe(cutout, settings_no_shadow)

    assert rendered_with_shadow.size == (1080, 1920)
    # Product height should be close to 60% of back wall height
    assert 0.50 <= (plan.height / 1478.0) <= 0.68

    # Elliptical shadow must darken the floor beneath the product (relative to backdrop luminance)
    arr_sh = np.array(rendered_with_shadow)
    arr_no = np.array(rendered_no_shadow)
    floor_patch_sh = arr_sh[plan.shadow_cy - 10 : plan.shadow_cy + 10, plan.shadow_cx - 30 : plan.shadow_cx + 30]
    floor_patch_no = arr_no[plan.shadow_cy - 10 : plan.shadow_cy + 10, plan.shadow_cx - 30 : plan.shadow_cx + 30]
    assert float(floor_patch_sh.mean()) < float(floor_patch_no.mean())

    # On an explicit light manual niche wall, shadow darkening exceeds 10 intensity levels
    from app.schemas.palette import BackgroundConfig

    manual_sh, plan_m, _, _ = composite_product_into_spaceframe(
        cutout,
        settings_shadow.model_copy(update={"background_config": BackgroundConfig(mode="manual")}),
    )
    manual_no, _, _, _ = composite_product_into_spaceframe(
        cutout,
        settings_no_shadow.model_copy(update={"background_config": BackgroundConfig(mode="manual")}),
    )
    m_sh = np.array(manual_sh)[plan_m.shadow_cy - 10 : plan_m.shadow_cy + 10, plan_m.shadow_cx - 30 : plan_m.shadow_cx + 30]
    m_no = np.array(manual_no)[plan_m.shadow_cy - 10 : plan_m.shadow_cy + 10, plan_m.shadow_cx - 30 : plan_m.shadow_cx + 30]
    assert float(m_sh.mean()) < float(m_no.mean()) - 10.0

    # Product region SSIM must be ~1.0 and opaque interior pixels must be bit-for-bit identical
    region = rendered_with_shadow.crop((plan.x, plan.y, plan.x + plan.width, plan.y + plan.height))
    ssim = compute_masked_ssim(resized_cutout, region)
    assert ssim > 0.999

    cut_arr = np.array(resized_cutout)
    reg_arr = np.array(region)
    opaque = cut_arr[..., 3] == 255
    assert np.array_equal(cut_arr[opaque, :3], reg_arr[opaque, :3])


def test_spatial_portrait_keeps_the_product_sharp_inside_four_lit_walls():
    from app.templates.generator import _spatial_portrait_geometry

    cutout = Image.new("RGBA", (280, 400), (12, 91, 64, 255))
    settings = RenderSettings(
        frame_color="Natural Wood",
        background_config={
            "image_display_profile": "spatial_portrait",
            "mode": "manual",
            "manual_bg_color_1": "#F6F8FA",
            "manual_bg_color_2": "#E3E8EA",
        },
    )
    rendered, plan, resized, _ = composite_product_into_spaceframe(cutout, settings)
    assert rendered.size == (1080, 1920)
    geometry = _spatial_portrait_geometry(*rendered.size)
    bx0, by0, bx1, by1 = geometry.back_box
    assert bx0 < plan.x < plan.x + plan.width < bx1
    assert by0 < plan.y < plan.y + plan.height < by1
    region = rendered.crop((plan.x, plan.y, plan.x + plan.width, plan.y + plan.height))
    assert np.array_equal(np.asarray(region), np.asarray(resized)[..., :3])
    image = np.asarray(rendered)
    ox0, oy0, ox1, oy1 = geometry.outer_box
    walls = (
        image[plan.shadow_cy - geometry.aperture_height // 2, ox0:bx0, 1],
        image[plan.shadow_cy - geometry.aperture_height // 2, bx1:ox1, 1],
        image[oy0:by0, geometry.width // 2, 1],
        image[by1:oy1, geometry.width // 2, 1],
    )
    assert all(np.ptp(wall) > 20 for wall in walls)


def test_ten_product_batch_visual_consistency():
    settings = RenderSettings(
        frame_color="gold",
        niche_wall_color="#F4F5F7",
        aspect_ratio="1:1",
        output_size="1080p",
        shadow_strength=0.65,
        product_scale=0.60,
    )
    renders = []
    for idx in range(10):
        raw = make_synthetic_product_png(
            size=(300 + idx * 15, 420 + idx * 10),
            transparent_bg=True,
            body_color=(30 + idx * 18, 90, 210 - idx * 12),
        )
        cutout = extract_product_cutout(raw)
        img, _, _, _ = composite_product_into_spaceframe(cutout, settings)
        renders.append(np.array(img))

    # Top frame border and upper ceiling pixels must be 100% identical across all 10 outputs
    ref_top_border = renders[0][:35, :, :]
    for r in renders[1:]:
        assert np.array_equal(ref_top_border, r[:35, :, :])


def test_ssim_detects_altered_logo():
    cutout_bytes = make_synthetic_product_png(size=(300, 450), transparent_bg=True)
    with Image.open(io.BytesIO(cutout_bytes)) as img:
        cutout = img.convert("RGBA")

    altered = cutout.convert("RGB")
    draw = ImageDraw.Draw(altered)
    # Paint over the center logo region
    draw.rectangle((100, 175, 200, 275), fill=(0, 0, 0))

    score = compute_masked_ssim(cutout, altered)
    assert score < 0.85


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_mp4_export_smoke():
    cutout_bytes = make_synthetic_product_png(size=(300, 450), transparent_bg=True)
    cutout = extract_product_cutout(cutout_bytes)
    settings = RenderSettings(aspect_ratio="1:1", output_size="1080p", export_mp4=True)
    _, plan, resized_cutout, _ = composite_product_into_spaceframe(cutout, settings)

    mp4_bytes = export_floating_mp4(
        cutout_rgba=resized_cutout,
        settings=settings,
        plan=plan,
        duration_seconds=0.5,
        fps=10,
    )
    assert len(mp4_bytes) > 1000
    assert b"ftyp" in mp4_bytes[:64]

