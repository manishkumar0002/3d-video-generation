"""Unit tests for Feature 1: Product-Aware Background (LAB k-means, CIEDE2000, WCAG, Hybrid & AI prompt)."""

import io

import numpy as np
from PIL import Image, ImageDraw

from app.pipeline.compositor import composite_product_into_spaceframe
from app.pipeline.palette import (
    analyze_product_colors,
    generate_palette_suggestions,
    hex_to_rgb,
    select_palette_for_product,
    wcag_contrast_ratio,
)
from app.providers.base import build_master_prompt
from app.schemas.job import RenderSettings
from app.schemas.palette import BackgroundConfig
from tests.conftest import make_synthetic_product_png


def test_lab_kmeans_colorful_and_neutral_products():
    # 1. Blue product -> navy/teal deep background, never white
    blue_bytes = make_synthetic_product_png(size=(320, 460), transparent_bg=True, body_color=(20, 85, 220))
    with Image.open(io.BytesIO(blue_bytes)) as img:
        analysis_b, pal_b, _ = select_palette_for_product(img, BackgroundConfig(strategy="monochrome_deep"))
    assert analysis_b.is_neutral is False
    r, g, b = hex_to_rgb(pal_b.bg_color_1)
    assert b > r and max(r, g, b) < 200  # deep navy/teal, never plain white

    # 2. Red product -> burgundy background
    red_bytes = make_synthetic_product_png(size=(320, 460), transparent_bg=True, body_color=(210, 28, 45))
    with Image.open(io.BytesIO(red_bytes)) as img:
        analysis_r, pal_r, _ = select_palette_for_product(img, BackgroundConfig(strategy="monochrome_deep"))
    assert analysis_r.is_neutral is False
    rr, gr, br = hex_to_rgb(pal_r.bg_color_1)
    assert rr > gr and rr > br and rr < 180

    # 3. White neutral product -> saturation < 0.12 -> category accent, never plain white
    white_img = Image.new("RGBA", (300, 400), (0, 0, 0, 0))
    d = ImageDraw.Draw(white_img)
    d.rounded_rectangle((70, 50, 230, 350), radius=20, fill=(244, 244, 246, 255))
    analysis_w, pal_perfume, _ = select_palette_for_product(
        white_img,
        BackgroundConfig(category="perfume"),
    )
    assert analysis_w.is_neutral is True
    assert analysis_w.saturation < 0.12
    assert pal_perfume.bg_color_1 != "#FFFFFF"
    pr, pg, pb = hex_to_rgb(pal_perfume.bg_color_1)
    assert pr > pg and pr < 160  # deep burgundy for perfume

    _, pal_watch, _ = select_palette_for_product(white_img, BackgroundConfig(category="watch"))
    wr, wg, wb = hex_to_rgb(pal_watch.bg_color_1)
    assert wb > wr  # navy for watch


def test_ciede2000_contrast_guarantee_and_wcag_text_contrast():
    for color in [(20, 90, 210), (220, 40, 50), (245, 245, 245), (18, 18, 20), (235, 195, 45)]:
        img = Image.new("RGBA", (240, 320), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle((50, 40, 190, 280), radius=20, fill=(*color, 255))
        analysis, edge_lab = analyze_product_colors(img)
        suggestions = generate_palette_suggestions(analysis, edge_lab=edge_lab, category="tech")
        assert len(suggestions) == 4
        for s in suggestions:
            assert s.contrast_delta_e >= 25.0
            assert s.text_contrast_ratio >= 4.5
            assert wcag_contrast_ratio(s.text_color, s.bg_color_1) >= 4.5


def test_hybrid_product_aware_background_and_prompt_template():
    raw = make_synthetic_product_png(size=(360, 520), transparent_bg=True, body_color=(20, 90, 220))
    with Image.open(io.BytesIO(raw)) as img:
        cutout = img.convert("RGBA")

    settings = RenderSettings(mode="hybrid", frame_color="gold", aspect_ratio="9:16")
    rendered, plan, resized_cutout, pal = composite_product_into_spaceframe(cutout, settings, caption="AQUA")
    assert pal is not None
    assert pal.bg_color_1 != "#FFFFFF"

    # Verify niche wall inside back box is product-aware (not plain white 244,245,247)
    arr = np.array(rendered)
    wall_sample = arr[260:320, 220:300].mean(axis=(0, 1))
    assert float(wall_sample.mean()) < 200.0

    # Verify opaque interior product pixels remain bit-for-bit identical
    region = np.array(rendered.crop((plan.x, plan.y, plan.x + plan.width, plan.y + plan.height)))
    cut_arr = np.array(resized_cutout)
    opaque = cut_arr[..., 3] == 255
    assert np.array_equal(cut_arr[opaque, :3], region[opaque, :3])

    prompt = build_master_prompt(
        settings,
        product_name="Fanta Can",
        product_color="cobalt blue",
        bg_color_1=pal.bg_color_1,
        bg_color_2=pal.bg_color_2,
    )
    assert "Do NOT use plain white" in prompt
    assert "Negative: plain white background" in prompt
    assert pal.bg_color_1 in prompt


def test_auto_strategy_always_matches_product_color_and_hybrid_360_api(client):
    import json, time
    from tests.conftest import make_synthetic_product_png

    # Auto strategy on blue & red must pick same color family (never complementary brown)
    blue_bytes = make_synthetic_product_png(size=(300, 420), transparent_bg=True, body_color=(20, 90, 220))
    with Image.open(io.BytesIO(blue_bytes)) as im_b:
        _, pal_b, _ = select_palette_for_product(im_b, BackgroundConfig(strategy="auto"))
    rb, gb, bb = hex_to_rgb(pal_b.bg_color_1)
    assert pal_b.strategy == "monochrome_deep"
    assert bb > rb

    red_bytes = make_synthetic_product_png(size=(300, 420), transparent_bg=True, body_color=(215, 25, 45))
    with Image.open(io.BytesIO(red_bytes)) as im_r:
        _, pal_r, _ = select_palette_for_product(im_r, BackgroundConfig(strategy="auto"))
    rr, gr, br = hex_to_rgb(pal_r.bg_color_1)
    assert pal_r.strategy == "monochrome_deep"
    assert rr > br

    # Saved auto-motion settings still produce an MP4 from the original photo.
    res = client.post(
        "/jobs",
        files=[("files", ("blue_bottle.png", blue_bytes, "image/png"))],
        data={
            "settings": json.dumps(
                {
                    "mode": "hybrid",
                    "frame_color": "gold",
                    "aspect_ratio": "1:1",
                    "auto_rotate_360": True,
                }
            )
        },
    )
    assert res.status_code == 201
    jid = res.json()["id"]
    deadline = time.monotonic() + 20.0
    done = None
    while time.monotonic() < deadline:
        done = client.get(f"/jobs/{jid}").json()
        if done["status"] in ("completed", "partial_failed", "failed"):
            break
        time.sleep(0.1)
    assert done is not None and done["status"] == "completed", done
    item = done["items"][0]
    assert item["resolved_palette"]["strategy"] == "monochrome_deep"
    assert item["output_png_url"] is not None
    assert item["output_mp4_url"] is not None
    assert item["viewer_url"] is None
    assert item["glb_url"] is None

    # Custom backgrounds are also supported in photo motion.
    bg_img = Image.new("RGB", (300, 300), (24, 138, 92))
    bg_buf = io.BytesIO()
    bg_img.save(bg_buf, format="PNG")
    bg_bytes = bg_buf.getvalue()

    an_bg = client.post(
        "/analyze/color",
        files=[("file", ("green_bg.png", bg_bytes, "image/png"))],
        data={"is_background": "true"},
    )
    assert an_bg.status_code == 200
    assert an_bg.json()["analysis"]["dominant_color"].startswith("#")

    res_bg = client.post(
        "/jobs",
        files=[
            ("files", ("blue_bottle.png", blue_bytes, "image/png")),
            ("custom_background", ("green_bg.png", bg_bytes, "image/png")),
        ],
        data={
            "settings": json.dumps(
                {
                    "mode": "hybrid",
                    "frame_color": "gold",
                    "aspect_ratio": "1:1",
                    "auto_rotate_360": True,
                    "export_mp4": True,
                    "background_config": {
                        "mode": "manual",
                        "manual_bg_color_1": "#FFFFFF",
                        "manual_bg_color_2": "#ECEFF3",
                        "custom_bg_mode": "image",
                        "custom_bg_tint_strength": 0.0,
                    },
                }
            )
        },
    )
    assert res_bg.status_code == 201
    jid_bg = res_bg.json()["id"]
    deadline_bg = time.monotonic() + 20.0
    done_bg = None
    while time.monotonic() < deadline_bg:
        done_bg = client.get(f"/jobs/{jid_bg}").json()
        if done_bg["status"] in ("completed", "partial_failed", "failed"):
            break
        time.sleep(0.1)
    assert done_bg is not None and done_bg["status"] == "completed", done_bg
    item_bg = done_bg["items"][0]
    assert item_bg["output_mp4_url"] is not None
    png_resp = client.get(f"/jobs/{jid_bg}/items/{item_bg['id']}/preview?kind=png")
    assert png_resp.status_code == 200
    out_im = np.array(Image.open(io.BytesIO(png_resp.content)).convert("RGB"))
    sample_px = out_im[out_im.shape[0] // 2, int(out_im.shape[1] * 0.14)]
    assert int(sample_px[1]) > int(sample_px[0]) and int(sample_px[1]) > int(sample_px[2])


def test_dark_background_video_in_spaceframe_box(client):
    """Black/dark-background MP4 upload in Hybrid mode keys out dark backdrop and plays inside SpaceFrame box."""
    import cv2
    import json
    import tempfile
    import time
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        vid_path = Path(tmp) / "dark_subject.mp4"
        vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (180, 180))
        assert vw.isOpened()
        for f_i in range(18):
            frame = np.full((180, 180, 3), (19, 24, 25), dtype=np.uint8)
            cx = 90 + int(round(12 * np.sin(2.0 * np.pi * f_i / 18.0)))
            cv2.circle(frame, (cx, 90), 34, (40, 140, 255), -1)  # BGR bright orange circle
            vw.write(frame)
        vw.release()
        vid_bytes = vid_path.read_bytes()

    res = client.post(
        "/jobs",
        files=[("files", ("dark_subject.mp4", vid_bytes, "video/mp4"))],
        data={
            "settings": json.dumps(
                {
                    "mode": "hybrid",
                    "frame_color": "gold",
                    "aspect_ratio": "1:1",
                    "output_size": "1080p",
                    "video_quality": "preview",
                    "auto_rotate_360": True,
                    "export_mp4": True,
                    "background_config": {
                        "mode": "manual",
                        "manual_bg_color_1": "#FFFFFF",
                        "manual_bg_color_2": "#ECEFF3",
                        "video_display_mode": "key_black_bg",
                    },
                }
            )
        },
    )
    assert res.status_code == 201, res.text
    jid = res.json()["id"]
    deadline = time.monotonic() + 30.0
    done = None
    while time.monotonic() < deadline:
        done = client.get(f"/jobs/{jid}").json()
        if done["status"] in ("completed", "partial_failed", "failed"):
            break
        time.sleep(0.1)
    assert done is not None and done["status"] == "completed", done
    item = done["items"][0]
    assert item["output_png_url"] is not None
    assert item["output_mp4_url"] is not None
    assert item["video_quality_meta"] is not None

    png_resp = client.get(f"/jobs/{jid}/items/{item['id']}/preview?kind=png")
    assert png_resp.status_code == 200
    out_im = np.array(Image.open(io.BytesIO(png_resp.content)).convert("RGB"))
    # Niche wall around subject must show White SpaceFrame backdrop, NOT dark video background
    wall_px = out_im[int(out_im.shape[0] * 0.25), int(out_im.shape[1] * 0.08)]
    assert int(wall_px[0]) > 205 and int(wall_px[1]) > 205 and int(wall_px[2]) > 205


def test_full_video_cover_in_box_without_bg_removal(client):
    """Exact full-cover video playback keeps original textured background and fills full SpaceFrame aperture."""
    import cv2
    import json
    import tempfile
    import time
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        vid_path = Path(tmp) / "textured_scene.mp4"
        vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (180, 320))
        assert vw.isOpened()
        for f_i in range(10):
            # Warm textured non-black background + bright blue product band
            frame = np.full((320, 180, 3), (38, 72, 125), dtype=np.uint8)  # BGR rich bronze/brown
            cv2.rectangle(frame, (45, 70 + f_i), (135, 250 + f_i), (220, 140, 40), -1)
            vw.write(frame)
        vw.release()
        vid_bytes = vid_path.read_bytes()

    res = client.post(
        "/jobs",
        files=[("files", ("textured_scene.mp4", vid_bytes, "video/mp4"))],
        data={
            "settings": json.dumps(
                {
                    "mode": "hybrid",
                    "frame_color": "gold",
                    "aspect_ratio": "9:16",
                    "output_size": "1080p",
                    "video_quality": "preview",
                    "auto_rotate_360": True,
                    "export_mp4": True,
                    "background_config": {
                        "mode": "manual",
                        "manual_bg_color_1": "#DCE0E6",
                        "manual_bg_color_2": "#DCE0E6",
                        "uniform_box": True,
                        "keep_video_background": True,
                    },
                }
            )
        },
    )
    assert res.status_code == 201, res.text
    jid = res.json()["id"]
    deadline = time.monotonic() + 30.0
    done = None
    while time.monotonic() < deadline:
        done = client.get(f"/jobs/{jid}").json()
        if done["status"] in ("completed", "partial_failed", "failed"):
            break
        time.sleep(0.1)
    assert done is not None and done["status"] == "completed", done
    item = done["items"][0]
    assert item["output_mp4_url"] is not None
    png_resp = client.get(f"/jobs/{jid}/items/{item['id']}/preview?kind=png")
    assert png_resp.status_code == 200
    out_im = np.array(Image.open(io.BytesIO(png_resp.content)).convert("RGB"))
    # Outer 3D perspective wall smoothly matches the bronze video background color (no clashing grey frame)
    wall_px = out_im[out_im.shape[0] // 2, int(out_im.shape[1] * 0.10)]
    inner_px = out_im[out_im.shape[0] // 2, int(out_im.shape[1] * 0.24)]
    assert int(wall_px[0]) > int(wall_px[2]) + 15
    assert int(inner_px[0]) > int(inner_px[2]) + 30


def test_original_video_centered_inside_spaceframe_enclosure_and_scale(client):
    """Original uploaded video plays centered, uncropped, and aspect-locked inside the 5-wall 3D enclosure."""
    import cv2
    import json
    import tempfile
    import time
    from pathlib import Path

    # 16:9 widescreen video inside a 9:16 SpaceFrame enclosure must NOT crop or cover back/side walls
    with tempfile.TemporaryDirectory() as tmp:
        vid_path = Path(tmp) / "wide_clip.mp4"
        vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (320, 180))
        assert vw.isOpened()
        for f_i in range(12):
            frame = np.full((180, 320, 3), (30, 180, 60), dtype=np.uint8)  # Bright green BGR card
            cv2.rectangle(frame, (20 + f_i * 4, 30), (140 + f_i * 4, 150), (240, 240, 255), -1)
            vw.write(frame)
        vw.release()
        vid_bytes = vid_path.read_bytes()

    def _run_job(scale: float) -> tuple[dict, np.ndarray]:
        res = client.post(
            "/jobs",
            files=[("files", ("wide_clip.mp4", vid_bytes, "video/mp4"))],
            data={
                "settings": json.dumps(
                    {
                        "mode": "hybrid",
                        "frame_color": "gold",
                        "aspect_ratio": "9:16",
                        "output_size": "1080p",
                        "video_quality": "preview",
                        "product_scale": scale,
                        "shadow_strength": 0.60,
                        "background_config": {
                            "mode": "manual",
                            "manual_bg_color_1": "#DCE0E6",
                            "manual_bg_color_2": "#DCE0E6",
                            "uniform_box": True,
                            "video_display_mode": "original_in_box",
                        },
                    }
                )
            },
        )
        assert res.status_code == 201, res.text
        jid = res.json()["id"]
        deadline = time.monotonic() + 30.0
        done = None
        while time.monotonic() < deadline:
            done = client.get(f"/jobs/{jid}").json()
            if done["status"] in ("completed", "partial_failed", "failed"):
                break
            time.sleep(0.1)
        assert done is not None and done["status"] == "completed", done
        item = done["items"][0]
        assert item["enclosure_url"] is not None
        assert item["video_placement"] is not None
        enc_resp = client.get(f"/jobs/{jid}/items/{item['id']}/preview?kind=enclosure")
        assert enc_resp.status_code == 200
        png_resp = client.get(f"/jobs/{jid}/items/{item['id']}/preview?kind=png")
        assert png_resp.status_code == 200
        return item, np.array(Image.open(io.BytesIO(png_resp.content)).convert("RGB"))

    item_sm, _ = _run_job(0.40)
    item_lg, out_lg = _run_job(0.75)

    p_sm = item_sm["video_placement"]
    p_lg = item_lg["video_placement"]
    # Original 16:9 aspect ratio (1.777...) preserved cleanly with zero cropping/stretching
    ar_lg = p_lg["width"] / float(p_lg["height"])
    assert abs(ar_lg - (16.0 / 9.0)) < 0.04
    # Configurable product_scale grows video cleanly without altering enclosure box canvas size
    assert p_lg["width"] > p_sm["width"]
    assert p_lg["canvas_width"] == p_sm["canvas_width"]
    assert p_lg["canvas_height"] == p_sm["canvas_height"]
    # Back wall above centered video and left interior wall remain neutral light grey SpaceFrame color
    back_above = out_lg[int(out_lg.shape[0] * 0.22), out_lg.shape[1] // 2]
    left_wall = out_lg[out_lg.shape[0] // 2, int(out_lg.shape[1] * 0.11)]
    assert abs(int(back_above[0]) - int(back_above[1])) < 15 and int(back_above[0]) > 145
    assert abs(int(left_wall[0]) - int(left_wall[1])) < 15 and int(left_wall[0]) > 145
    # Center shows actual uncropped original video green pixel
    center_px = out_lg[out_lg.shape[0] // 2, out_lg.shape[1] // 2]
    assert int(center_px[1]) > int(center_px[0]) + 40


def test_recessed_floating_and_display_treatments_preserve_video(client):
    """Recessed, Floating, Dark Display, and Solid Env integrate inside chamber without altering original pixels."""
    import cv2
    import json
    import tempfile
    import time
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        vid_path = Path(tmp) / "brand_clip.mp4"
        vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (240, 240))
        assert vw.isOpened()
        for _ in range(10):
            frame = np.full((240, 240, 3), (200, 110, 40), dtype=np.uint8)  # Crisp cobalt blue BGR
            cv2.rectangle(frame, (80, 80), (160, 160), (45, 200, 245), -1)  # Bright gold center badge
            vw.write(frame)
        vw.release()
        vid_bytes = vid_path.read_bytes()

    def _run(bg_overrides: dict) -> tuple[dict, np.ndarray]:
        res = client.post(
            "/jobs",
            files=[("files", ("brand_clip.mp4", vid_bytes, "video/mp4"))],
            data={
                "settings": json.dumps(
                    {
                        "mode": "hybrid",
                        "frame_color": "black",
                        "aspect_ratio": "9:16",
                        "output_size": "1080p",
                        "video_quality": "preview",
                        "product_scale": 0.72,
                        "shadow_strength": 0.50,
                        "background_config": {
                            "mode": "auto",
                            "uniform_box": True,
                            "video_display_mode": "original_in_box",
                            **bg_overrides,
                        },
                    }
                )
            },
        )
        assert res.status_code == 201, res.text
        jid = res.json()["id"]
        deadline = time.monotonic() + 30.0
        done = None
        while time.monotonic() < deadline:
            done = client.get(f"/jobs/{jid}").json()
            if done["status"] in ("completed", "partial_failed", "failed"):
                break
            time.sleep(0.1)
        assert done is not None and done["status"] == "completed", done
        item = done["items"][0]
        png_resp = client.get(f"/jobs/{jid}/items/{item['id']}/preview?kind=png")
        assert png_resp.status_code == 200
        return item, np.array(Image.open(io.BytesIO(png_resp.content)).convert("RGB"))

    item_rec, img_rec = _run({"display_mount": "recessed", "video_treatment": "dark_display", "video_depth": 0.65})
    item_flt, img_flt = _run({"display_mount": "floating", "video_treatment": "solid_env", "manual_bg_color_1": "#ECEFF3", "manual_bg_color_2": "#D8DDE6", "video_depth": 0.65})
    item_full, img_full = _run({"display_mount": "full_interior", "video_treatment": "charcoal_env"})

    p_rec = item_rec["video_placement"]
    p_flt = item_flt["video_placement"]
    p_full = item_full["video_placement"]
    assert p_rec["display_mount"] == "recessed"
    assert p_flt["display_mount"] == "floating"
    assert p_full["display_mount"] == "full_interior"
    assert p_rec["back_box"] is not None and p_rec["outer_box"] is not None
    # Full interior uses largest cavity width, recessed sits mid-large, floating keeps wider chamber breathing room
    assert p_full["width"] >= p_rec["width"] > p_flt["width"]

    # Dark Display produces a dark enclosure surround while preserving original gold center badge pixels
    rec_top_wall = img_rec[int(img_rec.shape[0] * 0.22), img_rec.shape[1] // 2]
    assert int(rec_top_wall.mean()) < 55
    rec_center = img_rec[img_rec.shape[0] // 2, img_rec.shape[1] // 2]
    assert int(rec_center[0]) > 200 and int(rec_center[1]) > 160 and int(rec_center[2]) < 80

    # Charcoal Env keeps dark slate interior walls (~25..65 luma) while preserving badge pixels cleanly
    full_left_wall = img_full[img_full.shape[0] // 2, int(img_full.shape[1] * 0.11)]
    assert 20 <= int(full_left_wall.mean()) <= 65
    full_center = img_full[img_full.shape[0] // 2, img_full.shape[1] // 2]
    assert int(full_center[0]) > 200 and int(full_center[1]) > 160 and int(full_center[2]) < 80

    # Solid Environment produces a bright surround while keeping exact untouched original badge pixels
    flt_top_wall = img_flt[int(img_flt.shape[0] * 0.22), img_flt.shape[1] // 2]
    assert int(flt_top_wall.mean()) > 150
    flt_center = img_flt[img_flt.shape[0] // 2, img_flt.shape[1] // 2]
    assert int(flt_center[0]) > 200 and int(flt_center[1]) > 160 and int(flt_center[2]) < 80


def test_universal_any_background_video_removal_in_spaceframe_box(monkeypatch, client):
    """Non-dark/colored video automatically keys out its background using AI segmentation + DIS flow."""
    import cv2
    import json
    import tempfile
    import time
    from pathlib import Path
    import app.pipeline.video_keyer as vk

    # Stub rembg session inside offline CI/unit test so universal path tests segmentation + DIS optical flow fast
    class _FakeDisSession:
        def predict(self, pil_img):
            arr = np.array(pil_img.convert("RGB"), dtype=np.uint8)
            # Segment bright coral product rectangle from textured green/tan backdrop
            fg = (arr[..., 0] > 180) & (arr[..., 2] < 110)
            mask = np.where(fg, 255, 0).astype(np.uint8)
            return [Image.fromarray(mask, mode="L")]

    monkeypatch.setattr(vk, "get_rembg_session", lambda model_name: _FakeDisSession())

    with tempfile.TemporaryDirectory() as tmp:
        vid_path = Path(tmp) / "outdoor_scene.mp4"
        vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 18.0, (200, 200))
        assert vw.isOpened()
        for f_i in range(9):
            # Bright green textured backdrop (is_dark_bg=False)
            frame = np.full((200, 200, 3), (95, 195, 110), dtype=np.uint8)
            dx = int(round(6 * np.sin(f_i * 0.7)))
            cv2.rectangle(frame, (70 + dx, 45), (130 + dx, 155), (45, 90, 235), -1)  # BGR coral-red subject
            vw.write(frame)
        vw.release()
        vid_bytes = vid_path.read_bytes()

    res = client.post(
        "/jobs",
        files=[("files", ("outdoor_scene.mp4", vid_bytes, "video/mp4"))],
        data={
            "settings": json.dumps(
                {
                    "mode": "hybrid",
                    "frame_color": "black",
                    "aspect_ratio": "9:16",
                    "output_size": "1080p",
                    "video_quality": "preview",
                    "product_scale": 0.72,
                    "shadow_strength": 0.50,
                    "background_config": {
                        "mode": "manual",
                        "manual_bg_color_1": "#ECEFF3",
                        "manual_bg_color_2": "#ECEFF3",
                        "uniform_box": True,
                        "video_display_mode": "key_black_bg",
                    },
                }
            )
        },
    )
    assert res.status_code == 201, res.text
    jid = res.json()["id"]
    deadline = time.monotonic() + 30.0
    done = None
    while time.monotonic() < deadline:
        done = client.get(f"/jobs/{jid}").json()
        if done["status"] in ("completed", "partial_failed", "failed"):
            break
        time.sleep(0.1)
    assert done is not None and done["status"] == "completed", done
    item = done["items"][0]
    assert item["enclosure_url"] is None  # Baked 3D cutout MP4 directly in SpaceFrame box
    png_resp = client.get(f"/jobs/{jid}/items/{item['id']}/preview?kind=png")
    assert png_resp.status_code == 200
    out_im = np.array(Image.open(io.BytesIO(png_resp.content)).convert("RGB"))
    # Chamber wall around subject must show neutral #ECEFF3 SpaceFrame box, NOT green background
    wall_px = out_im[int(out_im.shape[0] * 0.22), int(out_im.shape[1] * 0.30)]
    assert abs(int(wall_px[0]) - int(wall_px[1])) < 18 and int(wall_px[0]) > 160
    # Center preserves coral-red 3D product cutout inside chamber
    center_px = out_im[out_im.shape[0] // 2, out_im.shape[1] // 2]
    assert int(center_px[0]) > int(center_px[1]) + 50


def test_transparent_video_retains_detached_and_translucent_effects(tmp_path):
    import subprocess

    from app.pipeline.video_keyer import _encode_transparent_video
    from app.pipeline.video_matte import recover_video_effects

    background = np.empty((64, 96, 3), dtype=np.uint8)
    background[:] = (110, 80, 55)
    background[15:55, 36:60] = (35, 20, 10)
    mask = np.zeros(background.shape[:2], dtype=np.float32)
    mask[15:55, 36:60] = 255
    with_effects = background.copy()
    with_effects[20:26, 12:18] = (220, 185, 145)
    with_effects[33:38, 78:83] = (38, 24, 12)
    with_effects[42:52, 12:24] = (143, 125, 103)
    frames = [background] * 4 + [with_effects]
    keyed = recover_video_effects(frames, [mask] * len(frames), list(range(len(frames))))

    alpha = np.asarray(keyed[-1].getchannel("A"))
    assert alpha[5, 5] == 0
    assert alpha[30, 48] == 255
    assert alpha[22, 14] > 75
    assert alpha[35, 80] > 75
    assert 12 < alpha[46, 17] < 180
    assert np.asarray(keyed[0].getchannel("A"))[46, 17] == 0

    webm = tmp_path / "cutout.webm"
    webm.write_bytes(_encode_transparent_video(keyed, fps=24))
    decoded = subprocess.check_output([
        "ffmpeg", "-v", "error", "-c:v", "libvpx-vp9", "-i", str(webm),
        "-vf", "alphaextract", "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ])
    exported_alpha = np.frombuffer(decoded, dtype=np.uint8).reshape(len(frames), *alpha.shape)[-1]
    assert exported_alpha[5, 5] < 10
    assert exported_alpha[30, 48] > 245
    assert exported_alpha[22, 14] > 65
    assert 8 < exported_alpha[46, 17] < 190


def test_solid_particle_keeps_shadow_and_highlight_pixels_in_lossless_export(tmp_path):
    import subprocess

    import cv2

    from app.pipeline.video_keyer import _encode_transparent_video
    from app.pipeline.video_matte import recover_video_effects

    background = np.full((120, 160, 3), (105, 87, 65), dtype=np.uint8)
    subject = np.zeros(background.shape[:2], dtype=np.float32)
    subject[30:95, 48:89] = 255
    background[subject > 0] = (20, 28, 38)
    bean = np.zeros_like(subject, dtype=np.uint8)
    cv2.ellipse(bean, (122, 61), (11, 15), 24, 0, 360, 1, thickness=-1)
    frame = background.copy()
    frame[bean > 0] = (32, 18, 14)
    frame[(bean > 0) & (np.indices(bean.shape)[1] >= 122)] = (230, 162, 95)
    interior = cv2.erode(bean, np.ones((5, 5), dtype=np.uint8)) > 0
    frames = [background] * 4 + [frame]
    keyed = recover_video_effects(frames, [subject] * 5, list(range(5)))
    matte = np.asarray(keyed[-1])
    assert np.all(matte[interior, 3] == 255)
    np.testing.assert_array_equal(matte[interior, :3], frame[interior])
    np.testing.assert_array_equal(matte[subject > 0, :3], frame[subject > 0])
    assert matte[12, 100, 3] == 0

    mov = tmp_path / "lossless.mov"
    mov.write_bytes(_encode_transparent_video(keyed, fps=24, lossless_rgb=True))
    rgba = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(mov), "-f", "rawvideo", "-pix_fmt", "rgba", "-",
    ])
    assert rgba == b"".join(image.tobytes() for image in keyed)


def test_black_video_background_leaves_dark_product_pixels_opaque():
    from app.pipeline.video_matte import recover_video_effects

    pixels = np.zeros((80, 100, 3), dtype=np.uint8)
    pixels[15:65, 33:68] = (42, 31, 23)
    pixels[23:56, 33:45] = (1, 1, 1)
    pixels[26:36, 12:24] = (42, 38, 35)
    mask = np.zeros(pixels.shape[:2], dtype=np.float32)
    mask[15:65, 33:68] = 255
    [cutout] = recover_video_effects([pixels], [mask], [0], black_background=np.zeros(3))
    rgba = np.asarray(cutout)

    assert rgba[50, 20, 3] == 0
    assert tuple(rgba[40, 34]) == (1, 1, 1, 255)
    assert 12 < rgba[30, 16, 3] < 120


def test_video_tracking_repairs_a_missing_product_base():
    import cv2

    from app.pipeline.video_matte import repair_subject_keyframes

    subject = np.zeros((100, 100), dtype=np.float32)
    subject[18:82, 35:65] = 255
    cropped = subject.copy()
    cropped[63:, :] = 0
    masks = {i: subject.copy() if i != 2 else cropped for i in range(5)}
    gray = (subject / 2).astype(np.uint8)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    repair_subject_keyframes(masks, [gray] * 5, flow)

    assert masks[2][75, 50] >= 240
    assert masks[2][65, 68] == 0


def test_auto_ad_keeps_shot_edges_and_skips_segmentation(tmp_path, monkeypatch):
    import cv2

    import app.pipeline.video_keyer as keyer
    from app.pipeline.video_core import decode_video_frame_rgb
    from app.pipeline.video_matte import video_shot_boundaries
    from app.schemas.job import RenderSettings

    def reject_segmentation(*args, **kwargs):
        raise AssertionError("Finished ads must use the direct compositor")

    monkeypatch.setattr(keyer, "get_rembg_session", reject_segmentation)
    frames = []
    clip = tmp_path / "two_shots.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 240))
    assert writer.isOpened()
    for color in ((190, 50, 20), (25, 180, 40)):
        frame = np.full((240, 160, 3), color, dtype=np.uint8)
        frame[185:, :35] = (240, 240, 240)
        for _ in range(10):
            writer.write(frame)
            frames.append(frame)
    writer.release()
    assert video_shot_boundaries(frames) == [0, 10, 20]
    _, plan, _, _, result, _ = keyer.export_video_with_enclosure(
        clip.read_bytes(),
        RenderSettings(video_quality="preview", background_config={"video_display_mode": "auto_ad"}),
    )
    output = tmp_path / "output.mp4"
    output.write_bytes(result.master_bytes)
    first = decode_video_frame_rgb(output, 0)
    assert result.master_probe.duration_s == 2.0
    last = decode_video_frame_rgb(output, result.spec.total_frames - 1)
    center_y, center_x = plan.y + plan.height // 2, plan.x + plan.width // 2
    assert first[center_y, center_x, 2] > 150
    assert last[center_y, center_x, 1] > 150
    # A marker near the lower-left source edge must still be visible in both shots.
    edge_y, edge_x = plan.y + plan.height * 9 // 10, plan.x + plan.width // 10
    assert first[edge_y, edge_x].min() > 210
    assert last[edge_y, edge_x].min() > 210


def test_default_screen_playback_preserves_full_clip_and_audio(tmp_path, monkeypatch):
    import shutil
    import subprocess

    import pytest

    import app.pipeline.video_keyer as keyer
    from app.pipeline.video_core import decode_video_frame_rgb
    from app.schemas.job import RenderSettings

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe are required")

    def reject_segmentation(*args, **kwargs):
        raise AssertionError("Screen Playback must keep the uploaded artwork intact")

    monkeypatch.setattr(keyer, "get_rembg_session", reject_segmentation)
    source = tmp_path / "landscape.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=320x180:r=5:d=31",
            "-f", "lavfi", "-i", "color=black:s=320x180:r=5:d=1",
            "-f", "lavfi", "-i", "color=blue:s=320x180:r=5:d=1",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=33",
            "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0,"
            "drawbox=x=0:y=0:w=48:h=40:c=white:t=fill[v]",
            "-map", "[v]", "-map", "3:a", "-c:v", "libx264", "-c:a", "aac", str(source),
        ],
        check=True,
    )
    _, plan, _, _, result, _ = keyer.export_video_with_enclosure(
        source.read_bytes(), RenderSettings(
            video_quality="preview", background_config={"video_box_style": "suspended"},
        ),
    )
    assert result.spec.fps == 5
    assert result.master_probe.duration_s == 33
    assert result.alpha_webm_bytes is None
    assert abs(plan.width / plan.height - 16 / 9) < 0.02
    assert plan.width > result.spec.width * 0.66
    wall_x = round(result.spec.width * 0.055)
    wall_y = round(result.spec.height * 0.055)
    assert plan.x > wall_x
    assert result.spec.width - plan.x - plan.width > wall_x
    assert plan.y > wall_y
    assert result.spec.height - plan.y - plan.height > wall_y
    output = tmp_path / "screen.mp4"
    output.write_bytes(result.master_bytes)
    first = decode_video_frame_rgb(output)
    black = decode_video_frame_rgb(output, 31 * 5)
    last = decode_video_frame_rgb(output, result.spec.total_frames - 1)
    cy, cx = plan.y + plan.height // 2, plan.x + plan.width // 2
    assert first[cy, cx, 0] > 230
    assert black[cy, cx].max() < 10
    assert last[cy, cx, 2] > 230
    assert first[plan.y + 10, plan.x + 14].min() > 145
    assert last[plan.y + 10, plan.x + 14].min() > 145
    assert first[plan.y + 10, plan.x - 4, 1] < 125
    assert last[plan.y + 10, plan.x - 4, 1] < 125
    gap_y = plan.y + plan.height
    # The cast shadow darkens the rear wall just below the bright artwork.
    assert first[gap_y + 8, cx, 0] + 20 < first[gap_y - 6, cx, 0]
    # The mid-clip black shot must still show the four lighted wall faces.
    walls = (
        black[cy, wall_x:plan.x, 1],
        black[cy, plan.x + plan.width:result.spec.width - wall_x, 1],
        black[wall_y:plan.y, cx, 1],
        black[plan.y + plan.height:result.spec.height - wall_y, cx, 1],
    )
    assert all(int(wall.max()) - int(wall.min()) > 18 for wall in walls)
    audio_codec = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name", "-of", "csv=p=0", str(output)],
        text=True,
    )
    assert audio_codec.strip() == "aac"


def test_screen_recess_lights_all_four_walls():
    from app.pipeline.video_preserved import _screen_recess_shade

    shade = _screen_recess_shade(480, 854, 0.55)
    for level in (0, 110, 245):
        flat = Image.new("RGBA", shade.size, (level, level, level, 255))
        picture = np.asarray(Image.alpha_composite(flat, shade))[..., 1]
        assert picture[427, 240] == level
        # Check the rendered contrast perpendicular to each of the four seams.
        edges = (picture[427, :54], picture[427, 420:], picture[:130, 240], picture[712:, 240])
        if level == 0:
            assert all(edge.max() >= 35 for edge in edges)
        else:
            assert all(int(edge.max()) - int(edge.min()) >= 30 for edge in edges)


def test_full_box_playback_keeps_a_wide_picture_across_color_changes(tmp_path):
    import shutil
    import subprocess

    import pytest

    from app.pipeline.video_core import decode_video_frame_rgb
    from app.pipeline.video_keyer import export_video_with_enclosure

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe are required")

    source = tmp_path / "color_changes.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=144x256:r=10:d=1",
            "-f", "lavfi", "-i", "color=blue:s=144x256:r=10:d=1",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[out]",
            "-map", "[out]", "-c:v", "libx264", str(source),
        ],
        check=True,
    )
    _, plan, _, _, result, _ = export_video_with_enclosure(
        source.read_bytes(), RenderSettings(video_quality="preview"),
    )
    assert plan.width > result.spec.width * 0.88
    assert result.master_probe.nb_frames == 20
    output = tmp_path / "full-box.mp4"
    output.write_bytes(result.master_bytes)
    for index, channel in ((0, 0), (19, 2)):
        frame = decode_video_frame_rgb(output, index)[plan.y:plan.y + plan.height, plan.x:plan.x + plan.width]
        h, w = frame.shape[:2]
        assert frame[h // 2, w // 2, channel] > 220
        luma = np.asarray(Image.fromarray(frame).convert("L"))
        walls = (
            luma[h // 2, :w // 8],
            luma[h // 2, -w // 8:],
            luma[:h // 6, w // 2],
            luma[-h // 6:, w // 2],
        )
        assert all(np.ptp(wall) > 14 for wall in walls)


def test_screen_recess_shades_a_pale_backdrop_behind_edge_artwork(tmp_path):
    import shutil
    import subprocess

    import pytest

    from app.pipeline.video_core import decode_video_frame_rgb
    from app.pipeline.video_keyer import export_video_with_enclosure
    from app.schemas.job import RenderSettings

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe are required")

    source = tmp_path / "pale_ad.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=0xffedac:s=144x256:r=10:d=1",
            "-vf", "drawbox=x=0:y=112:w=30:h=32:c=magenta:t=fill",
            "-c:v", "libx264", str(source),
        ],
        check=True,
    )
    settings = RenderSettings(aspect_ratio="9:16", video_quality="preview")
    _, plan, _, _, result, _ = export_video_with_enclosure(source.read_bytes(), settings)
    output = tmp_path / "recessed_ad.mp4"
    output.write_bytes(result.master_bytes)
    frame = decode_video_frame_rgb(output)
    edge_x = plan.x + round(plan.width * 0.035)
    center_x = plan.x + plan.width // 2
    marker_y = plan.y + plan.height // 2
    backdrop_y = plan.y + plan.height // 3
    assert frame[marker_y, edge_x, 0] > 224
    assert frame[marker_y, edge_x, 2] > 224
    assert int(frame[backdrop_y, center_x, 1]) - int(frame[backdrop_y, edge_x, 1]) > 18

    from app.templates.generator import _spatial_portrait_geometry

    spatial_settings = RenderSettings(
        frame_color="natural_wood",
        video_quality="preview",
        background_config={"image_display_profile": "spatial_portrait", "video_box_style": "suspended"},
    )
    _, spatial_plan, _, _, spatial_result, _ = export_video_with_enclosure(source.read_bytes(), spatial_settings)
    geometry = _spatial_portrait_geometry(1080, 1920)
    scale = spatial_result.spec.width / geometry.width
    x0, y0, x1, y1 = geometry.back_box
    assert spatial_plan.x >= round(x0 * scale) - 2
    assert spatial_plan.y >= round(y0 * scale) - 2
    assert spatial_plan.x + spatial_plan.width <= round(x1 * scale) + 2
    assert spatial_plan.y + spatial_plan.height <= round(y1 * scale) + 2
    assert spatial_result.master_probe.nb_frames == result.master_probe.nb_frames


def test_recessed_screen_places_an_isolated_subject_in_front_of_the_floor(tmp_path):
    import shutil
    import subprocess

    import pytest

    from app.pipeline.video_core import decode_video_frame_rgb
    from app.pipeline.video_keyer import export_video_with_enclosure
    from app.schemas.job import RenderSettings

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe are required")

    source = tmp_path / "isolated.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=144x256:r=10:d=1",
            "-vf", "drawbox=x=44:y=47:w=56:h=190:c=blue:t=fill",
            "-c:v", "libx264", str(source),
        ],
        check=True,
    )
    settings = RenderSettings(aspect_ratio="9:16", video_quality="preview")
    _, plan, _, _, result, _ = export_video_with_enclosure(source.read_bytes(), settings)
    assert result.master_probe.nb_frames == 10
    output = tmp_path / "recessed.mp4"
    output.write_bytes(result.master_bytes)
    frame = decode_video_frame_rgb(output)
    center = frame[plan.shadow_cy - 18, plan.shadow_cx].astype(int)
    assert center[2] - center[0] > 100
    assert frame[plan.shadow_cy + 12, plan.shadow_cx].max() > 17


def test_replace_black_uses_selected_color_and_keeps_dark_subject_details(tmp_path, monkeypatch):
    import shutil
    import subprocess

    import pytest

    import app.pipeline.video_keyer as keyer
    from app.pipeline.video_core import decode_video_frame_rgb
    from app.schemas.job import RenderSettings

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe are required")

    def reject_segmentation(*args, **kwargs):
        raise AssertionError("A plain black backdrop should use the dedicated key")

    monkeypatch.setattr(keyer, "get_rembg_session", reject_segmentation)
    source = tmp_path / "black_backdrop.mp4"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=0x131818:s=144x240:r=10:d=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-vf", "drawbox=x=44:y=78:w=56:h=84:c=red:t=fill,drawbox=x=61:y=108:w=22:h=24:c=black:t=fill",
            "-c:v", "libx264", "-c:a", "aac", str(source),
        ],
        check=True,
    )
    _, plan, _, _, result, _ = keyer.export_video_with_enclosure(
        source.read_bytes(),
        RenderSettings(
            video_quality="preview",
            background_config={"video_display_mode": "replace_black", "black_background_color": "#297863"},
        ),
    )
    output = tmp_path / "colored.mp4"
    output.write_bytes(result.master_bytes)
    frame = decode_video_frame_rgb(output)
    red = (frame[..., 0] > 150) & (frame[..., 1] < 60) & (frame[..., 2] < 60)
    ys, xs = np.where(red)
    assert xs.size
    cy, cx = (int(ys.min()) + int(ys.max())) // 2, (int(xs.min()) + int(xs.max())) // 2
    assert frame[cy, cx].max() < 45
    backdrop = frame[cy, 38].astype(int)
    assert backdrop[1] > backdrop[0] + 35 and backdrop[1] > 65
    assert result.master_probe.duration_s == 2
    assert result.master_probe.nb_frames == 20
    audio = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name", "-of", "csv=p=0", str(output)],
        text=True,
    )
    assert audio.strip() == "aac"


def test_box_shadow_tracks_the_product_instead_of_detached_effects():
    from app.pipeline.video_keyer import _shadow_subject_bounds

    alpha = np.zeros((160, 100), dtype=np.uint8)
    alpha[35:100, 25:65] = 255
    alpha[145:150, 10:90] = 255
    alpha[100:135, 65:95] = 140

    assert _shadow_subject_bounds(alpha) == (44.5, 40.0, 100.0)


def test_subject_motion_anchors_tall_subjects_and_keeps_approach_inside_opening():
    from PIL import ImageDraw

    from app.pipeline.video_subject_framing import SubjectMotion

    def cutout(bounds):
        frame = Image.new("RGBA", (240, 240))
        ImageDraw.Draw(frame).rectangle(bounds, fill="white")
        return frame

    opening = (20, 20, 580, 940)
    standing = [cutout((80, 26, 157, 224)), cutout((91, 22, 173, 232))]
    walk = SubjectMotion.from_samples(standing, opening, 760, 920, (240, 240), 0.72)
    assert walk.grounded
    for time, subject in enumerate(standing):
        plan, region, present = walk.place(subject, time)
        assert present
        contact_y = plan.y + region.getchannel("A").getbbox()[3]
        assert 760 < contact_y < 920
        assert abs(plan.shadow_cy - contact_y) < 18
        assert plan.y >= opening[1]

    nearing = [cutout((91, 26, 145, 224)), cutout((60, 22, 171, 232))]
    walk = SubjectMotion.from_samples(nearing, opening, 760, 920, (240, 240), 0.72)
    assert walk.grounded
    assert walk.place(nearing[1], 1)[0].shadow_cy > walk.place(nearing[0], 0)[0].shadow_cy + 40

    approach = [cutout((90, 100, 150, 150)), cutout((55, 70, 190, 170)), cutout((0, 0, 239, 239))]
    floating = SubjectMotion.from_samples(approach, opening, 760, 920, (240, 240), 0.72)
    assert not floating.grounded
    _, first, _ = floating.place(approach[0], 0)
    left, _, right, _ = first.getchannel("A").getbbox()
    assert right - left >= 0.45 * (opening[2] - opening[0])
    plan, last, _ = floating.place(approach[-1], 1)
    assert (plan.x, plan.y, plan.x + last.width, plan.y + last.height) == opening


