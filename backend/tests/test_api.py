"""Integration tests for FastAPI endpoints, validation, batch execution, ZIP export, and rate limits."""

import io
import json
import time
import zipfile

from fastapi.testclient import TestClient
from PIL import Image

from app.api.deps import rate_limiter
from tests.conftest import make_synthetic_product_png


def _poll_until_done(client: TestClient, job_id: str, timeout_s: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = client.get(f"/jobs/{job_id}")
        assert res.status_code == 200
        data = res.json()
        if data["status"] in ("completed", "partial_failed", "failed"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not reach a terminal state within {timeout_s}s")


def test_health_and_presets_crud(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"

    # Seeded presets exist
    presets = client.get("/presets").json()
    assert len(presets) >= 4
    system_preset = next(p for p in presets if p["is_system"])

    # Cannot delete system preset
    del_sys = client.delete(f"/presets/{system_preset['id']}")
    assert del_sys.status_code == 400

    # Create custom preset
    create_res = client.post(
        "/presets",
        json={
            "name": "Custom Beverage Gold",
            "description": "Portrait gold box",
            "settings": {
                "mode": "hybrid",
                "frame_color": "gold",
                "niche_wall_color": "#F4F5F7",
                "aspect_ratio": "9:16",
                "output_size": "1080p",
                "shadow_strength": 0.7,
                "product_scale": 0.6,
            },
        },
    )
    assert create_res.status_code == 201
    preset_id = create_res.json()["id"]

    # Duplicate name rejected
    dup_res = client.post(
        "/presets",
        json={
            "name": "Custom Beverage Gold",
            "settings": {"frame_color": "gold"},
        },
    )
    assert dup_res.status_code == 409

    # Delete custom preset succeeds
    assert client.delete(f"/presets/{preset_id}").status_code == 204


def test_upload_validation_rejects_bad_files(client: TestClient):
    # Spoofed text file pretending to be PNG
    res = client.post(
        "/jobs",
        files=[("files", ("../../evil.png", b"not-a-real-image", "image/png"))],
    )
    assert res.status_code == 415

    # Empty file rejected
    res_empty = client.post(
        "/jobs",
        files=[("files", ("empty.png", b"", "image/png"))],
    )
    assert res_empty.status_code == 400


def test_batch_job_hybrid_render_and_downloads(client: TestClient):
    img1 = make_synthetic_product_png(size=(320, 480), transparent_bg=True, body_color=(20, 80, 210))
    img2 = make_synthetic_product_png(size=(340, 460), transparent_bg=True, body_color=(210, 50, 40))

    settings = {
        "mode": "hybrid",
        "frame_color": "gold",
        "niche_wall_color": "#F4F5F7",
        "aspect_ratio": "1:1",
        "output_size": "1080p",
        "shadow_strength": 0.65,
        "product_scale": 0.60,
        "caption": "SUMMER DROP",
        "export_mp4": False,
    }

    res = client.post(
        "/jobs",
        files=[
            ("files", ("../../folder/can_one.png", img1, "image/png")),
            ("files", ("can_two.png", img2, "image/png")),
        ],
        data={"settings": json.dumps(settings)},
    )
    assert res.status_code == 201
    job = res.json()
    job_id = job["id"]

    # Filename sanitized (no path traversal)
    assert job["items"][0]["sanitized_filename"] == "can_one.png"

    # Poll until async worker finishes batch
    done = _poll_until_done(client, job_id)
    assert done["status"] == "completed"
    assert done["completed_items"] == 2
    assert done["failed_items"] == 0

    item_id = done["items"][0]["id"]
    assert done["items"][0]["ssim_score"] >= 0.99
    assert done["items"][0]["logo_integrity_warning"] is False

    # Download PNG
    png_dl = client.get(f"/jobs/{job_id}/download?format=png&item_id={item_id}")
    assert png_dl.status_code == 200
    with Image.open(io.BytesIO(png_dl.content)) as out_img:
        assert out_img.size == (1080, 1080)

    # Download JPG
    jpg_dl = client.get(f"/jobs/{job_id}/download?format=jpg&item_id={item_id}")
    assert jpg_dl.status_code == 200
    assert jpg_dl.headers["content-type"] == "image/jpeg"

    # Download ZIP
    zip_dl = client.get(f"/jobs/{job_id}/download?format=zip")
    assert zip_dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_dl.content)) as zf:
        names = zf.namelist()
        assert len(names) == 2
        assert all(name.endswith(".png") for name in names)


def test_ai_premium_missing_key_surfaces_clear_error_and_allows_retry(client: TestClient):
    img1 = make_synthetic_product_png(size=(300, 420), transparent_bg=True)
    res = client.post(
        "/jobs",
        files=[("files", ("product.png", img1, "image/png"))],
        data={"settings": json.dumps({"mode": "ai_premium", "ai_provider": "openai"})},
    )
    assert res.status_code == 201
    job_id = res.json()["id"]

    job = _poll_until_done(client, job_id)
    assert job["status"] == "failed"
    assert job["failed_items"] == 1
    assert "OPENAI_API_KEY" in (job["items"][0]["error_message"] or "")

    # Retry endpoint re-queues failed item cleanly
    retry_res = client.post(f"/jobs/{job_id}/retry")
    assert retry_res.status_code == 200
    retried = _poll_until_done(client, job_id)
    assert retried["items"][0]["attempts"] >= 2


def test_rate_limiter_enforces_429(client: TestClient):
    orig_max = rate_limiter.max_requests
    rate_limiter.max_requests = 2
    rate_limiter.reset()
    try:
        for idx in range(2):
            r = client.post(
                "/presets",
                json={"name": f"RateTest {idx}", "settings": {"frame_color": "gold"}},
            )
            assert r.status_code == 201
        r3 = client.post(
            "/presets",
            json={"name": "RateTest 2", "settings": {"frame_color": "gold"}},
        )
        assert r3.status_code == 429
    finally:
        rate_limiter.max_requests = orig_max
        rate_limiter.reset()


def test_campaign_api_themes_copy_mockup_and_2x2_zip_job(client: TestClient):
    # 1. GET /themes returns 10 shipped themes
    themes = client.get("/themes").json()
    assert len(themes) == 10
    assert any(t["id"] == "red-perfume" for t in themes)

    # 2. POST /themes duplicates/edits custom theme
    custom_theme = client.post(
        "/themes",
        json={
            "name": "Red Perfume Noir",
            "gradient_colors": ["#100205", "#4A0716"],
            "accent_color": "#FF3B6B",
            "effect_type": "silk_smoke",
            "default_layout": "text_left_product_right",
        },
    )
    assert custom_theme.status_code == 201
    assert custom_theme.json()["is_system"] is False

    # 3. POST /themes/suggest ranks themes from uploaded product
    img_red = make_synthetic_product_png(size=(300, 420), transparent_bg=True, body_color=(215, 25, 45))
    suggest_res = client.post(
        "/themes/suggest",
        files=[("file", ("perfume.png", img_red, "image/png"))],
    )
    assert suggest_res.status_code == 200
    assert len(suggest_res.json()["suggestions"]) == 11

    # 4. POST /copy/suggest returns 3 copy options without needing ANTHROPIC_API_KEY
    copy_res = client.post(
        "/copy/suggest",
        json={
            "product_name": "Velvet Noir",
            "category": "Perfume",
            "tone": "luxury",
            "language": "English",
        },
    )
    assert copy_res.status_code == 200
    assert len(copy_res.json()["options"]) == 3
    for opt in copy_res.json()["options"]:
        assert len(opt["headline"]) <= 45
        assert len(opt["subtext"]) <= 95
        assert len(opt["cta_tag"]) <= 26

    # 5. POST /jobs with mode=campaign + Red-Perfume + 2x2 video wall + lobby mockup
    campaign_cfg = {
        "theme_id": "red-perfume",
        "headline": "VELVET NOIR",
        "subtext": "Signature Eau de Parfum",
        "cta_tag": "NEW COLLECTION",
        "video_wall": {
            "rows": 2,
            "cols": 2,
            "screen_width": 640,
            "screen_height": 360,
            "bezel_gap_px": 12,
            "include_bezel_preview": True,
        },
        "export_mockup": True,
        "mockup_scene": "luxury_mall_atrium",
    }
    job_res = client.post(
        "/jobs",
        files=[("files", ("velvet_perfume.png", img_red, "image/png"))],
        data={"mode": "campaign", "campaign_config": json.dumps(campaign_cfg)},
    )
    assert job_res.status_code == 201
    job_id = job_res.json()["id"]

    done = _poll_until_done(client, job_id)
    assert done["status"] == "completed"
    item = done["items"][0]
    assert len(item["tiles"]) == 4
    assert item["bezel_preview_url"] is not None
    assert item["mockup_url"] is not None

    # Download single tile, mockup, and complete ZIP
    tile_dl = client.get(f"/jobs/{job_id}/download?format=tile_png&item_id={item['id']}&tile=tile_r1_c1")
    assert tile_dl.status_code == 200
    with Image.open(io.BytesIO(tile_dl.content)) as t_img:
        assert t_img.size == (640, 360)

    mockup_dl = client.get(f"/jobs/{job_id}/download?format=mockup&item_id={item['id']}")
    assert mockup_dl.status_code == 200

    zip_dl = client.get(f"/jobs/{job_id}/download?format=zip")
    assert zip_dl.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_dl.content)) as zf:
        names = zf.namelist()
        assert any(n.endswith(".png") and "tiles" not in n and "mockup" not in n for n in names)
        assert sum(1 for n in names if "_tiles/tile_r" in n) == 4
        assert any("bezel_preview.png" in n for n in names)
        assert any("mockup_preview.png" in n for n in names)

    # 6. Standalone POST /mockup endpoint
    standalone_mockup = client.post(
        "/mockup",
        data={
            "job_id": job_id,
            "item_id": item["id"],
            "scene": "modern_corporate_lobby",
            "rows": 2,
            "cols": 2,
        },
    )
    assert standalone_mockup.status_code == 200
    assert standalone_mockup.headers["content-type"] == "image/png"

