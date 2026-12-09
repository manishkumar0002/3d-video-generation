"""Unit and API tests for Feature 2: 360-degree Auto-Rotating Product (Turntable + Quick 3D Beta)."""

import io
import json
import math
import shutil
import time
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.pipeline.glb_renderer import build_depth_bilateral_glb, render_glb_turntable_frames
from app.pipeline.rotate_export import export_rotate360_bundle
from app.pipeline.turntable import (
    align_and_normalize_cutouts,
    detect_loop_closure,
    process_turntable_sequence,
)
from app.providers.rotator import QUICK_3D_BETA_WARNING, Quick3DRotatorProvider
from app.schemas.campaign import VideoWallConfig
from app.schemas.rotate import RotateConfig
from tests.conftest import make_synthetic_product_png


def _make_turntable_sequence(num_unique: int = 12, extra_repeat: int = 4) -> list[Image.Image]:
    """Generate a synthetic rotating product sequence that closes a full 360 loop at `num_unique`."""
    frames: list[Image.Image] = []
    for i in range(num_unique + extra_repeat):
        angle = 2.0 * math.pi * ((i % num_unique) / float(num_unique))
        img = Image.new("RGBA", (320, 420), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        # Body width varies smoothly with cos(angle) while logo stripe orbits horizontally
        half_w = int(round(55 + 20 * abs(math.cos(angle))))
        cx = 160 + int(round(4 * math.sin(angle)))  # slight turntable wobble to test alignment
        d.rounded_rectangle((cx - half_w, 60, cx + half_w, 360), radius=18, fill=(24, 92, 210, 255))
        stripe_x = cx + int(round(math.sin(angle) * (half_w * 0.55)))
        d.rectangle((stripe_x - 16, 170, stripe_x + 16, 240), fill=(255, 145, 0, 255))
        frames.append(img)
    return frames


def test_turntable_temporal_cutout_alignment_and_loop_closure():
    seq = _make_turntable_sequence(num_unique=12, extra_repeat=4)
    res = process_turntable_sequence(seq)

    # Loop closure must trim close to frame 12 where 360° wraps back to frame 0
    assert 10 <= res.loop_closed_at_index <= 13
    assert len(res.cutout_frames) == res.loop_closed_at_index

    # All aligned frames must share exact unified dimensions
    sizes = {f.size for f in res.cutout_frames}
    assert len(sizes) == 1

    # Centroids stay horizontally centered across frames
    centroids = []
    for f in res.cutout_frames:
        arr = np.array(f)
        _, xs = np.where(arr[..., 3] >= 128)
        centroids.append(float(np.mean(xs)))
    assert max(centroids) - min(centroids) < 6.0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_turntable_export_mp4_webm_spritesheet_viewer_and_tiles():
    seq = _make_turntable_sequence(num_unique=12, extra_repeat=0)
    aligned = align_and_normalize_cutouts(seq)
    cfg = RotateConfig(
        source="turntable",
        duration_s=3.0,
        fps=15,
        direction="cw",
        aspect_ratio="16:9",
        export_webm=True,
        export_spritesheet=True,
        export_html_viewer=True,
        video_wall=VideoWallConfig(rows=2, cols=2, screen_width=640, screen_height=360, bezel_gap_px=12),
    )
    bundle = export_rotate360_bundle(aligned, cfg)

    assert b"ftyp" in bundle.mp4_bytes[:64]
    assert set(bundle.tile_mp4s.keys()) == {"tile_r1_c1", "tile_r1_c2", "tile_r2_c1", "tile_r2_c2"}
    for t_mp4 in bundle.tile_mp4s.values():
        assert b"ftyp" in t_mp4[:64]

    assert bundle.webm_bytes is not None and bundle.webm_bytes[:4] == b"\x1a\x45\xdf\xa3"
    assert bundle.spritesheet_png is not None and bundle.spritesheet_json is not None
    assert bundle.viewer_html is not None and b"Auto-Rotate" in bundle.viewer_html
    assert bundle.palette.bg_color_1 != "#FFFFFF"


def test_quick_3d_glb_creation_turntable_render_and_front_ssim(temp_workspace):
    raw = make_synthetic_product_png(size=(300, 420), transparent_bg=True, body_color=(210, 40, 55))
    with Image.open(io.BytesIO(raw)) as im:
        cutout = im.convert("RGBA")

    glb = build_depth_bilateral_glb(cutout)
    assert glb[:4] == b"glTF"

    frames = render_glb_turntable_frames(glb, num_frames=8, frame_size=256, direction="cw")
    assert len(frames) == 8
    assert frames[0].size == (256, 256)

    from app.core.config import get_settings

    provider = Quick3DRotatorProvider()
    out = provider.build_rotation_frames(
        input_blobs=[(raw, "bottle.png")],
        direction="cw",
        app_settings=get_settings(),
        storage=temp_workspace["storage"],
    )
    assert out.warning_message == QUICK_3D_BETA_WARNING
    assert out.front_ssim_score is not None and 0.0 <= out.front_ssim_score <= 1.0
    assert out.glb_bytes is not None and out.glb_bytes[:4] == b"glTF"


def test_api_analyze_color_and_rotate360_endpoints(client: TestClient):
    blue_png = make_synthetic_product_png(size=(300, 420), transparent_bg=True, body_color=(20, 85, 220))

    # 1. POST /analyze/color
    res_col = client.post(
        "/analyze/color",
        files=[("file", ("blue_watch.png", blue_png, "image/png"))],
        data={"category": "watch"},
    )
    assert res_col.status_code == 200
    payload = res_col.json()
    assert payload["analysis"]["is_neutral"] is False
    assert len(payload["suggestions"]) == 4
    for s in payload["suggestions"]:
        assert s["contrast_delta_e"] >= 25.0
        assert s["text_contrast_ratio"] >= 4.5

    # 2. POST /jobs with mode=rotate360 (single_3d beta)
    r_3d = client.post(
        "/jobs",
        files=[("files", ("watch.png", blue_png, "image/png"))],
        data={
            "mode": "rotate360",
            "rotate_config": json.dumps(
                {
                    "source": "single_3d",
                    "duration_s": 3.0,
                    "fps": 15,
                    "direction": "ccw",
                    "export_webm": False,
                    "export_spritesheet": True,
                    "export_html_viewer": True,
                }
            ),
        },
    )
    assert r_3d.status_code == 201
    jid = r_3d.json()["id"]

    deadline = time.monotonic() + 20.0
    done = None
    while time.monotonic() < deadline:
        done = client.get(f"/jobs/{jid}").json()
        if done["status"] in ("completed", "partial_failed", "failed"):
            break
        time.sleep(0.1)
    assert done is not None and done["status"] == "completed", done
    item = done["items"][0]
    assert item["rotate_warning"] == QUICK_3D_BETA_WARNING
    assert item["ssim_score"] is not None
    assert item["glb_url"] is not None
    assert item["viewer_url"] is not None
    assert item["spritesheet_url"] is not None

    # Verify viewer, glb, and ZIP downloads
    assert client.get(f"/jobs/{jid}/download?format=glb&item_id={item['id']}").content[:4] == b"glTF"
    assert b"Auto-Rotate" in client.get(f"/jobs/{jid}/download?format=viewer&item_id={item['id']}").content
    zip_bytes = client.get(f"/jobs/{jid}/download?format=zip").content
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        assert any(n.endswith("_viewer.html") for n in names)
        assert any(n.endswith("_model.glb") for n in names)
        assert any(n.endswith("_spritesheet.png") for n in names)
