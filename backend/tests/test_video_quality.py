"""Comprehensive unit & integration tests for video quality, ffprobe validation, and reliability."""

from __future__ import annotations

import io
import math
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.core.config import get_settings
from app.pipeline.campaign import compute_campaign_plan, render_campaign_creative
from app.pipeline.campaign_video import export_campaign_mp4s_detailed
from app.pipeline.compositor import composite_product_into_spaceframe
from app.pipeline.cutout import extract_product_cutout
from app.pipeline.effects import render_gradient_vignette_noise
from app.pipeline.palette import select_palette_for_product, render_product_aware_backdrop
from app.pipeline.video import export_floating_mp4_detailed
from app.pipeline.video_core import (
    compute_full_frame_ssim,
    decode_video_frame_rgb,
    estimate_video_metrics,
    make_even_dim,
    resolve_encode_spec,
    stream_encode_video_and_tiles,
    validate_mp4_with_ffprobe,
    verify_tile_mp4s_reassemble,
)
from app.schemas.campaign import CampaignConfig, VideoWallConfig
from app.schemas.job import RenderSettings
from app.services.theme_service import load_system_themes
from tests.conftest import make_synthetic_product_png


def test_even_dimension_enforcement_and_quality_presets():
    assert make_even_dim(1081) == 1080
    assert make_even_dim(13) == 16

    prev = resolve_encode_spec(3840, 2160, quality="preview", fps=30, duration_s=8.0)
    assert (prev.width, prev.height) == (1280, 720)
    assert prev.crf == 24 and prev.preset == "fast" and prev.profile == "high"

    std = resolve_encode_spec(1921, 1081, quality="standard", fps=30, duration_s=8.0)
    assert (std.width, std.height) == (1920, 1080)
    assert std.crf == 18 and std.preset == "medium" and std.level == "4.2"

    high_4k = resolve_encode_spec(3840, 2160, quality="high", fps=60, duration_s=8.0)
    assert (high_4k.width, high_4k.height) == (3840, 2160)
    assert high_4k.crf == 16 and high_4k.preset == "slow" and high_4k.level == "5.1"

    compat = resolve_encode_spec(1920, 1080, quality="high", fps=60, duration_s=8.0, compatibility_mode=True)
    assert compat.profile == "main" and compat.level == "4.0" and compat.fps == 30

    est = estimate_video_metrics(1920, 1080, quality="high", duration_s=10.0, fps=30)
    assert est["estimated_size_mb"] > 0 and est["estimated_render_s"] > 0


def test_gradient_dithering_prevents_heavy_banding():
    # Dark narrow gradient range (typical source of 8-bit & yuv420p contour staircases)
    bg = render_gradient_vignette_noise(width=640, height=360, gradient_colors=["#141A26", "#0A0E14"], seed=42)
    row = bg[180, :, 0].astype(np.int16)
    # TPDF dither breaks multi-pixel flat staircases cleanly: check non-zero local variation
    diffs = np.abs(np.diff(row))
    assert np.mean(diffs > 0) > 0.45
    assert int(diffs.max()) <= 8

    # Product-aware dark backdrop also remains smooth and non-banded
    with Image.open(io.BytesIO(make_synthetic_product_png(size=(240, 320), transparent_bg=True))) as im:
        cutout = im.convert("RGBA")
    _, pal, _ = select_palette_for_product(cutout)
    pal_bg = render_product_aware_backdrop(640, 360, pal, effect_type="none")
    pal_diffs = np.abs(np.diff(pal_bg[180, :, 0].astype(np.int16)))
    assert np.mean(pal_diffs > 0) > 0.35


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe missing")
def test_ffprobe_validation_catches_missing_empty_and_mismatch(tmp_path: Path):
    missing = tmp_path / "does_not_exist.mp4"
    with pytest.raises(RuntimeError, match="missing"):
        validate_mp4_with_ffprobe(missing, 640, 360, 15, 1.0)

    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    with pytest.raises(RuntimeError, match="empty"):
        validate_mp4_with_ffprobe(empty, 640, 360, 15, 1.0)

    # Encode a valid 640x360 clip then assert resolution / duration mismatch triggers failure
    spec = resolve_encode_spec(640, 360, quality="standard", fps=15, duration_s=1.0)
    bg = np.full((360, 640, 3), 40, dtype=np.uint8)
    enc = stream_encode_video_and_tiles(spec, lambda: (bg.copy() for _ in range(spec.total_frames)), verify_ssim_threshold=0.95)
    valid_mp4 = tmp_path / "valid.mp4"
    valid_mp4.write_bytes(enc.master_bytes)

    with pytest.raises(RuntimeError, match="resolution mismatch"):
        validate_mp4_with_ffprobe(valid_mp4, 1280, 720, 15, 1.0)
    with pytest.raises(RuntimeError, match="Duration mismatch"):
        validate_mp4_with_ffprobe(valid_mp4, 640, 360, 15, 3.0)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg missing")
def test_failure_path_missing_or_crashing_ffmpeg():
    spec = resolve_encode_spec(320, 240, quality="preview", fps=10, duration_s=0.5)
    bg = np.full((240, 320, 3), 50, dtype=np.uint8)

    with patch("app.pipeline.video_core.shutil.which", return_value=None):
        with pytest.raises(RuntimeError, match="ffmpeg binary is not installed"):
            stream_encode_video_and_tiles(spec, lambda: (bg.copy() for _ in range(spec.total_frames)))

    # Crashing executable (e.g. /usr/bin/false -> exit code 1) or missing binary cleanly raises RuntimeError
    failing_bin = shutil.which("false") or "nonexistent-ffmpeg-binary"
    with patch("app.pipeline.video_core.shutil.which", return_value=failing_bin):
        with pytest.raises(RuntimeError):
            stream_encode_video_and_tiles(spec, lambda: (bg.copy() for _ in range(spec.total_frames)))


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe missing")
def test_subpixel_motion_smoothness_and_1080p_ssim_loop(tmp_path: Path):
    cutout_bytes = make_synthetic_product_png(size=(360, 480), transparent_bg=True, body_color=(30, 88, 175))
    cutout = extract_product_cutout(cutout_bytes)
    settings = RenderSettings(
        aspect_ratio="16:9",
        output_size="1080p",
        export_mp4=True,
        video_quality="high",
        caption="CHRONO",
    )
    master_rgb, plan, resized_cutout, pal = composite_product_into_spaceframe(cutout, settings, caption="CHRONO")
    cap_rgb = (248, 250, 252) if pal else (42, 45, 52)

    enc = export_floating_mp4_detailed(
        cutout_rgba=resized_cutout,
        settings=settings,
        plan=plan,
        caption="CHRONO",
        duration_seconds=1.0,
        fps=24,
        bg_color_1=pal.bg_color_1 if pal else None,
        bg_color_2=pal.bg_color_2 if pal else None,
        accent_color=pal.accent_color if pal else None,
        caption_color=cap_rgb,
    )

    assert enc.master_probe.width == 1920 and enc.master_probe.height == 1080
    assert enc.master_probe.pix_fmt == "yuv420p"
    assert enc.master_probe.codec_name == "h264"
    assert enc.ssim_vs_master is not None and enc.ssim_vs_master >= 0.97
    assert enc.loop_diff_mae is not None and enc.loop_diff_mae < 6.0

    # Check SSIM against actual composite_product_into_spaceframe master frame 0
    mp4_path = tmp_path / "float_1080p.mp4"
    mp4_path.write_bytes(enc.master_bytes)
    dec0 = decode_video_frame_rgb(mp4_path, 0)
    assert compute_full_frame_ssim(np.array(master_rgb), dec0) >= 0.96

    # 1. Exact sub-pixel unit verification on premultiplied 2x affine warp (zero integer stepping)
    from app.pipeline.video_core import composite_subpixel_premul_sprite, prepare_premultiplied_supersampled_sprite

    dot = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
    dot.paste((255, 255, 255, 255), (20, 20, 60, 60))
    spr2x = prepare_premultiplied_supersampled_sprite(dot, 80, 80)
    expected_ys, measured_ys = [], []
    for k in range(24):
        target_y = 120.0 + 3.5 * math.sin(2.0 * math.pi * k / 24.0)
        can = np.zeros((240, 240, 3), dtype=np.float32)
        composite_subpixel_premul_sprite(can, spr2x, cx=120.0, cy=target_y, scale=1.0, angle_deg=0.0)
        wmap = can[..., 0]
        yy = np.arange(240, dtype=np.float32)[:, None]
        measured_ys.append(float(np.sum(wmap * yy) / np.sum(wmap)))
        expected_ys.append(target_y)
    assert float(np.max(np.abs(np.array(measured_ys) - np.array(expected_ys)))) < 0.08

    # Track bright product label centroid across decoded 1920x1080 H.264 frames vs exact sine model
    cys = []
    cap = cv2.VideoCapture(str(mp4_path))
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        roi = bgr[320:760, 760:1160]
        # Soft luminance excess above dark product body avoids binary threshold quantization
        gray_f = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        weights = np.clip((gray_f - 160.0) / 80.0, 0.0, 1.0)
        ys = np.arange(roi.shape[0], dtype=np.float32)[:, None]
        cys.append(float(np.sum(weights * ys) / max(1.0, float(np.sum(weights)))))
    cap.release()

    arr_cys = np.array(cys)
    phases = np.linspace(0.0, 2.0 * math.pi, len(arr_cys), endpoint=False)
    # Linear fit against sin(phase) checks pure smooth sinusoidal displacement with zero jitter
    slope, intercept = np.polyfit(np.sin(phases), arr_cys, 1)
    fit_cys = intercept + slope * np.sin(phases)
    rmse = float(np.sqrt(np.mean((arr_cys - fit_cys) ** 2)))
    assert abs(slope) > 4.0 and rmse < 0.35


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe missing")
def test_2x2_native_wall_tiles_and_reassembly():
    themes = list(load_system_themes(str(get_settings().resolved_themes_dir)))
    theme = next(t for t in themes if t.id == "red-perfume")
    # 2x2 tiles at 960x540 each -> native 1936x1096 master (testing exact tile alignment & fast CI run)
    wall = VideoWallConfig(rows=2, cols=2, screen_width=960, screen_height=540, bezel_gap_px=16)
    campaign = CampaignConfig(
        theme_id="red-perfume",
        headline="REASSEMBLE TEST",
        subtext="Seamless Bezel Split",
        cta_tag="2X2",
        video_wall=wall,
    )
    settings = RenderSettings(
        mode="campaign",
        export_mp4=True,
        video_quality="standard",
        campaign_config=campaign,
    )
    with Image.open(io.BytesIO(make_synthetic_product_png(size=(300, 420), transparent_bg=True))) as img:
        cutout = img.convert("RGBA")

    _, plan, resized_cutout = render_campaign_creative(cutout, theme, settings, campaign)
    enc = export_campaign_mp4s_detailed(
        cutout_rgba=resized_cutout,
        theme=theme,
        settings=settings,
        campaign=campaign,
        plan=plan,
        duration_seconds=0.5,
        fps=10,
    )
    assert enc.master_probe.width == 2 * 960 + 16
    assert enc.master_probe.height == 2 * 540 + 16
    for lbl, probe in enc.tile_probes.items():
        assert (probe.width, probe.height) == (960, 540), f"Tile {lbl} wrong size"

    reassemble_ssim = verify_tile_mp4s_reassemble(enc.master_bytes, enc.tile_bytes, wall, frame_index=2, min_ssim=0.96)
    assert reassemble_ssim >= 0.96


def test_estimate_video_endpoint(client: TestClient):
    resp = client.get(
        "/jobs/estimate-video?aspect_ratio=16:9&output_size=4K&quality=high&duration_s=10&fps=30"
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["width"] == 3840 and body["height"] == 2160
    assert body["crf"] == 16 and body["preset"] == "slow" and body["level"] == "5.1"
    assert body["estimated_size_mb"] > 0
