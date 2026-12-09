"""360-degree Rotator & Image-to-3D provider interfaces (Turntable + Quick 3D Beta)."""

from __future__ import annotations

import hashlib
import io
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx
from PIL import Image

from app.core.config import Settings, get_settings
from app.pipeline.cutout import extract_product_cutout
from app.pipeline.glb_renderer import build_depth_bilateral_glb, render_glb_turntable_frames
from app.pipeline.quality import compute_masked_ssim
from app.pipeline.turntable import (
    extract_frames_from_video,
    load_frames_from_images,
    process_turntable_sequence,
)
from app.storage.base import StorageBackend

logger = logging.getLogger(__name__)

QUICK_3D_BETA_WARNING = (
    "Back side is AI-estimated. Check logo and text before publishing."
)


class ImageTo3DProvider(ABC):
    """Swappable provider interface converting a single product photo into binary GLB bytes."""

    name: str

    @abstractmethod
    def image_to_glb(self, cutout_rgba: Image.Image) -> bytes:
        """Return valid binary glTF 2.0 (.glb) asset bytes."""


class LocalDepthMesh3DProvider(ImageTo3DProvider):
    """Deterministic local depth-mesh .glb generator (CPU fallback when cloud/GPU 3D APIs aren't set)."""

    name = "local_revolve"

    def image_to_glb(self, cutout_rgba: Image.Image) -> bytes:
        return build_depth_bilateral_glb(cutout_rgba)


class HTTPModel3DProvider(ImageTo3DProvider):
    """Generic HTTP adapter for self-hosted TripoSR, Stable Fast 3D, or Hunyuan3D microservices."""

    def __init__(self, name: str, endpoint_url: str | None) -> None:
        self.name = name
        self.endpoint_url = (endpoint_url or "").strip()

    def image_to_glb(self, cutout_rgba: Image.Image) -> bytes:
        if not self.endpoint_url:
            logger.warning("%s endpoint not configured; falling back to local depth GLB.", self.name)
            return build_depth_bilateral_glb(cutout_rgba)

        buf = io.BytesIO()
        cutout_rgba.save(buf, format="PNG")
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                self.endpoint_url,
                files={"image": ("product.png", buf.getvalue(), "image/png")},
            )
            resp.raise_for_status()
            return resp.content


class MeshyAPIProvider(ImageTo3DProvider):
    """Meshy Image-to-3D REST API adapter (MESHY_API_KEY env var)."""

    name = "meshy"

    def __init__(self, api_key: str | None) -> None:
        self.api_key = (api_key or "").strip()

    def image_to_glb(self, cutout_rgba: Image.Image) -> bytes:
        if not self.api_key:
            logger.warning("MESHY_API_KEY not configured; falling back to local depth GLB.")
            return build_depth_bilateral_glb(cutout_rgba)

        import base64

        buf = io.BytesIO()
        cutout_rgba.save(buf, format="PNG")
        data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

        headers = {"Authorization": f"Bearer {self.api_key}"}
        with httpx.Client(timeout=60.0) as client:
            create_resp = client.post(
                "https://api.meshy.ai/openapi/v1/image-to-3d",
                headers=headers,
                json={"image_url": data_uri, "enable_pbr": True},
            )
            create_resp.raise_for_status()
            task_id = create_resp.json()["result"]

            for _ in range(45):
                poll = client.get(f"https://api.meshy.ai/openapi/v1/image-to-3d/{task_id}", headers=headers)
                poll.raise_for_status()
                body = poll.json()
                if body.get("status") == "SUCCEEDED":
                    glb_url = body["model_urls"]["glb"]
                    glb_resp = client.get(glb_url)
                    glb_resp.raise_for_status()
                    return glb_resp.content
                if body.get("status") in ("FAILED", "EXPIRED"):
                    raise RuntimeError(f"Meshy 3D generation failed: {body}")
                time.sleep(2.0)

        raise TimeoutError("Meshy Image-to-3D task timed out.")


def get_image_to_3d_provider(settings: Settings | None = None) -> ImageTo3DProvider:
    cfg = settings or get_settings()
    prov = (getattr(cfg, "image_to_3d_provider", "local_revolve") or "local_revolve").lower()
    if prov == "meshy":
        return MeshyAPIProvider(getattr(cfg, "meshy_api_key", None))
    if prov == "triposr":
        return HTTPModel3DProvider("triposr", getattr(cfg, "triposr_endpoint", None))
    if prov in ("sf3d", "stable_fast_3d"):
        return HTTPModel3DProvider("sf3d", getattr(cfg, "sf3d_endpoint", None))
    if prov == "hunyuan3d":
        return HTTPModel3DProvider("hunyuan3d", getattr(cfg, "hunyuan3d_endpoint", None))
    return LocalDepthMesh3DProvider()


@dataclass
class RotationSequenceOutput:
    """Output produced by a RotatorProvider before background compositing & encoding."""

    cutout_frames: list[Image.Image]
    glb_bytes: bytes | None = None
    front_ssim_score: float | None = None
    warning_message: str | None = None
    loop_closed_at: int | None = None


class RotatorProvider(ABC):
    """Unified provider interface for 360-degree product rotation."""

    @abstractmethod
    def build_rotation_frames(
        self,
        input_blobs: list[tuple[bytes, str]],
        direction: str,
        app_settings: Settings,
        storage: StorageBackend | None = None,
    ) -> RotationSequenceOutput:
        """Produce aligned 360-degree RGBA cutout frames."""


class TurntableRotatorProvider(RotatorProvider):
    """Pixel-exact 360 turntable rotator from uploaded video or multi-angle photos."""

    def build_rotation_frames(
        self,
        input_blobs: list[tuple[bytes, str]],
        direction: str,
        app_settings: Settings,
        storage: StorageBackend | None = None,
    ) -> RotationSequenceOutput:
        if len(input_blobs) == 1:
            raw_bytes, fname = input_blobs[0]
            if fname.lower().endswith((".mp4", ".mov", ".webm")):
                frames = extract_frames_from_video(raw_bytes)
            else:
                # Single photo fallback: seamlessly delegate to Quick 3D beta generator
                return Quick3DRotatorProvider().build_rotation_frames(
                    input_blobs=input_blobs,
                    direction=direction,
                    app_settings=app_settings,
                    storage=storage,
                )
        else:
            frames = load_frames_from_images([b for b, _ in input_blobs])

        res = process_turntable_sequence(frames, model_name=app_settings.rembg_model)
        seq = res.cutout_frames
        if direction == "ccw":
            seq = [seq[0]] + list(reversed(seq[1:]))
        return RotationSequenceOutput(
            cutout_frames=seq,
            loop_closed_at=res.loop_closed_at_index,
        )


class Quick3DRotatorProvider(RotatorProvider):
    """Single-photo beta 3D rotator: Image -> cached GLB -> turntable render + front SSIM check."""

    def build_rotation_frames(
        self,
        input_blobs: list[tuple[bytes, str]],
        direction: str,
        app_settings: Settings,
        storage: StorageBackend | None = None,
    ) -> RotationSequenceOutput:
        raw_bytes, _ = input_blobs[0]
        cutout = extract_product_cutout(raw_bytes, model_name=app_settings.rembg_model)

        # Cache volumetric GLB per input SHA-256 hash (v2 invalidates flat legacy meshes)
        digest = hashlib.sha256(raw_bytes).hexdigest()
        cache_key = f"cache/glb/v14_{digest}.glb"
        glb_bytes: bytes | None = None
        if storage is not None and storage.exists(cache_key):
            glb_bytes = storage.get_bytes(cache_key)
        else:
            provider = get_image_to_3d_provider(app_settings)
            glb_bytes = provider.image_to_glb(cutout)
            if storage is not None:
                storage.put_bytes(cache_key, glb_bytes, content_type="model/gltf-binary")

        rendered_frames = render_glb_turntable_frames(
            glb_bytes=glb_bytes,
            num_frames=90,
            frame_size=720,
            direction=direction,
            blender_bin=getattr(app_settings, "blender_bin", None),
        )

        # Compare original front cutout against tight-cropped 0-degree rendered view
        from app.pipeline.cutout import auto_crop_rgba

        cropped_front = auto_crop_rgba(rendered_frames[0]).convert("RGB")
        ssim_score = round(compute_masked_ssim(cutout, cropped_front), 4)

        return RotationSequenceOutput(
            cutout_frames=rendered_frames,
            glb_bytes=glb_bytes,
            front_ssim_score=ssim_score,
            warning_message=QUICK_3D_BETA_WARNING,
        )


def get_rotator_provider(source: str) -> RotatorProvider:
    if source == "single_3d":
        return Quick3DRotatorProvider()
    return TurntableRotatorProvider()
