"""OpenAI gpt-image-1 image edit provider."""

from __future__ import annotations

import base64
import io

import httpx
from PIL import Image

from app.pipeline.palette import select_palette_for_product
from app.providers.base import (
    ImageEditProvider,
    ProviderNotConfiguredError,
    ProviderRequestError,
    build_master_prompt,
)
from app.schemas.job import RenderSettings


class OpenAIImageEditProvider(ImageEditProvider):
    """Calls OpenAI's /v1/images/edits endpoint with gpt-image-1."""

    name = "openai"

    def __init__(self, api_key: str | None, model: str = "gpt-image-1", timeout_s: float = 90.0) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.timeout_s = timeout_s

    def _map_openai_size(self, aspect_ratio: str) -> str:
        if aspect_ratio in ("9:16", "4:5"):
            return "1024x1536"
        if aspect_ratio == "16:9":
            return "1536x1024"
        return "1024x1024"

    def render_spaceframe(
        self,
        base_composite_rgb: Image.Image,
        cutout_rgba: Image.Image,
        settings: RenderSettings,
        caption: str | None = None,
    ) -> Image.Image:
        if not self.api_key:
            raise ProviderNotConfiguredError(
                "OPENAI_API_KEY is not configured. Set it in .env to use OpenAI AI Premium mode."
            )

        target_size = base_composite_rgb.size
        buf = io.BytesIO()
        base_composite_rgb.save(buf, format="PNG")
        buf.seek(0)

        analysis, chosen_palette, _ = select_palette_for_product(cutout_rgba, settings.background_config)
        prompt = build_master_prompt(
            settings,
            caption=caption,
            product_name=caption or "product",
            product_color=analysis.product_color_name,
            bg_color_1=chosen_palette.bg_color_1,
            bg_color_2=chosen_palette.bg_color_2,
        )
        size_param = self._map_openai_size(settings.aspect_ratio)

        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                response = client.post(
                    "https://api.openai.com/v1/images/edits",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    data={
                        "model": self.model,
                        "prompt": prompt,
                        "size": size_param,
                    },
                    files={"image": ("composite.png", buf.getvalue(), "image/png")},
                )
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"OpenAI request failed: {exc}") from exc

        if response.status_code >= 400:
            raise ProviderRequestError(f"OpenAI API error ({response.status_code}): {response.text[:300]}")

        payload = response.json()
        data_list = payload.get("data") or []
        if not data_list or "b64_json" not in data_list[0]:
            raise ProviderRequestError("OpenAI response did not contain image data.")

        raw_bytes = base64.b64decode(data_list[0]["b64_json"])
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return img.convert("RGB").resize(target_size, Image.Resampling.LANCZOS)

