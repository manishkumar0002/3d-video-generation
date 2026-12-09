"""Google Gemini image generation/edit provider."""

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


class GeminiImageEditProvider(ImageEditProvider):
    """Calls Google Gemini image edit model via REST generateContent API."""

    name = "gemini"

    def __init__(
        self,
        api_key: str | None,
        model: str = "gemini-2.5-flash-image",
        timeout_s: float = 90.0,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = model
        self.timeout_s = timeout_s

    def render_spaceframe(
        self,
        base_composite_rgb: Image.Image,
        cutout_rgba: Image.Image,
        settings: RenderSettings,
        caption: str | None = None,
    ) -> Image.Image:
        if not self.api_key:
            raise ProviderNotConfiguredError(
                "GEMINI_API_KEY is not configured. Set it in .env to use Gemini AI Premium mode."
            )

        target_size = base_composite_rgb.size
        buf = io.BytesIO()
        base_composite_rgb.save(buf, format="PNG")
        img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        analysis, chosen_palette, _ = select_palette_for_product(cutout_rgba, settings.background_config)
        prompt = build_master_prompt(
            settings,
            caption=caption,
            product_name=caption or "product",
            product_color=analysis.product_color_name,
            bg_color_1=chosen_palette.bg_color_1,
            bg_color_2=chosen_palette.bg_color_2,
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"

        body = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inlineData": {"mimeType": "image/png", "data": img_b64}},
                    ]
                }
            ],
            "generationConfig": {"responseModalities": ["IMAGE"]},
        }

        try:
            with httpx.Client(timeout=self.timeout_s) as client:
                response = client.post(url, params={"key": self.api_key}, json=body)
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"Gemini request failed: {exc}") from exc

        if response.status_code >= 400:
            raise ProviderRequestError(f"Gemini API error ({response.status_code}): {response.text[:300]}")

        payload = response.json()
        candidates = payload.get("candidates") or []
        for candidate in candidates:
            parts = (candidate.get("content") or {}).get("parts") or []
            for part in parts:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    raw_bytes = base64.b64decode(inline["data"])
                    with Image.open(io.BytesIO(raw_bytes)) as img:
                        return img.convert("RGB").resize(target_size, Image.Resampling.LANCZOS)

        raise ProviderRequestError("Gemini response did not include an edited image.")

