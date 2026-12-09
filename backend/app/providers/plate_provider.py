"""Optional AI background plate provider with caching and strict no-product/no-text prompt."""

from __future__ import annotations

import base64
import io
import logging
import threading

import httpx
from PIL import Image

from app.core.config import Settings
from app.providers.base import ProviderNotConfiguredError, ProviderRequestError
from app.schemas.theme import ThemeDefinition

logger = logging.getLogger(__name__)

_PLATE_CACHE_LOCK = threading.Lock()
_PLATE_CACHE: dict[tuple[str, int, int, int, str], Image.Image] = {}


def build_plate_prompt(theme: ThemeDefinition) -> str:
    """Prompt that generates only an empty atmospheric backdrop without any product or text."""
    return (
        f"Abstract luxury studio advertising backdrop in colors {', '.join(theme.gradient_colors)} "
        f"with {theme.accent_color} atmospheric {theme.effect_type.replace('_', ' ')} lighting accents. "
        "Empty center stage ready for product compositing. "
        "CRITICAL CONSTRAINTS: Do NOT include any product, bottle, box, object, silhouette, "
        "brand logo, watermark, letters, numbers, or text anywhere in the image. Pure background plate only."
    )


def generate_or_get_cached_ai_plate(
    theme: ThemeDefinition,
    width: int,
    height: int,
    seed: int,
    provider_name: str,
    settings: Settings,
) -> Image.Image:
    """Generate (or return cached) an AI background plate keyed by (theme, size, seed, provider)."""
    cache_key = (theme.id, width, height, seed, provider_name)
    with _PLATE_CACHE_LOCK:
        if cache_key in _PLATE_CACHE:
            return _PLATE_CACHE[cache_key].copy()

    prompt = build_plate_prompt(theme)
    plate: Image.Image

    if provider_name == "openai":
        api_key = (settings.openai_api_key or "").strip()
        if not api_key:
            raise ProviderNotConfiguredError("OPENAI_API_KEY is not configured for AI background plate mode.")
        size_param = "1536x1024" if width >= height else "1024x1536"
        try:
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(
                    "https://api.openai.com/v1/images/generations",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": settings.openai_image_model, "prompt": prompt, "size": size_param},
                )
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"OpenAI background plate request failed: {exc}") from exc
        if resp.status_code >= 400:
            raise ProviderRequestError(f"OpenAI plate error ({resp.status_code}): {resp.text[:250]}")
        b64 = (resp.json().get("data") or [{}])[0].get("b64_json")
        if not b64:
            raise ProviderRequestError("OpenAI plate response did not contain image bytes.")
        with Image.open(io.BytesIO(base64.b64decode(b64))) as img:
            plate = img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)

    elif provider_name == "gemini":
        api_key = (settings.gemini_api_key or "").strip()
        if not api_key:
            raise ProviderNotConfiguredError("GEMINI_API_KEY is not configured for AI background plate mode.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_image_model}:generateContent"
        try:
            with httpx.Client(timeout=90.0) as client:
                resp = client.post(
                    url,
                    params={"key": api_key},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {"responseModalities": ["IMAGE"]},
                    },
                )
        except httpx.HTTPError as exc:
            raise ProviderRequestError(f"Gemini background plate request failed: {exc}") from exc
        if resp.status_code >= 400:
            raise ProviderRequestError(f"Gemini plate error ({resp.status_code}): {resp.text[:250]}")
        b64 = None
        for cand in resp.json().get("candidates") or []:
            for part in (cand.get("content") or {}).get("parts") or []:
                inline = part.get("inlineData") or part.get("inline_data")
                if inline and inline.get("data"):
                    b64 = inline["data"]
                    break
        if not b64:
            raise ProviderRequestError("Gemini plate response did not contain image bytes.")
        with Image.open(io.BytesIO(base64.b64decode(b64))) as img:
            plate = img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
    else:
        raise ValueError(f"Unsupported AI plate provider: {provider_name}")

    with _PLATE_CACHE_LOCK:
        _PLATE_CACHE[cache_key] = plate.copy()
    return plate

