"""Provider factory for AI Premium mode."""

from app.core.config import Settings
from app.providers.base import ImageEditProvider
from app.providers.gemini_provider import GeminiImageEditProvider
from app.providers.openai_provider import OpenAIImageEditProvider


def get_ai_provider(provider_name: str, settings: Settings) -> ImageEditProvider:
    """Resolve an ImageEditProvider instance from configuration."""
    if provider_name == "openai":
        return OpenAIImageEditProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_image_model,
        )
    if provider_name == "gemini":
        return GeminiImageEditProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_image_model,
        )
    raise ValueError(f"Unsupported AI provider '{provider_name}'.")

