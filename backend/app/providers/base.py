"""Provider interface and master prompt builder for AI Premium SpaceFrame mode."""

from abc import ABC, abstractmethod

from PIL import Image

from app.schemas.job import RenderSettings


class ProviderNotConfiguredError(RuntimeError):
    """Raised when an AI Premium provider is selected without an API key."""


class ProviderRequestError(RuntimeError):
    """Raised when an upstream AI image provider fails or returns invalid output."""


def build_master_prompt(
    settings: RenderSettings,
    caption: str | None = None,
    product_name: str = "product",
    product_color: str = "signature",
    bg_color_1: str | None = None,
    bg_color_2: str | None = None,
) -> str:
    """Construct the product-aware SpaceFrame master prompt for AI edit providers."""
    c1 = bg_color_1 or "#16335B"
    c2 = bg_color_2 or "#081428"
    caption_clause = (
        f'Include crisp minimal typography reading "{caption.upper()}" centered near the upper back wall. '
        if caption
        else ""
    )
    return (
        f'Use the uploaded "{product_name}" photo as the exact reference. Keep the product IDENTICAL: '
        "same shape, colors, logo, label and all text, letter for letter.\n\n"
        "Place it floating in the center of a deep rectangular 3D shadow-box niche, straight-on, "
        f"one-point perspective. The niche walls and background use a {c1} to {c2} gradient that "
        f"complements the product's {product_color} color. Do NOT use plain white. Lighter glow behind "
        "the product, darker vignette toward the edges, a soft ceiling light at top center, a soft "
        f"contact shadow and faint reflection below the product, and a subtle rim light in {c2} on the "
        f"product edges. Slim {settings.frame_color} metal frame around the niche.\n\n"
        f"{caption_clause}"
        f"Premium commercial advertising photography, ultra sharp product, {settings.aspect_ratio} aspect ratio, "
        f"{settings.output_size}.\n\n"
        "Negative: plain white background, background same color as product, altered logo, misspelled text, "
        "extra objects, warped product, watermark."
    )


class ImageEditProvider(ABC):
    """Abstract interface allowing OpenAI, Gemini, or custom image-edit backends to be swapped."""

    name: str

    @abstractmethod
    def render_spaceframe(
        self,
        base_composite_rgb: Image.Image,
        cutout_rgba: Image.Image,
        settings: RenderSettings,
        caption: str | None = None,
    ) -> Image.Image:
        """Send the cutout/composite and master prompt to the provider and return RGB image."""

