"""Marketing copywriting provider interface (Anthropic Claude API + deterministic fallback)."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod

import httpx

from app.core.config import Settings
from app.schemas.campaign import CopyOption, CopySuggestRequest, CopySuggestResponse

logger = logging.getLogger(__name__)


class CopywritingProvider(ABC):
    """Interface for generating short advertising headlines, subtext, and CTA tags."""

    @abstractmethod
    def suggest_copy(self, req: CopySuggestRequest) -> CopySuggestResponse:
        """Return 3 copy options tailored to product, category, tone, and language."""


def _truncate(text: str, max_len: int) -> str:
    clean = " ".join(text.strip().split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def _build_fallback_options(req: CopySuggestRequest) -> list[CopyOption]:
    prod = req.product_name.strip()
    cat = req.category.strip()
    tone = req.tone.strip().lower()

    if req.language.strip().lower() in ("hi", "hindi", "हिन्दी"):
        return [
            CopyOption(
                headline=_truncate(f"{prod} — नया कलेक्शन", 45),
                subtext=_truncate(f"प्रीमियम {cat} डिज़ाइन, बेजोड़ गुणवत्ता और आधुनिक स्टाइल।", 95),
                cta_tag="अभी देखें",
            ),
            CopyOption(
                headline=_truncate(f"पेश है {prod}", 45),
                subtext=_truncate(f"हर पल को ख़ास बनाने वाला शानदार {cat}।", 95),
                cta_tag="नया आगमन",
            ),
            CopyOption(
                headline=_truncate(f"{prod} स्पेशल एडिशन", 45),
                subtext=_truncate("सीमित समय के लिए चुनिंदा स्टोर्स पर उपलब्ध।", 95),
                cta_tag="सीमित संस्करण",
            ),
        ]

    if "minimal" in tone:
        return [
            CopyOption(
                headline=_truncate(prod, 45),
                subtext=_truncate(f"Refined {cat.lower()} crafted for effortless everyday precision.", 95),
                cta_tag="EXPLORE NOW",
            ),
            CopyOption(
                headline=_truncate(f"Pure {cat}", 45),
                subtext=_truncate(f"{prod}. Clean lines, enduring performance.", 95),
                cta_tag="NEW ARRIVAL",
            ),
            CopyOption(
                headline=_truncate(f"The {prod} Edit", 45),
                subtext=_truncate("Essential form meets modern engineering.", 95),
                cta_tag="SHOP COLLECTION",
            ),
        ]

    return [
        CopyOption(
            headline=_truncate(f"{prod} Signature", 45),
            subtext=_truncate(f"Elevate every moment with our flagship {cat.lower()} release.", 95),
            cta_tag="NEW COLLECTION",
        ),
        CopyOption(
            headline=_truncate(f"Experience {prod}", 45),
            subtext=_truncate(f"Precision-crafted {cat.lower()} built to command attention.", 95),
            cta_tag="LIMITED EDITION",
        ),
        CopyOption(
            headline=_truncate(f"Unleash {prod}", 45),
            subtext=_truncate("Bold design, unmistakable presence, in stores today.", 95),
            cta_tag="DISCOVER MORE",
        ),
    ]


class AnthropicCopyProvider(CopywritingProvider):
    """Calls Anthropic Claude Messages API when ANTHROPIC_API_KEY is configured."""

    def __init__(self, api_key: str | None, model: str = "claude-sonnet-4-20250514") -> None:
        self.api_key = (api_key or "").strip()
        self.model = model

    def suggest_copy(self, req: CopySuggestRequest) -> CopySuggestResponse:
        if not self.api_key:
            return CopySuggestResponse(
                source="fallback",
                notice="ANTHROPIC_API_KEY not set — showing editable starter templates. You can edit any text before rendering.",
                options=_build_fallback_options(req),
            )

        prompt = (
            "Generate exactly 3 distinct digital-signage ad copy options as a JSON array of objects, "
            'each with keys "headline", "subtext", "cta_tag".\n'
            f"Product: {req.product_name}\n"
            f"Category: {req.category}\n"
            f"Tone: {req.tone}\n"
            f"Language: {req.language}\n"
            "STRICT LIMITS: headline <= 40 characters, subtext <= 88 characters, cta_tag <= 22 characters. "
            "Return ONLY valid JSON array, no markdown fences."
        )

        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": self.api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                    json={
                        "model": self.model,
                        "max_tokens": 500,
                        "messages": [{"role": "user", "content": prompt}],
                    },
                )
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")

            data = resp.json()
            text_out = "".join(
                block.get("text", "")
                for block in (data.get("content") or [])
                if block.get("type") == "text"
            ).strip()
            # Strip optional markdown code fences if present
            if text_out.startswith("```"):
                text_out = text_out.strip("`").lstrip("json").strip()
            parsed = json.loads(text_out)
            options = [
                CopyOption(
                    headline=_truncate(str(item["headline"]), 45),
                    subtext=_truncate(str(item["subtext"]), 95),
                    cta_tag=_truncate(str(item["cta_tag"]), 26),
                )
                for item in parsed[:3]
            ]
            if not options:
                raise ValueError("Empty options list returned by Claude")
            return CopySuggestResponse(source="anthropic", options=options)

        except Exception as exc:
            logger.warning("Anthropic copywriting fallback triggered: %s", exc)
            return CopySuggestResponse(
                source="fallback",
                notice=f"Claude copy request unavailable ({exc}); returning editable starter copy.",
                options=_build_fallback_options(req),
            )


def get_copy_provider(settings: Settings) -> CopywritingProvider:
    return AnthropicCopyProvider(api_key=settings.anthropic_api_key, model=settings.anthropic_model)

