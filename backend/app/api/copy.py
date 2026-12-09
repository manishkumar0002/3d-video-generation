"""Copywriting suggestion endpoint."""

from fastapi import APIRouter, Depends

from app.api.deps import enforce_rate_limit, get_settings_dep
from app.core.config import Settings
from app.providers.copy_provider import get_copy_provider
from app.schemas.campaign import CopySuggestRequest, CopySuggestResponse

router = APIRouter(prefix="/copy", tags=["copy"])


@router.post("/suggest", response_model=CopySuggestResponse)
def suggest_campaign_copy(
    payload: CopySuggestRequest,
    _: None = Depends(enforce_rate_limit),
    app_settings: Settings = Depends(get_settings_dep),
) -> CopySuggestResponse:
    """Return 3 short headline/subtext/CTA options via Claude API or editable fallback templates."""
    provider = get_copy_provider(app_settings)
    return provider.suggest_copy(payload)

