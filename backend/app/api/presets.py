"""Saved Preset API endpoints."""

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.orm import Session

from app.api.deps import enforce_rate_limit, get_db
from app.schemas.preset import PresetCreate, PresetResponse
from app.services.preset_service import create_preset, delete_preset, list_presets

router = APIRouter(prefix="/presets", tags=["presets"])


@router.get("", response_model=list[PresetResponse])
def get_presets(db: Session = Depends(get_db)) -> list[PresetResponse]:
    """List all saved SpaceFrame presets."""
    return list_presets(db)


@router.post("", response_model=PresetResponse, status_code=status.HTTP_201_CREATED)
def post_preset(
    payload: PresetCreate,
    _: None = Depends(enforce_rate_limit),
    db: Session = Depends(get_db),
) -> PresetResponse:
    """Save a reusable SpaceFrame preset for consistent future batches."""
    return create_preset(db, payload)


@router.delete("/{preset_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_preset(preset_id: str, db: Session = Depends(get_db)) -> Response:
    """Delete a user-created preset."""
    delete_preset(db, preset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)

