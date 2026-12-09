"""Shared FastAPI dependencies (database, storage, rate limiter)."""

from fastapi import Depends, Request

from app.core.config import Settings, get_settings
from app.core.security import SlidingWindowRateLimiter, get_client_ip
from app.db.base import get_db  # noqa: F401
from app.storage import get_storage
from app.storage.base import StorageBackend

_settings = get_settings()
rate_limiter = SlidingWindowRateLimiter(
    max_requests=_settings.rate_limit_requests,
    window_seconds=_settings.rate_limit_window_seconds,
)


def get_storage_dep() -> StorageBackend:
    return get_storage()


def get_settings_dep() -> Settings:
    return get_settings()


def enforce_rate_limit(request: Request) -> None:
    """Enforce per-IP sliding window rate limiting on write endpoints."""
    ip = get_client_ip(request)
    rate_limiter.check(ip)

