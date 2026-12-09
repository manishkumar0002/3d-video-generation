"""Shared pytest fixtures for SpaceFrame Studio backend tests."""

from __future__ import annotations

import io
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.api.deps import get_storage_dep, rate_limiter
from app.db.base import Base, get_db
from app.main import app
from app.services.preset_service import seed_default_presets
from app.storage.local import LocalStorageBackend


def make_synthetic_product_png(
    size: tuple[int, int] = (400, 600),
    transparent_bg: bool = True,
    body_color: tuple[int, int, int] = (20, 90, 210),
) -> bytes:
    """Create a crisp synthetic product image with sharp logo stripes for testing."""
    w, h = size
    mode = "RGBA" if transparent_bg else "RGB"
    bg = (0, 0, 0, 0) if transparent_bg else (235, 240, 245)
    img = Image.new(mode, (w, h), bg)
    draw = ImageDraw.Draw(img)

    # Product silhouette centered inside canvas
    px0, py0 = int(w * 0.25), int(h * 0.15)
    px1, py1 = int(w * 0.75), int(h * 0.85)
    fill = (*body_color, 255) if transparent_bg else body_color
    draw.rounded_rectangle((px0, py0, px1, py1), radius=24, fill=fill)

    # High-contrast logo badge & horizontal stripes inside opaque region
    logo_fill = (255, 255, 255, 255) if transparent_bg else (255, 255, 255)
    accent_fill = (255, 140, 0, 255) if transparent_bg else (255, 140, 0)
    cx, cy = w // 2, h // 2
    draw.rectangle((cx - 50, cy - 30, cx + 50, cy + 30), fill=accent_fill)
    draw.rectangle((cx - 36, cy - 12, cx + 36, cy + 12), fill=logo_fill)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def temp_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide isolated SQLite DB and LocalStorageBackend per test."""
    db_path = tmp_path / "test.db"
    storage_path = tmp_path / "storage"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    Base.metadata.create_all(bind=engine)

    storage = LocalStorageBackend(storage_path)
    rate_limiter.reset()

    # Patch worker SessionLocal & storage so BackgroundTasks use isolated test resources
    import app.db.base as db_base
    import app.workers.tasks as worker_tasks

    monkeypatch.setattr(db_base, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(worker_tasks, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(worker_tasks, "get_storage", lambda: storage)

    def _override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_storage_dep] = lambda: storage

    with TestingSessionLocal() as db:
        seed_default_presets(db)

    yield {
        "session_local": TestingSessionLocal,
        "storage": storage,
        "tmp_path": tmp_path,
    }

    app.dependency_overrides.clear()
    rate_limiter.reset()


@pytest.fixture()
def client(temp_workspace) -> TestClient:
    return TestClient(app)

