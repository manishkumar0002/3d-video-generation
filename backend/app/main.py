"""FastAPI application entrypoint for SpaceFrame Studio."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.analyze import router as analyze_router
from app.api.copy import router as copy_router
from app.api.jobs import router as jobs_router
from app.api.mockup import router as mockup_router
from app.api.presets import router as presets_router
from app.api.themes import router as themes_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.base import SessionLocal, init_db
from app.services.preset_service import seed_default_presets

settings = get_settings()
configure_logging(settings.log_level)


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    db = SessionLocal()
    try:
        seed_default_presets(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description="Deterministic & AI-assisted 3D SpaceFrame shadow-box generator for digital signage.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(jobs_router)
app.include_router(presets_router)
app.include_router(themes_router)
app.include_router(copy_router)
app.include_router(mockup_router)
app.include_router(analyze_router)


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "service": settings.app_name}

