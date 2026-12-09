"""Task execution wrappers supporting Celery workers and local BackgroundTasks."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

from fastapi import BackgroundTasks

from app.core.config import get_settings
from app.db.base import SessionLocal
from app.services.job_service import process_job_item
from app.storage import get_storage
from app.workers.celery_app import celery_app

logger = logging.getLogger(__name__)

_LOCAL_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="spaceframe-worker")


def _run_item_in_session(item_id: str) -> None:
    db = SessionLocal()
    try:
        storage = get_storage()
        process_job_item(db=db, storage=storage, item_id=item_id, app_settings=get_settings())
    finally:
        db.close()


@celery_app.task(
    name="spaceframe.process_job_item",
    bind=True,
    max_retries=2,
    default_retry_delay=3,
)
def process_job_item_task(self, item_id: str) -> None:
    """Celery task that renders a single JobItem with automatic transient retries."""
    try:
        _run_item_in_session(item_id)
    except Exception as exc:
        logger.warning("Retrying item %s after unexpected worker error: %s", item_id, exc)
        raise self.retry(exc=exc)


def _dispatch_batch_locally(item_ids: list[str]) -> None:
    for item_id in item_ids:
        _LOCAL_EXECUTOR.submit(_run_item_in_session, item_id)


def enqueue_job_items(
    item_ids: list[str],
    background_tasks: BackgroundTasks | None = None,
) -> None:
    """Enqueue item processing via Celery+Redis if enabled, else BackgroundTasks."""
    settings = get_settings()
    if settings.celery_enabled:
        for item_id in item_ids:
            process_job_item_task.delay(item_id)
        return

    if background_tasks is not None:
        background_tasks.add_task(_dispatch_batch_locally, item_ids)
    else:
        _dispatch_batch_locally(item_ids)

