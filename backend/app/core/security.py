"""Input validation, filename sanitization, and rate-limiting utilities."""

import io
import re
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from http import HTTPStatus

from fastapi import HTTPException, Request, status
from PIL import Image, UnidentifiedImageError

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm"}
ALLOWED_VIDEO_MIME_TYPES = {"video/mp4", "video/quicktime", "video/webm", "application/octet-stream"}
MAX_IMAGE_DIMENSION = 12000

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str | None, fallback: str = "upload.png") -> str:
    """Sanitize an untrusted upload filename to prevent path traversal and invalid chars."""
    raw = (filename or "").strip()
    if not raw:
        return fallback
    # Strip any directory traversal or Windows/POSIX separators
    base = Path(raw.replace("\\", "/")).name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        return fallback
    if len(cleaned) > 120:
        stem = Path(cleaned).stem[:90]
        suffix = Path(cleaned).suffix[:10]
        cleaned = f"{stem}{suffix}"
    return cleaned


def detect_image_format_by_magic(data: bytes) -> str | None:
    """Inspect magic bytes and return canonical format ('jpeg', 'png', 'webp') or None."""
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def validate_image_upload(
    data: bytes,
    filename: str | None,
    content_type: str | None,
    max_size_bytes: int,
) -> tuple[str, str]:
    """Validate uploaded image size, magic bytes, extension, and Pillow integrity.

    Returns:
        Tuple of (sanitized_filename, canonical_extension_without_dot).
    Raises:
        HTTPException(400/413/415) on invalid input.
    """
    safe_name = sanitize_filename(filename)

    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File '{safe_name}' is empty.",
        )

    if len(data) > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            detail=f"File '{safe_name}' exceeds maximum size of {max_mb} MB.",
        )

    suffix = Path(safe_name).suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension for '{safe_name}'. Allowed: JPG, PNG, WEBP.",
        )

    if content_type and content_type.lower() not in ALLOWED_MIME_TYPES and content_type != "application/octet-stream":
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported MIME type '{content_type}' for '{safe_name}'. Allowed: JPG, PNG, WEBP.",
        )

    magic_fmt = detect_image_format_by_magic(data)
    if magic_fmt is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"File '{safe_name}' is not a valid JPG, PNG, or WEBP image.",
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            width, height = img.size
            if width <= 0 or height <= 0 or width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Image '{safe_name}' dimensions ({width}x{height}) are out of allowed bounds.",
                )
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File '{safe_name}' appears corrupted or unreadable: {exc}",
        ) from exc

    ext = "jpg" if magic_fmt == "jpeg" else magic_fmt
    if Path(safe_name).suffix == "":
        safe_name = f"{safe_name}.{ext}"
    return safe_name, ext


def validate_video_upload(
    data: bytes,
    filename: str | None,
    content_type: str | None,
    max_size_bytes: int,
) -> tuple[str, str]:
    """Validate uploaded turntable video (MP4/MOV/WEBM) size and header signature."""
    safe_name = sanitize_filename(filename, fallback="turntable.mp4")
    if not data or len(data) < 16:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Video '{safe_name}' is empty or corrupted.",
        )
    if len(data) > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise HTTPException(
            status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            detail=f"Video '{safe_name}' exceeds maximum size of {max_mb} MB.",
        )

    suffix = Path(safe_name).suffix.lower()
    if suffix and suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported video extension for '{safe_name}'. Allowed: MP4, MOV, WEBM.",
        )
    if content_type and content_type.lower() not in ALLOWED_VIDEO_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported video MIME type '{content_type}'. Allowed: MP4, MOV, WEBM.",
        )

    is_mp4_mov = b"ftyp" in data[:32]
    is_webm = data[:4] == b"\x1a\x45\xdf\xa3"
    if not (is_mp4_mov or is_webm):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"File '{safe_name}' is not a valid MP4, MOV, or WEBM video.",
        )

    ext = "webm" if is_webm else ("mov" if suffix == ".mov" else "mp4")
    if Path(safe_name).suffix == "":
        safe_name = f"{safe_name}.{ext}"
    return safe_name, ext


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_requests: int, window_seconds: int) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            while self._hits and next(iter(self._hits.values()))[-1] <= cutoff:
                self._hits.popitem(last=False)
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please wait before submitting more requests.",
                )
            bucket.append(now)
            self._hits.move_to_end(key)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def get_client_ip(request: Request) -> str:
    """Use the client resolved by the ASGI server and its trusted-proxy configuration."""
    return request.client.host if request.client else "unknown"

