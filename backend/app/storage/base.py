"""Abstract storage backend interface."""

from abc import ABC, abstractmethod


class StorageBackend(ABC):
    """Abstraction over local filesystem and S3-compatible object storage."""

    @abstractmethod
    def put_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        """Store bytes under `key` and return the canonical key."""

    @abstractmethod
    def get_bytes(self, key: str) -> bytes:
        """Retrieve raw bytes for `key`."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return True if `key` exists in storage."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Remove `key` if it exists."""

