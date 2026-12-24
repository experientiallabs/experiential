"""Process-local video storage for a host that simulates provider uploads."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

from exp.runtime.gateway.video.contracts import VideoContentFetch
from exp.runtime.gateway.video.output import VideoUploadTarget


class InMemoryVideoOutputStore:
    """A process-local video output store for tests and local launches.

    Upload URLs point at ``base_url``; :meth:`put` stands in for the provider's
    upload. Downloads answer a ``base_url`` locator the test resolves itself.
    """

    def __init__(self, *, base_url: str = "https://videos.invalid") -> None:
        """Bind the locator prefix.

        Args:
            base_url: Prefix of every minted URL.
        """
        self._base = base_url.rstrip("/")
        self._lock = threading.Lock()
        self._objects: dict[tuple[str, str], bytes] = {}
        self.minted: list[str] = []

    def upload_target(self, *, video_id: str, organization_id: str) -> VideoUploadTarget:
        """Mint a deterministic upload URL valid for one day."""
        url = f"{self._base}/upload/{organization_id}/{video_id}.mp4"
        with self._lock:
            self.minted.append(video_id)
        return VideoUploadTarget(url=url, expires_at=datetime.now(UTC) + timedelta(days=1))

    def put(self, *, video_id: str, organization_id: str, data: bytes) -> None:
        """Record one provider upload."""
        with self._lock:
            self._objects[(organization_id, video_id)] = data

    def download(self, *, video_id: str, organization_id: str) -> VideoContentFetch | None:
        """Answer the stored object's locator, or None when nothing was uploaded."""
        with self._lock:
            present = (organization_id, video_id) in self._objects
        if not present:
            return None
        return VideoContentFetch(url=f"{self._base}/download/{organization_id}/{video_id}.mp4")

    def delete(self, *, video_id: str, organization_id: str) -> None:
        """Drop one stored object."""
        with self._lock:
            self._objects.pop((organization_id, video_id), None)

    def stored(self, *, video_id: str, organization_id: str) -> bytes | None:
        """Read one stored object (test helper)."""
        with self._lock:
            return self._objects.get((organization_id, video_id))
