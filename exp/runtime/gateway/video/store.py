"""Durable job persistence for video submission, polling, and settlement.

Worker threads sharing a store can race to settle the same job. Owner-facing
reads are scoped to both organization and identity. A successful settlement
must prevent any later write from regressing the job.
"""

from __future__ import annotations

from typing import Literal, Protocol

from exp.runtime.gateway.video.contracts import VideoJob

ListOrder = Literal["asc", "desc"]


class VideoJobStore(Protocol):
    """Durable persistence shared by the gateway workers and poller.

    Writes must be visible to subsequent readers on return. Storage failures
    must propagate to the caller so a failed write cannot authorize a submit.
    """

    def create(self, *, job: VideoJob) -> None:
        """Persist one new job before any provider call is made for it."""
        ...

    def load(self, *, video_id: str, organization_id: str, identity_id: str) -> VideoJob | None:
        """Return one undeleted job owned by exactly this identity, or None."""
        ...

    def load_any(self, *, video_id: str) -> VideoJob | None:
        """Return one job regardless of owner or deletion for the server-side poller."""
        ...

    def save_open(self, *, job: VideoJob) -> bool:
        """Atomically replace an unsettled job, returning False if absent or settled."""
        ...

    def mark_deleted(self, *, video_id: str, organization_id: str, identity_id: str) -> bool:
        """Hide one settled job owned by this identity; False when absent or open."""
        ...

    def list_jobs(
        self,
        *,
        organization_id: str,
        identity_id: str,
        limit: int,
        after: str | None,
        order: ListOrder,
    ) -> list[VideoJob]:
        """Return up to ``limit`` undeleted owned jobs in stable creation order.

        Start strictly after an owned cursor and ignore missing or foreign cursors.
        """
        ...

    def open_jobs(self, *, limit: int) -> list[VideoJob]:
        """Return up to ``limit`` unsettled jobs, oldest first."""
        ...
