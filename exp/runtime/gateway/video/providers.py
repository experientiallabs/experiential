"""Shared video provider contracts and wire dialect selection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from exp.common.core.artifacts import ContractModel
from exp.runtime.gateway.stream_contracts import GatewayFailure
from exp.runtime.gateway.video.contracts import VideoContentFetch, VideoRequest, VideoStatus

if TYPE_CHECKING:
    from exp.runtime.models.providers.base import GatewayWireProfile

VEO_DIALECT = "veo"
XAI_VIDEOS_DIALECT = "xai_videos"


@dataclass(frozen=True)
class VideoSubmission:
    """Everything one provider submit carries for an admitted request.

    Attributes:
        request: The canonical request.
        model_id: The exact provider model identifier.
        reference_image: The first-frame image bytes, when the request has one.
        upload_url: The presigned ``PUT`` destination the provider uploads the
            rendered video to, when the host stores outputs and the dialect
            supports it (see :mod:`exp.runtime.gateway.video.output`).
    """

    request: VideoRequest
    model_id: str
    reference_image: bytes | None = field(default=None, repr=False)
    upload_url: str | None = field(default=None, repr=False)


class VideoProviderSnapshot(ContractModel):
    """One normalized provider observation of a job.

    Attributes:
        status: The public lifecycle status.
        progress: Approximate completion percentage.
        duration_milli: Rendered length in thousandths of a second, when reported.
        content_url: The asset locator once completed.
        error_code: Public failure code for a failed job.
        error_message: Bounded provider explanation for a failed job.
        asset_lifetime_seconds: How long the provider keeps the asset, if known.
        terminal_replayable: Whether explicit provider evidence can authorize terminal replay.
            Derived by the client, never copied from the provider's JSON fields.
    """

    status: VideoStatus
    progress: int = 0
    duration_milli: int | None = None
    content_url: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    asset_lifetime_seconds: int | None = None
    terminal_replayable: bool = False


class VideoSubmitRejected(Exception):
    """The submit definitively created no job, so its failure can be classified."""

    def __init__(self, failure: GatewayFailure) -> None:
        """Retain the classified failure.

        Args:
            failure: Sanitized failure; ``failover_eligible`` says whether the
                next rung may serve.
        """
        super().__init__(failure.safe_message)
        self.failure = failure


class VideoSubmitAmbiguous(Exception):
    """The provider may have accepted the submit; it must not be dispatched again."""


class VideoPollUnavailable(Exception):
    """One poll failed transiently; the job stays open for a later poll."""


class VideoProviderClient(Protocol):
    """One provider's video job protocol over a resolved wire profile.

    Workers share clients across requests and polls. Each call owns its
    transport resources and must release them before returning or raising.
    ``dialect`` identifies the client's registry entry. A client with
    ``stores_output`` accepts a signed upload destination at submission.
    """

    dialect: str
    stores_output: bool

    def unsupported(self, request: VideoRequest, model_id: str) -> tuple[str, str] | None:
        """Return ``(param, message)`` when this model cannot render the request."""
        ...

    def submit(self, profile: GatewayWireProfile, submission: VideoSubmission) -> str:
        """Submit once and return the provider handle used by every subsequent poll.

        Raises:
            VideoSubmitRejected: No job was created. The classified failure
                determines whether another rung may serve.
            VideoSubmitAmbiguous: The provider may have accepted the job.
                Dispatching again would risk a duplicate charge.
        """
        ...

    def poll(
        self, profile: GatewayWireProfile, provider_job_id: str, *, output_stored: bool = False
    ) -> VideoProviderSnapshot:
        """Observe one job, allowing a stored output to complete without a URL.

        Raises:
            VideoPollUnavailable: The observation failed transiently. Leave
                the job open and retry the poll later.
        """
        ...

    def content(self, profile: GatewayWireProfile, content_url: str) -> VideoContentFetch:
        """Describe a completed download and scope credentials to its destination."""
        ...


def video_dialect(profile: GatewayWireProfile) -> str | None:
    """The video job dialect a resolved profile speaks, or None.

    Args:
        profile: A rung's resolved wire profile.

    Returns:
        ``veo`` on a Gemini connection with a video endpoint, ``xai_videos`` on
        an xAI-origin OpenAI-compatible connection, otherwise None.
    """
    if profile.videos_url is None:
        return None
    if profile.dialect == "gemini_generate_content":
        return VEO_DIALECT
    if profile.dialect == "openai_compatible":
        return XAI_VIDEOS_DIALECT
    return None
