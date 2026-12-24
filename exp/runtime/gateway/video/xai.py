"""xAI video jobs over the asynchronous generations API.

A submit to ``/videos/generations`` returns a ``request_id`` for polling
``/videos/{request_id}``. Completed generations provide a download URL or
upload the rendered asset directly to host storage.
"""

from __future__ import annotations

import math

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.video import provider_http
from exp.runtime.gateway.video.contracts import VideoContentFetch, VideoRequest, VideoStatus
from exp.runtime.gateway.video.providers import (
    XAI_VIDEOS_DIALECT,
    VideoPollUnavailable,
    VideoProviderSnapshot,
    VideoSubmission,
    VideoSubmitAmbiguous,
)
from exp.runtime.models.providers.base import GatewayWireProfile


def _duration_milli(value: object) -> int | None:
    """A provider-reported positive duration in seconds as thousandths, else None.

    xAI reports ``video.duration`` as a JSON number, which may be fractional.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return round(value * 1000)


class XaiVideoClient:
    """xAI Grok Imagine video over its asynchronous generation API."""

    dialect = XAI_VIDEOS_DIALECT
    stores_output = True

    def __init__(
        self, *, http: provider_http.HttpFactory = provider_http.default_http_factory
    ) -> None:
        """Bind the HTTP client factory.

        Args:
            http: Builds one bounded client per call; tests inject a transport.
        """
        self._http = http

    def unsupported(self, request: VideoRequest, model_id: str) -> tuple[str, str] | None:
        """Name the request field xAI cannot render, if any.

        A first-frame image is refused: xAI takes an image URL whose data-URL
        support is unverified, so the rung is narrowed past instead.

        Args:
            request: The canonical request.
            model_id: The exact xAI model identifier (unused; the family shares limits).

        Returns:
            ``(param, message)`` for the first unsupported field, or None.
        """
        del model_id
        if request.resolution == "4k":
            return "size", "This model renders at most 1080p; choose 1920x1080 or smaller."
        if not 1 <= request.seconds <= 15:
            return "seconds", "This model renders 1 to 15 seconds."
        if request.input_reference is not None:
            return "input_reference", "This model does not accept input_reference."
        return None

    def submit(self, profile: GatewayWireProfile, submission: VideoSubmission) -> str:
        """Start one generation and return its request id.

        Raises:
            VideoSubmitRejected: No generation was created.
            VideoSubmitAmbiguous: A generation may exist without a readable id.
        """
        url = profile.videos_url
        if url is None:  # pragma: no cover - the engine filters rungs without one.
            raise VideoSubmitAmbiguous("the rung has no video endpoint")
        request = submission.request
        body: JsonObject = {
            "model": submission.model_id,
            "prompt": request.prompt,
            "duration": request.seconds,
            "aspect_ratio": request.aspect_ratio,
            "resolution": request.resolution,
        }
        if submission.upload_url is not None:
            # xAI PUTs the raw MP4 to this URL and keeps no copy (required for
            # Zero Data Retention teams, honored for every team).
            body["output"] = {"upload_url": submission.upload_url}
        accepted = provider_http.post_submit(self._http, url, dict(profile.headers), body)
        request_id = accepted.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise VideoSubmitAmbiguous("the xAI acceptance named no request id")
        return request_id

    def poll(
        self, profile: GatewayWireProfile, provider_job_id: str, *, output_stored: bool = False
    ) -> VideoProviderSnapshot:
        """Read one generation and normalize it.

        A ``done`` generation that uploaded to host storage completes without
        a provider URL; the content route then serves the stored object.

        Raises:
            VideoPollUnavailable: The poll failed transiently.
        """
        url = profile.videos_url
        if url is None:  # pragma: no cover - jobs are only created on rungs with one.
            raise VideoPollUnavailable("the rung has no video endpoint")
        root = url.removesuffix("/videos/generations")
        response = provider_http.get_poll(
            self._http, f"{root}/videos/{provider_job_id}", dict(profile.headers)
        )
        vanished = provider_http.vanished_job(response)
        if vanished is not None:
            return vanished
        body = provider_http.poll_object(response)
        status = body.get("status")
        if status == "pending":
            return VideoProviderSnapshot(status=VideoStatus.IN_PROGRESS)
        if status != "done":
            return VideoProviderSnapshot(
                status=VideoStatus.FAILED,
                error_code="video_generation_failed",
                error_message=provider_http.bounded_detail(body.get("error"))
                or f"the provider reported {status}",
                terminal_replayable=status == "failed",
            )
        video = body.get("video")
        video_url = video.get("url") if isinstance(video, dict) else None
        duration = video.get("duration") if isinstance(video, dict) else None
        duration_milli = _duration_milli(duration)
        if output_stored:
            return VideoProviderSnapshot(
                status=VideoStatus.COMPLETED,
                progress=100,
                duration_milli=duration_milli,
                terminal_replayable=True,
            )
        if not provider_http.is_asset_url(video_url):
            return VideoProviderSnapshot(
                status=VideoStatus.FAILED,
                error_code="content_filtered",
                error_message="the provider returned no video for this request",
            )
        return VideoProviderSnapshot(
            status=VideoStatus.COMPLETED,
            progress=100,
            content_url=video_url,
            duration_milli=duration_milli,
            terminal_replayable=True,
        )

    def content(self, profile: GatewayWireProfile, content_url: str) -> VideoContentFetch:
        """Download from the presigned asset URL with no credentials."""
        del profile
        return VideoContentFetch(url=content_url)
