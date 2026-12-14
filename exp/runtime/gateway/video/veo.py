"""Google Veo video jobs over Gemini long-running prediction operations.

A submit sends ``instances`` and ``parameters`` to ``predictLongRunning``.
The returned operation name identifies the resource to poll until ``done``.
Successful renders carry a sample URI, and blocked renders incur no charge.
"""

from __future__ import annotations

import base64
from urllib.parse import urlsplit

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.video import provider_http
from exp.runtime.gateway.video.contracts import VideoContentFetch, VideoRequest, VideoStatus
from exp.runtime.gateway.video.providers import (
    VEO_DIALECT,
    VideoPollUnavailable,
    VideoProviderSnapshot,
    VideoSubmission,
    VideoSubmitAmbiguous,
)
from exp.runtime.models.providers.base import GatewayWireProfile

VEO_ASSET_LIFETIME_SECONDS = 2 * 24 * 60 * 60
"""Veo keeps generated videos for 2 days, then removes them."""


def _api_root(videos_url: str) -> str:
    """The Gemini API root (``.../v1beta``) in front of a ``/models/...`` endpoint."""
    return videos_url.split("/models/", 1)[0]


class VeoVideoClient:
    """Google Veo over the Gemini API's long-running prediction operations."""

    dialect = VEO_DIALECT
    stores_output = False

    def __init__(
        self, *, http: provider_http.HttpFactory = provider_http.default_http_factory
    ) -> None:
        """Bind the HTTP client factory.

        Args:
            http: Builds one bounded client per call; tests inject a transport.
        """
        self._http = http

    def unsupported(self, request: VideoRequest, model_id: str) -> tuple[str, str] | None:
        """Name the request field this Veo model cannot render, if any.

        Args:
            request: The canonical request.
            model_id: The exact Veo model identifier.

        Returns:
            ``(param, message)`` for the first unsupported field, or None.
        """
        resolution = request.resolution
        lite = "lite" in model_id
        renders = ("720p", "1080p") if lite else ("720p", "1080p", "4k")
        if resolution not in renders:
            sizes = "1280x720, 720x1280, 1920x1080, or 1080x1920"
            if not lite:
                sizes += ", 3840x2160, or 2160x3840"
            return "size", f"This model renders size {sizes}; {request.size} is unavailable."
        if request.seconds not in {4, 6, 8}:
            return "seconds", "This model renders 4, 6, or 8 seconds."
        if resolution != "720p" and request.seconds != 8:
            return "seconds", "This model renders 1080p and 4k video at 8 seconds only."
        return None

    def submit(self, profile: GatewayWireProfile, submission: VideoSubmission) -> str:
        """Start one prediction operation and return its operation name.

        Raises:
            VideoSubmitRejected: No operation was created.
            VideoSubmitAmbiguous: An operation may exist without a readable name.
        """
        url = profile.videos_url
        if url is None:  # pragma: no cover - the engine filters rungs without one.
            raise VideoSubmitAmbiguous("the rung has no video endpoint")
        request = submission.request
        instance: JsonObject = {"prompt": request.prompt}
        if submission.reference_image is not None and request.input_reference is not None:
            instance["image"] = {
                "inlineData": {
                    "mimeType": request.input_reference.content_type,
                    "data": base64.b64encode(submission.reference_image).decode("ascii"),
                }
            }
        body: JsonObject = {
            "instances": [instance],
            "parameters": {
                "aspectRatio": request.aspect_ratio,
                "resolution": request.resolution,
                "durationSeconds": request.seconds,
            },
        }
        accepted = provider_http.post_submit(self._http, url, dict(profile.headers), body)
        name = accepted.get("name")
        if not isinstance(name, str) or not name or "/operations/" not in name:
            raise VideoSubmitAmbiguous("the Veo acceptance named no operation")
        return name

    def poll(
        self, profile: GatewayWireProfile, provider_job_id: str, *, output_stored: bool = False
    ) -> VideoProviderSnapshot:
        """Read one operation and normalize it (Veo never uploads to host storage).

        Raises:
            VideoPollUnavailable: The poll failed transiently.
        """
        del output_stored
        url = profile.videos_url
        if url is None:  # pragma: no cover - jobs are only created on rungs with one.
            raise VideoPollUnavailable("the rung has no video endpoint")
        response = provider_http.get_poll(
            self._http, f"{_api_root(url)}/{provider_job_id}", dict(profile.headers)
        )
        vanished = provider_http.vanished_job(response)
        if vanished is not None:
            return vanished
        operation = provider_http.poll_object(response)
        if operation.get("done") is not True:
            return VideoProviderSnapshot(status=VideoStatus.IN_PROGRESS)
        error = operation.get("error")
        if isinstance(error, dict):
            return VideoProviderSnapshot(
                status=VideoStatus.FAILED,
                error_code="video_generation_failed",
                error_message=provider_http.bounded_detail(error.get("message")),
                terminal_replayable=provider_http.bounded_detail(error.get("message")) is not None,
            )
        result = operation.get("response")
        generated = result.get("generateVideoResponse") if isinstance(result, dict) else None
        samples = generated.get("generatedSamples") if isinstance(generated, dict) else None
        video = samples[0].get("video") if isinstance(samples, list) and samples else None
        uri = video.get("uri") if isinstance(video, dict) else None
        if provider_http.is_asset_url(uri):
            return VideoProviderSnapshot(
                status=VideoStatus.COMPLETED,
                progress=100,
                content_url=uri,
                asset_lifetime_seconds=VEO_ASSET_LIFETIME_SECONDS,
                terminal_replayable=True,
            )
        reasons = generated.get("raiMediaFilteredReasons") if isinstance(generated, dict) else None
        return VideoProviderSnapshot(
            status=VideoStatus.FAILED,
            error_code="content_filtered",
            error_message=(
                provider_http.bounded_detail(reasons[0])
                if isinstance(reasons, list) and reasons
                else "the provider returned no video for this request"
            ),
            terminal_replayable=(
                isinstance(reasons, list)
                and bool(reasons)
                and provider_http.bounded_detail(reasons[0]) is not None
            ),
        )

    def content(self, profile: GatewayWireProfile, content_url: str) -> VideoContentFetch:
        """Download from the sample URI, sending the key only to the API host."""
        api_host = urlsplit(profile.videos_url or "").hostname
        same_host = urlsplit(content_url).hostname == api_host
        return VideoContentFetch(
            url=content_url, headers=dict(profile.headers) if same_host else {}
        )
