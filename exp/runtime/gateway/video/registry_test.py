"""Exercise each registered provider through the shared video job protocol."""

from __future__ import annotations

import httpx
import pytest

from exp.runtime.gateway.video.contracts import VideoRequest, VideoStatus
from exp.runtime.gateway.video.providers import (
    VideoPollUnavailable,
    VideoProviderClient,
    VideoSubmission,
    VideoSubmitAmbiguous,
    video_dialect,
)
from exp.runtime.gateway.video.providers_test import _VEO, _XAI
from exp.runtime.gateway.video.registry import default_video_clients
from exp.runtime.models.providers.base import GatewayWireProfile


def test_only_xai_stores_output() -> None:
    """Veo never uploads to a caller URL and xAI does."""
    clients = default_video_clients()
    assert {key: client.stores_output for key, client in clients.items()} == {
        "veo": False,
        "xai_videos": True,
    }


@pytest.mark.parametrize("profile", [_VEO, _XAI], ids=["veo", "xai"])
def test_each_video_client_closes_failed_requests_and_treats_only_polls_as_retryable(
    profile: GatewayWireProfile,
) -> None:
    """A lost submit is ambiguous, while a lost poll leaves the job open."""
    requests: list[str] = []
    sessions: list[httpx.Client] = []

    def handle(request: httpx.Request) -> httpx.Response:
        """Lose both replies, then report that the job no longer exists."""
        requests.append(request.method)
        if len(requests) < 3:
            raise httpx.ReadTimeout("lost reply", request=request)
        return httpx.Response(410)

    def http() -> httpx.Client:
        """Retain each session so its lifetime can be verified."""
        session = httpx.Client(transport=httpx.MockTransport(handle))
        sessions.append(session)
        return session

    dialect = video_dialect(profile)
    assert dialect is not None
    client: VideoProviderClient = default_video_clients(http=http)[dialect]
    assert client.dialect == dialect
    submission = VideoSubmission(request=VideoRequest(prompt="p"), model_id=profile.model_id)
    assert client.unsupported(submission.request, submission.model_id) is None
    with pytest.raises(VideoSubmitAmbiguous):
        client.submit(profile, submission)
    with pytest.raises(VideoPollUnavailable):
        client.poll(profile, "operations/known")
    missing = client.poll(profile, "operations/known")
    assert (missing.status, missing.error_code) == (VideoStatus.FAILED, "video_not_found")
    assert requests == ["POST", "GET", "GET"]
    assert len(sessions) == len(requests)
    assert all(session.is_closed for session in sessions)
