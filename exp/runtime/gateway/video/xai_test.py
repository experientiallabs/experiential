"""Tests for xAI video jobs over scripted HTTP transports."""

from __future__ import annotations

import json

import httpx
import pytest

from exp.runtime.gateway.video.contracts import VideoReferenceImage, VideoRequest, VideoStatus
from exp.runtime.gateway.video.providers import VideoSubmission
from exp.runtime.gateway.video.providers_test import _XAI, _answer, _http
from exp.runtime.gateway.video.xai import XaiVideoClient


def test_xai_submit_poll_and_content() -> None:
    """Check the xAI generation payload, completion duration and keyless download."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Accept the submit, then report the finished generation."""
        seen.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"request_id": "req-1"})
        return httpx.Response(
            200,
            json={"status": "done", "video": {"url": "https://vidgen.x.ai/a.mp4", "duration": 5}},
        )

    client = XaiVideoClient(http=_http(handler))
    request = VideoRequest(prompt="p", seconds=6, size="1280x720")
    assert (
        client.submit(_XAI, VideoSubmission(request=request, model_id="grok-imagine-video"))
        == "req-1"
    )
    assert json.loads(seen[0].content) == {
        "model": "grok-imagine-video",
        "prompt": "p",
        "duration": 6,
        "aspect_ratio": "16:9",
        "resolution": "720p",
    }
    snapshot = client.poll(_XAI, "req-1")
    assert str(seen[1].url) == "https://api.x.ai/v1/videos/req-1"
    assert (snapshot.status, snapshot.duration_milli) == (VideoStatus.COMPLETED, 5_000)
    assert client.content(_XAI, "https://vidgen.x.ai/a.mp4").headers == {}


@pytest.mark.parametrize(
    ("payload", "status", "code"),
    [
        ({"status": "pending"}, VideoStatus.IN_PROGRESS, None),
        ({"status": "failed", "error": "moderated"}, VideoStatus.FAILED, "video_generation_failed"),
        ({"status": "expired"}, VideoStatus.FAILED, "video_generation_failed"),
        ({"status": "done", "video": {"url": None}}, VideoStatus.FAILED, "content_filtered"),
    ],
)
def test_xai_poll_shapes(payload: object, status: VideoStatus, code: str | None) -> None:
    """Pending, failed, expired, and URL-less generations normalize."""
    snapshot = XaiVideoClient(http=_http(_answer(200, payload))).poll(_XAI, "req")
    assert (snapshot.status, snapshot.error_code) == (status, code)
    assert snapshot.terminal_replayable is (
        isinstance(payload, dict) and payload.get("status") == "failed"
    )


@pytest.mark.parametrize("payload", [{}, {"status": "unknown"}, {"status": "expired"}])
def test_xai_missing_or_expired_status_cannot_assert_terminal_replay(
    payload: dict[str, object],
) -> None:
    """Only the client parser can establish terminal evidence; a JSON flag has no authority."""
    snapshot = XaiVideoClient(
        http=_http(_answer(200, {**payload, "terminal_replayable": True}))
    ).poll(_XAI, "req")
    assert snapshot.status is VideoStatus.FAILED  # Ordinary failure normalization is unchanged.
    assert not snapshot.terminal_replayable


def test_xai_submit_names_the_host_upload_url_only_when_given() -> None:
    """A host upload destination rides ``output.upload_url``; none adds no ``output``."""
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record each submit body and accept it."""
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"request_id": f"req-{len(bodies)}"})

    client = XaiVideoClient(http=_http(handler))
    request = VideoRequest(prompt="p", seconds=4, size="854x480")
    upload = "https://bucket.example/put/video_1.mp4?sig=abc"
    client.submit(
        _XAI, VideoSubmission(request=request, model_id="grok-imagine-video", upload_url=upload)
    )
    client.submit(_XAI, VideoSubmission(request=request, model_id="grok-imagine-video"))
    assert bodies[0]["output"] == {"upload_url": upload}
    assert "output" not in bodies[1]
    assert type(bodies[0]["duration"]) is int


def test_xai_reports_a_fractional_duration_in_thousandths() -> None:
    """Check xAI's ``video.duration`` is a JSON number; 4.04 s bills 4,040 milliseconds."""
    payload = {"status": "done", "video": {"url": "https://vidgen.x.ai/a.mp4", "duration": 4.04}}
    snapshot = XaiVideoClient(http=_http(_answer(200, payload))).poll(_XAI, "req")
    assert (snapshot.status, snapshot.duration_milli) == (VideoStatus.COMPLETED, 4_040)


@pytest.mark.parametrize("duration", [0, -1, True, "5", None])
def test_xai_ignores_an_unusable_duration(duration: object) -> None:
    """A missing, non-numeric, or non-positive duration bills the requested seconds."""
    payload = {
        "status": "done",
        "video": {"url": "https://vidgen.x.ai/a.mp4", "duration": duration},
    }
    snapshot = XaiVideoClient(http=_http(_answer(200, payload))).poll(_XAI, "req")
    assert snapshot.duration_milli is None


def test_an_uploaded_xai_generation_completes_without_a_provider_url() -> None:
    """With the video in host storage, ``done`` completes even with no ``video.url``."""
    payload = {"status": "done", "video": {"duration": 4}}
    client = XaiVideoClient(http=_http(_answer(200, payload)))
    stored = client.poll(_XAI, "req", output_stored=True)
    assert (stored.status, stored.content_url, stored.duration_milli) == (
        VideoStatus.COMPLETED,
        None,
        4_000,
    )
    assert client.poll(_XAI, "req").status is VideoStatus.FAILED
    failed = client.poll(_XAI, "req", output_stored=False)
    assert failed.error_code == "content_filtered"
    rejected = XaiVideoClient(http=_http(_answer(200, {"status": "failed", "error": "x"})))
    assert rejected.poll(_XAI, "req", output_stored=True).status is VideoStatus.FAILED


def test_xai_refuses_a_reference_image_and_4k() -> None:
    """Unverified image input and out-of-range output are narrowed past."""
    client = XaiVideoClient()
    image = VideoReferenceImage(content_type="image/png", bytes=1, sha256="a" * 64)
    reason = client.unsupported(VideoRequest(prompt="p", input_reference=image), "grok")
    assert reason is not None and reason[0] == "input_reference"
    reason = client.unsupported(VideoRequest(prompt="p", size="3840x2160"), "grok")
    assert reason is not None and reason[0] == "size"
    assert client.unsupported(VideoRequest(prompt="p", seconds=16), "grok") is not None
