"""Tests for Google Veo video jobs over scripted HTTP transports."""

from __future__ import annotations

import base64
import json

import httpx
import pytest

from exp.runtime.gateway.video.contracts import VideoReferenceImage, VideoRequest, VideoStatus
from exp.runtime.gateway.video.providers import VideoSubmission
from exp.runtime.gateway.video.providers_test import _VEO, _answer, _http
from exp.runtime.gateway.video.veo import VEO_ASSET_LIFETIME_SECONDS, VeoVideoClient


def test_veo_submit_speaks_predict_long_running_with_an_inline_frame() -> None:
    """The submit carries the prompt, inline image, and Veo's parameter names."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record and accept."""
        seen.append(request)
        return httpx.Response(200, json={"name": "models/veo/operations/op-1"})

    image = b"\x89PNGframe"
    request = VideoRequest(
        prompt="a boat",
        seconds=6,
        size="720x1280",
        input_reference=VideoReferenceImage(
            content_type="image/png", bytes=len(image), sha256="a" * 64
        ),
    )
    client = VeoVideoClient(http=_http(handler))
    handle = client.submit(
        _VEO, VideoSubmission(request=request, model_id="veo", reference_image=image)
    )
    assert handle == "models/veo/operations/op-1"
    (sent,) = seen
    assert str(sent.url) == _VEO.videos_url
    assert sent.headers["x-goog-api-key"] == "secret"
    assert json.loads(sent.content) == {
        "instances": [
            {
                "prompt": "a boat",
                "image": {
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": base64.b64encode(image).decode(),
                    }
                },
            }
        ],
        "parameters": {"aspectRatio": "9:16", "resolution": "720p", "durationSeconds": 6},
    }


def test_veo_polls_normalize_every_terminal_shape() -> None:
    """Running, completed, failed, filtered, and vanished operations map to statuses."""
    root = "https://generativelanguage.googleapis.com/v1beta"
    cases: list[tuple[int, object, VideoStatus, str | None]] = [
        (200, {"done": False}, VideoStatus.IN_PROGRESS, None),
        (
            200,
            {"done": True, "error": {"message": "boom"}},
            VideoStatus.FAILED,
            "video_generation_failed",
        ),
        (
            200,
            {
                "done": True,
                "response": {"generateVideoResponse": {"raiMediaFilteredReasons": ["x"]}},
            },
            VideoStatus.FAILED,
            "content_filtered",
        ),
        (404, {"error": {"message": "gone"}}, VideoStatus.FAILED, "video_not_found"),
    ]
    for status, payload, expected, code in cases:
        seen: list[str] = []

        def handler(
            request: httpx.Request,
            status: int = status,
            payload: object = payload,
            seen: list[str] = seen,
        ) -> httpx.Response:
            """Record the poll URL and answer the case."""
            seen.append(str(request.url))
            return httpx.Response(status, json=payload)

        snapshot = VeoVideoClient(http=_http(handler)).poll(_VEO, "models/veo/operations/op-1")
        assert seen == [f"{root}/models/veo/operations/op-1"]
        assert (snapshot.status, snapshot.error_code) == (expected, code)
        assert snapshot.terminal_replayable is (status == 200 and expected is VideoStatus.FAILED)
    sample = {"video": {"uri": f"{root}/files/abc:download?alt=media"}}
    done = {"done": True, "response": {"generateVideoResponse": {"generatedSamples": [sample]}}}
    snapshot = VeoVideoClient(http=_http(_answer(200, done))).poll(
        _VEO, "models/veo/operations/op-1"
    )
    assert snapshot.status is VideoStatus.COMPLETED
    assert snapshot.terminal_replayable
    assert snapshot.content_url == sample["video"]["uri"]
    assert snapshot.asset_lifetime_seconds == VEO_ASSET_LIFETIME_SECONDS


def test_veo_sends_its_key_only_to_its_own_api_host() -> None:
    """A sample on the API host carries the key; any other host gets no credential."""
    client = VeoVideoClient()
    own = client.content(_VEO, "https://generativelanguage.googleapis.com/v1beta/files/x")
    assert own.headers == {"x-goog-api-key": "secret"}
    assert client.content(_VEO, "https://storage.example.com/x.mp4").headers == {}


@pytest.mark.parametrize(
    ("request_fields", "param"),
    [
        ({"size": "854x480"}, "size"),
        ({"seconds": 5}, "seconds"),
        ({"seconds": 4, "size": "1920x1080"}, "seconds"),
    ],
)
def test_veo_refuses_what_it_cannot_render(request_fields: dict[str, object], param: str) -> None:
    """Resolutions and durations outside Veo's grid name the field."""
    request = VideoRequest.model_validate({"prompt": "p", **request_fields})
    reason = VeoVideoClient().unsupported(request, "veo-3.1")
    assert reason is not None and reason[0] == param


def test_veo_lite_renders_no_4k() -> None:
    """The Lite model tops out at 1080p."""
    request = VideoRequest(prompt="p", seconds=8, size="3840x2160")
    assert VeoVideoClient().unsupported(request, "veo-3.1-generate-preview") is None
    reason = VeoVideoClient().unsupported(request, "veo-3.1-lite-generate-preview")
    assert reason is not None and reason[0] == "size"


def test_veo_sends_duration_seconds_as_a_json_number() -> None:
    """Google rejects a string ``durationSeconds``; the wire carries an integer."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the submit and accept it."""
        seen.append(request)
        return httpx.Response(200, json={"name": "models/veo/operations/op-1"})

    client = VeoVideoClient(http=_http(handler))
    request = VideoRequest(prompt="p", seconds=4, size="1280x720")
    client.submit(_VEO, VideoSubmission(request=request, model_id="veo-3.1-lite-generate-preview"))
    parameters = json.loads(seen[0].content)["parameters"]
    assert parameters["durationSeconds"] == 4
    assert type(parameters["durationSeconds"]) is int
