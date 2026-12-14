"""Video transport policy and provider failure classification tests."""

from __future__ import annotations

import dataclasses

import httpx
import pytest

from exp.runtime.gateway import public_egress
from exp.runtime.gateway.stream_contracts import GatewayFailureClass
from exp.runtime.gateway.video.contracts import VideoRequest
from exp.runtime.gateway.video.provider_http import default_http_factory
from exp.runtime.gateway.video.providers import (
    VideoPollUnavailable,
    VideoSubmission,
    VideoSubmitAmbiguous,
    VideoSubmitRejected,
)
from exp.runtime.gateway.video.providers_test import _VEO, Handler, _answer, _http
from exp.runtime.gateway.video.veo import VeoVideoClient
from exp.runtime.models.providers.base import GatewayWireProfile


@pytest.mark.parametrize(
    ("status", "failure_class", "failover"),
    [
        (400, GatewayFailureClass.INVALID_REQUEST, False),
        (422, GatewayFailureClass.INVALID_REQUEST, False),
        (401, GatewayFailureClass.PROVIDER_AUTHENTICATION, True),
        (402, GatewayFailureClass.PROVIDER_QUOTA, True),
        (404, GatewayFailureClass.PROVIDER_NOT_FOUND, True),
        (429, GatewayFailureClass.THROTTLED, True),
        (503, GatewayFailureClass.PROVIDER_INTERNAL, True),
    ],
)
def test_submit_rejections_are_classified_for_failover(
    status: int, failure_class: GatewayFailureClass, failover: bool
) -> None:
    """Request errors stay with the caller; rung errors fail over."""
    client = VeoVideoClient(http=_http(_answer(status, {"error": {"message": "nope"}})))
    with pytest.raises(VideoSubmitRejected) as rejected:
        client.submit(_VEO, VideoSubmission(request=VideoRequest(prompt="p"), model_id="veo"))
    assert rejected.value.failure.failure_class is failure_class
    assert rejected.value.failure.failover_eligible is failover
    if not failover:
        assert rejected.value.failure.provider_detail == "nope"


def test_an_unconnected_submit_is_a_definitive_rejection() -> None:
    """A connection that never opened sent nothing, so it may fail over."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Fail before any bytes are sent."""
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(VideoSubmitRejected) as rejected:
        VeoVideoClient(http=_http(handler)).submit(
            _VEO, VideoSubmission(request=VideoRequest(prompt="p"), model_id="veo")
        )
    assert rejected.value.failure.failover_eligible


@pytest.mark.parametrize(
    "handler",
    [
        _answer(200, {"done": False}),
        lambda request: httpx.Response(200, content=b"not json"),
    ],
)
def test_an_unreadable_acceptance_is_ambiguous(handler: Handler) -> None:
    """A 2xx without a usable operation name may still have created a job."""
    with pytest.raises(VideoSubmitAmbiguous):
        VeoVideoClient(http=_http(handler)).submit(
            _VEO, VideoSubmission(request=VideoRequest(prompt="p"), model_id="veo")
        )


@pytest.mark.parametrize("status", [429, 500, 503])
def test_transient_poll_failures_raise_for_a_retry(status: int) -> None:
    """Throttles and server errors leave the job open."""
    with pytest.raises(VideoPollUnavailable):
        VeoVideoClient(http=_http(_answer(status, {}))).poll(_VEO, "models/veo/operations/op")


_METADATA = GatewayWireProfile(
    dialect="gemini_generate_content",
    url="https://metadata.internal.example/v1beta/models/veo:streamGenerateContent",
    videos_url="https://metadata.internal.example/v1beta/models/veo:predictLongRunning",
    headers={"x-goog-api-key": "secret"},
    model_id="veo-3.1-fast-generate-preview",
)


def test_a_public_only_serve_keeps_submit_and_poll_off_a_private_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While the host serves public-only, an origin resolving to metadata is never dialled."""
    asked: list[str] = []

    def getaddrinfo(host: str, port: int, **_kwargs: object) -> list[tuple[object, ...]]:
        """Record hostname lookups and return the blocked fixture address."""
        asked.append(host)
        return [(2, 1, 6, "", ("169.254.169.254", port))]

    def connect(*_args: object, **_kwargs: object) -> None:
        """Fail if a rejected endpoint proceeds to a network connection."""
        raise AssertionError("a refused destination must never be dialled")

    monkeypatch.setattr(public_egress.socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(public_egress.httpcore.SyncBackend, "connect_tcp", connect)
    client = VeoVideoClient()
    public_egress.require_public_upstreams()
    with pytest.raises(VideoSubmitRejected) as rejected:
        client.submit(_METADATA, VideoSubmission(request=VideoRequest(prompt="p"), model_id="veo"))
    with pytest.raises(VideoPollUnavailable):
        client.poll(_METADATA, "models/veo/operations/op-1")
    assert rejected.value.failure.failure_class is GatewayFailureClass.TRANSPORT
    assert rejected.value.failure.provider_detail is None
    assert asked == ["metadata.internal.example", "metadata.internal.example"]


def test_the_standalone_default_still_reaches_a_private_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Outside a public-only serve the job client dials local and private servers as before."""
    dialled: list[tuple[str, int]] = []

    def connect(_self: object, host: str, port: int, **_kwargs: object) -> None:
        """Record the attempted endpoint and stop before opening a socket."""
        dialled.append((host, port))
        raise public_egress.httpcore.ConnectError("no server in this test")

    monkeypatch.setattr(public_egress.httpcore.SyncBackend, "connect_tcp", connect)
    local = dataclasses.replace(
        _METADATA, videos_url="http://127.0.0.1:8089/v1beta/models/veo:predictLongRunning"
    )
    with pytest.raises(VideoSubmitRejected):
        VeoVideoClient().submit(
            local, VideoSubmission(request=VideoRequest(prompt="p"), model_id="veo")
        )
    assert dialled == [("127.0.0.1", 8089)]


@pytest.mark.parametrize("public_only", [False, True])
def test_the_job_client_ignores_environment_proxies(
    monkeypatch: pytest.MonkeyPatch, public_only: bool
) -> None:
    """Under either policy, an ambient proxy never carries a provider job call."""
    monkeypatch.setenv("HTTPS_PROXY", "http://10.0.0.1:3128")
    if public_only:
        public_egress.require_public_upstreams()
    with default_http_factory() as client:
        assert client.trust_env is False
        assert client.follow_redirects is False
        assert client._mounts == {}
        assert isinstance(client._transport, public_egress.PublicOnlyTransport) is public_only
