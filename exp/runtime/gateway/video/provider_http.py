"""Shared synchronous HTTP transport and response handling for video providers."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import TypeGuard

import httpx

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.public_egress import provider_client
from exp.runtime.gateway.stream_contracts import GatewayFailure, GatewayFailureClass
from exp.runtime.gateway.video.contracts import VideoStatus
from exp.runtime.gateway.video.providers import (
    VideoPollUnavailable,
    VideoProviderSnapshot,
    VideoSubmitAmbiguous,
    VideoSubmitRejected,
)

_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
_MAXIMUM_DETAIL_CHARACTERS = 240

HttpFactory = Callable[[], httpx.Client]


def default_http_factory() -> httpx.Client:
    """Build one bounded synchronous HTTP client for provider job calls.

    While the gateway serves with ``public_upstreams_only`` it holds the
    native transport's public HTTPS destination policy; otherwise it may reach
    local or private servers. It never honors environment proxies or follows
    redirects.
    """
    return provider_client(timeout=_TIMEOUT)


def bounded_detail(text: object) -> str | None:
    """Collapse one provider explanation to a bounded single line, or None."""
    if not isinstance(text, str):
        return None
    collapsed = " ".join(text.split())
    return collapsed[:_MAXIMUM_DETAIL_CHARACTERS] or None


def _provider_message(response: httpx.Response) -> str | None:
    """Read the provider's error sentence from a JSON error body, if any."""
    try:
        body = response.json()
    except ValueError:
        return None
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            return bounded_detail(error.get("message"))
        if isinstance(error, str):
            return bounded_detail(error)
        return bounded_detail(body.get("message"))
    return None


def rejection_failure(response: httpx.Response) -> GatewayFailure:
    """Classify one non-success submit answer for failover.

    A client error about the request itself (400, 413, 422) is the caller's
    to fix and never fails over; account, credential, routing, throttle, and
    server failures are the rung's and fail over to the next rung.

    Args:
        response: The provider's non-2xx answer.

    Returns:
        The sanitized failure.
    """
    status = response.status_code
    detail = _provider_message(response)
    if status in {400, 413, 422}:
        return GatewayFailure(
            failure_class=GatewayFailureClass.INVALID_REQUEST,
            safe_message="the video provider rejected the request",
            provider_detail=detail,
        )
    classes = {
        401: GatewayFailureClass.PROVIDER_AUTHENTICATION,
        402: GatewayFailureClass.PROVIDER_QUOTA,
        403: GatewayFailureClass.PROVIDER_AUTHENTICATION,
        404: GatewayFailureClass.PROVIDER_NOT_FOUND,
        429: GatewayFailureClass.THROTTLED,
    }
    return GatewayFailure(
        failure_class=classes.get(status, GatewayFailureClass.PROVIDER_INTERNAL),
        safe_message=f"the video provider answered HTTP {status}",
        failover_eligible=True,
    )


def post_submit(
    http: HttpFactory, url: str, headers: dict[str, str], body: JsonObject
) -> JsonObject:
    """POST one job submit and return the parsed acceptance body.

    Raises:
        VideoSubmitRejected: The provider answered without creating a job, or
            the connection never opened (nothing was sent).
        VideoSubmitAmbiguous: The request may have reached the provider but no
            readable acceptance came back.
    """
    try:
        with http() as client:
            response = client.post(url, headers=headers, content=json.dumps(body))
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        raise VideoSubmitRejected(
            GatewayFailure(
                failure_class=GatewayFailureClass.TRANSPORT,
                safe_message="the video provider could not be reached",
                failover_eligible=True,
            )
        ) from exc
    except httpx.HTTPError as exc:
        raise VideoSubmitAmbiguous("the video provider did not answer the submit") from exc
    if not response.is_success:
        raise VideoSubmitRejected(rejection_failure(response))
    try:
        parsed = response.json()
    except ValueError as exc:
        raise VideoSubmitAmbiguous("the video provider's acceptance was unreadable") from exc
    if not isinstance(parsed, dict):
        raise VideoSubmitAmbiguous("the video provider's acceptance was not an object")
    return parsed


def get_poll(http: HttpFactory, url: str, headers: dict[str, str]) -> httpx.Response:
    """GET one job status, mapping transient failures to a retryable error.

    Raises:
        VideoPollUnavailable: Transport failure, throttle, or server error.
    """
    try:
        with http() as client:
            response = client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        raise VideoPollUnavailable("the video provider could not be polled") from exc
    if response.status_code == 429 or response.status_code >= 500:
        raise VideoPollUnavailable(f"the video provider answered HTTP {response.status_code}")
    return response


def poll_object(response: httpx.Response) -> JsonObject:
    """Parse one poll body, treating an unreadable body as transient.

    Raises:
        VideoPollUnavailable: The body is not a JSON object.
    """
    try:
        parsed = response.json()
    except ValueError as exc:
        raise VideoPollUnavailable("the video provider's status was unreadable") from exc
    if not isinstance(parsed, dict):
        raise VideoPollUnavailable("the video provider's status was not an object")
    return parsed


def vanished_job(response: httpx.Response) -> VideoProviderSnapshot | None:
    """Map a poll for a job the provider no longer knows to a failed snapshot."""
    if response.status_code in {404, 410}:
        return VideoProviderSnapshot(
            status=VideoStatus.FAILED,
            error_code="video_not_found",
            error_message="the provider no longer has this video job",
        )
    if not response.is_success:
        raise VideoPollUnavailable(f"the video provider answered HTTP {response.status_code}")
    return None


def is_asset_url(value: object) -> TypeGuard[str]:
    """Whether one provider-reported asset locator is an absolute HTTP(S) URL.

    The scheme and destination are enforced where the bytes are fetched: the
    data plane's upstream address policy admits only public HTTPS hosts on a
    hosted gateway.
    """
    return isinstance(value, str) and value.startswith(("https://", "http://"))
