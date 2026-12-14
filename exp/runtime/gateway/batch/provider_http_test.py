"""Test the batch HTTP destination policy and provider error handling."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from exp.runtime.gateway.batch.contracts import BatchSubmitError
from exp.runtime.gateway.batch.provider_http import (
    batch_http_client,
    created_batch_id,
    provider_error_detail,
    require_exact_host,
)
from exp.runtime.gateway.batch.providers import AmbiguousProviderResponse

ANTHROPIC_HOST = "api.anthropic.com"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(502, text="<html>Bad gateway</html>"),
        httpx.Response(400, json={"error": {"type": "invalid_request_error"}}),
        httpx.Response(400, json={"error": {"message": "   "}}),
        httpx.Response(400, json=["not", "an", "object"]),
    ],
)
def test_provider_error_without_a_message_stays_status_only(response: httpx.Response) -> None:
    """Bodies that are not JSON or carry no message string add nothing."""
    assert provider_error_detail(response) is None


def test_provider_error_detail_drops_control_characters() -> None:
    """Terminal escapes and NULs in an upstream message never pass through."""
    detail = provider_error_detail(
        httpx.Response(400, json={"error": {"message": "bad\x1b[31m model\x00 id\r\n\ttry again"}})
    )
    assert detail == "bad[31m model id try again"


def test_provider_error_detail_is_bounded() -> None:
    """A runaway provider message is cut at the detail limit."""
    detail = provider_error_detail(httpx.Response(400, json={"error": {"message": "x" * 1000}}))
    assert detail == "x" * 400


@pytest.mark.parametrize(
    "url",
    [
        "http://api.anthropic.com/x",
        "https://api.anthropic.com.evil.example/x",
        "https://evil.example@api.anthropic.com/x",
        "https://api.anthropic.com:8443/x",
    ],
)
def test_require_exact_host_rejects_spoof_shapes(url: str) -> None:
    """Scheme, suffix, userinfo, and port spoofs are all refused."""
    with pytest.raises(BatchSubmitError, match="outside"):
        require_exact_host(url, ANTHROPIC_HOST)


def test_require_exact_host_accepts_the_exact_authority() -> None:
    """The exact https host with the default port passes unchanged."""
    url = f"https://{ANTHROPIC_HOST}/v1/results?page=1"
    assert require_exact_host(url, ANTHROPIC_HOST) == url


@pytest.mark.parametrize(
    "response", [httpx.Response(200, text="broken"), httpx.Response(200, json=[])]
)
def test_unreadable_create_response_is_ambiguous(response: httpx.Response) -> None:
    """A successful status without a readable object leaves dispatch uncertain."""
    with pytest.raises(AmbiguousProviderResponse):
        created_batch_id(response)


def test_missing_batch_id_is_a_submission_error() -> None:
    """A creation object must carry a nonempty batch ID."""
    with pytest.raises(BatchSubmitError, match="returned no batch id"):
        created_batch_id(httpx.Response(200, json={"id": ""}))


def test_batch_http_client_does_not_follow_redirects() -> None:
    """Close the bounded session without following a returned redirect."""
    seen: list[httpx.URL] = []

    def redirect(request: httpx.Request) -> httpx.Response:
        """Offer an off-host redirect on every request."""
        seen.append(request.url)
        return httpx.Response(302, headers={"location": "https://other.example/"})

    async def fetch() -> None:
        """Read one response within the adapter's session scope."""
        async with batch_http_client(httpx.MockTransport(redirect)) as client:
            assert client.timeout == httpx.Timeout(120.0)
            response = await client.get("https://provider.example/")
            assert response.status_code == 302
        assert client.is_closed

    asyncio.run(fetch())
    assert seen == [httpx.URL("https://provider.example/")]
