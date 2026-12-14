"""Tests for transport selection and short-lived event-loop cleanup."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.transport import httpx_transport
from exp.runtime.transport.contracts import AsyncJsonHttpTransport, JsonHttpResponse
from exp.runtime.transport.factory import (
    as_async_transport,
    as_sync_transport,
    run_then_close_pooled_client,
)
from exp.runtime.transport.httpx_transport import HttpxAsyncJsonTransport, HttpxJsonTransport
from exp.runtime.transport.scripted import ScriptedAsyncJsonTransport, ScriptedJsonTransport


def test_blocking_and_async_implementations_share_one_attempt_contract() -> None:
    """Exercise GET, POST and refusal metadata through the provider's async interface."""
    url = "https://provider.test/v1"
    headers = {"Authorization": "Bearer fixture", "Idempotency-Key": "exact"}
    payload: JsonObject = {"input": ["café", 1], "stream": False}
    listed = JsonHttpResponse(200, {"data": []})
    refused = JsonHttpResponse(429, {"error": {"code": "busy"}}, retry_after_seconds=3)
    attempts: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        """Check the exact HTTPX request and serve the same answers as the scripts."""
        attempts.append(request.method)
        assert request.url == url
        assert all(request.headers[name] == value for name, value in headers.items())
        if request.method == "GET":
            assert not request.content
            return httpx.Response(200, json=listed.body)
        assert request.content == '{"input":["café",1],"stream":false}'.encode()
        return httpx.Response(429, json=refused.body, headers={"Retry-After": "3"})

    async def exercise(transport: AsyncJsonHttpTransport) -> None:
        """Verify each request returns one decoded status with no implicit retries."""
        assert await transport.get(url, headers=headers, timeout_seconds=2) == listed
        assert (
            await transport.post(url, headers=headers, payload=payload, timeout_seconds=2)
            == refused
        )

    async def scenario() -> None:
        """Exercise both blocking implementations off-loop and both async ones directly."""
        script = ScriptedJsonTransport([listed, refused])
        async_script = ScriptedAsyncJsonTransport([listed, refused])
        assert as_sync_transport(script) is script
        assert as_async_transport(async_script) is async_script
        await exercise(as_async_transport(script))
        await exercise(as_async_transport(async_script))
        assert script.requests == async_script.requests
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            await exercise(as_async_transport(HttpxJsonTransport(client)))
            assert not client.is_closed
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client_async:
            await run_then_close_pooled_client(
                exercise(as_async_transport(HttpxAsyncJsonTransport(client_async)))
            )
            assert not client_async.is_closed

    asyncio.run(scenario())
    assert attempts == ["GET", "POST", "GET", "POST"]


def test_run_then_close_pooled_client_returns_result_and_closes() -> None:
    """The sync-entry wrapper yields the operation result and releases the pool."""
    observed: list[httpx.AsyncClient] = []

    async def operation() -> str:
        """Touch the pooled client and return a sentinel result."""
        observed.append(httpx_transport._pooled_client())
        return "done"

    result = asyncio.run(run_then_close_pooled_client(operation()))
    assert result == "done"
    assert observed[0].is_closed


def test_temporary_loop_closes_the_pool_on_cancellation() -> None:
    """Cleanup must release the short-lived pool without replacing cancellation."""
    observed: list[httpx.AsyncClient] = []
    cancellation = asyncio.CancelledError()

    async def operation() -> None:
        """Cancel while the temporary loop has a live pool."""
        observed.append(httpx_transport._pooled_client())
        raise cancellation

    with pytest.raises(asyncio.CancelledError) as caught:
        asyncio.run(run_then_close_pooled_client(operation()))
    assert caught.value is cancellation
    assert observed[0].is_closed
