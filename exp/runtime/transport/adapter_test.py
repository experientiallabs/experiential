"""Tests for blocking provider requests queued from the event loop."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from types import SimpleNamespace

import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.transport import contracts
from exp.runtime.transport.adapter import SyncJsonTransportAdapter
from exp.runtime.transport.contracts import JsonHttpResponse, ProviderDeadlineExceeded
from exp.runtime.transport.scripted import ScriptedJsonTransport


@pytest.mark.parametrize("method", ["get", "post"])
@pytest.mark.parametrize("queued_seconds", [0.4, 1.1])
def test_sync_transport_queue_consumes_the_original_deadline(
    monkeypatch: pytest.MonkeyPatch, method: str, queued_seconds: float
) -> None:
    """A queued sync dispatch gets only remaining time and cannot start after expiry."""
    clock = SimpleNamespace(now=10.0)
    timeouts: list[float] = []
    wire = ScriptedJsonTransport()

    def dispatch(
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_seconds: float,
        payload: JsonObject | None = None,
    ) -> JsonHttpResponse:
        """Record actual dispatch only after the adapter admits its queued work."""
        del url, headers, payload
        timeouts.append(timeout_seconds)
        return JsonHttpResponse(200, {"ok": True})

    async def queued[**P](
        function: Callable[P, JsonHttpResponse], *args: P.args, **kwargs: P.kwargs
    ) -> JsonHttpResponse:
        """Run the worker after a deterministic delay without sleeping in the test."""
        clock.now += queued_seconds
        return function(*args, **kwargs)

    monkeypatch.setattr(contracts, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(asyncio, "to_thread", queued)
    monkeypatch.setattr(wire, method, dispatch)
    adapter = SyncJsonTransportAdapter(wire)

    async def scenario() -> JsonHttpResponse:
        """Exercise the public adapter entrypoint with a one-second total bound."""
        if method == "get":
            return await adapter.get("https://provider.test", headers={}, timeout_seconds=1.0)
        return await adapter.post(
            "https://provider.test", headers={}, payload={}, timeout_seconds=1.0
        )

    if queued_seconds > 1:
        with pytest.raises(ProviderDeadlineExceeded):
            asyncio.run(scenario())
        assert timeouts == []
    else:
        assert asyncio.run(scenario()).status_code == 200
        assert timeouts == pytest.approx([1.0 - queued_seconds])
