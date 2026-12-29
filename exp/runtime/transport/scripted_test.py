"""Tests for deterministic attempts and failure identity on scripted transports."""

from __future__ import annotations

import asyncio

import pytest

from exp.runtime.transport.contracts import ProviderTransportError
from exp.runtime.transport.scripted import (
    RecordedRequest,
    ScriptedAsyncJsonTransport,
    ScriptedJsonTransport,
)


def test_scripts_record_failed_and_unexpected_attempts_without_replacing_errors() -> None:
    """The two scripts preserve the supplied error and record an exhausted request too."""
    error = ProviderTransportError("busy", status_code=429, known_unbilled=True)
    url = "https://provider.test"
    headers = {"Idempotency-Key": "attempt"}
    blocking = ScriptedJsonTransport([error])
    asynchronous = ScriptedAsyncJsonTransport([error])

    with pytest.raises(ProviderTransportError) as caught:
        blocking.post(url, headers=headers, payload={"n": 1}, timeout_seconds=3)
    assert caught.value is error
    with pytest.raises(AssertionError, match="unexpected provider request"):
        blocking.get(url, headers={}, timeout_seconds=1)

    async def scenario() -> None:
        """Await the same two attempts with an async script."""
        with pytest.raises(ProviderTransportError) as caught:
            await asynchronous.post(url, headers=headers, payload={"n": 1}, timeout_seconds=3)
        assert caught.value is error
        with pytest.raises(AssertionError, match="unexpected provider request"):
            await asynchronous.get(url, headers={}, timeout_seconds=1)

    asyncio.run(scenario())
    headers.clear()
    assert blocking.timeouts == asynchronous.timeouts == [3, 1]
    assert (
        blocking.requests
        == asynchronous.requests
        == [
            RecordedRequest(url, {"Idempotency-Key": "attempt"}, {"n": 1}),
            RecordedRequest(url, {}, {}),
        ]
    )
