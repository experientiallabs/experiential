"""Select provider transports and manage temporary event-loop lifetimes."""

from __future__ import annotations

from collections.abc import Awaitable

from exp.runtime.transport.adapter import SyncJsonTransportAdapter
from exp.runtime.transport.contracts import (
    AsyncJsonHttpTransport,
    JsonHttpTransport,
    ProviderTransport,
)
from exp.runtime.transport.httpx_transport import (
    HttpxAsyncJsonTransport,
    HttpxJsonTransport,
    aclose_pooled_client,
)


def as_sync_transport(transport: JsonHttpTransport | None) -> JsonHttpTransport:
    """Use an injected blocking transport or create one HTTPX client for listing requests."""
    return transport if transport is not None else HttpxJsonTransport()


def as_async_transport(
    transport: ProviderTransport | None,
) -> AsyncJsonHttpTransport:
    """Normalize caller-injected or default transports onto the async protocol.

    Args:
        transport: Async transport, blocking transport, or ``None`` for production HTTPX.

    Returns:
        A transport implementing cancellable async request methods.
    """
    if transport is None:
        return HttpxAsyncJsonTransport()
    if isinstance(transport, JsonHttpTransport):
        return SyncJsonTransportAdapter(transport)
    return transport


async def run_then_close_pooled_client[ResultT](operation: Awaitable[ResultT]) -> ResultT:
    """Await one operation, then release the temporary loop's pooled client.

    Args:
        operation: Provider operation executed on a short-lived event loop.

    Returns:
        The completed operation result.
    """
    try:
        return await operation
    finally:
        await aclose_pooled_client()
