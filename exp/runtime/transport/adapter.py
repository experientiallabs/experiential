"""Run blocking provider HTTP requests off the event loop under one deadline."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping

from exp.common.core.artifacts import JsonObject
from exp.runtime.transport.contracts import JsonHttpResponse, JsonHttpTransport, RequestDeadline


class SyncJsonTransportAdapter:
    """Bound the wait for a blocking transport, including time queued for a worker.

    Cancellation or timeout stops the wait. A worker already performing I/O can still
    finish and incur a charge. The owning retry loop tracks that uncertain outcome.
    """

    def __init__(self, transport: JsonHttpTransport) -> None:
        """Bind one blocking transport without executing it on the event loop.

        Args:
            transport: Blocking JSON transport to run in the default worker pool.
        """
        self._transport = transport

    async def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Run one sync GET off-loop and bound the caller's wait.

        Args:
            url: Absolute provider endpoint URL.
            headers: Provider request headers.
            timeout_seconds: Maximum time the async caller waits.

        Returns:
            The decoded transport response.
        """
        deadline = RequestDeadline.after(timeout_seconds)

        def dispatch() -> JsonHttpResponse:
            """Recheck the original deadline after the worker leaves its queue."""
            return self._transport.get(
                url, headers=headers, timeout_seconds=deadline.attempt_timeout()
            )

        operation = asyncio.to_thread(dispatch)
        return await asyncio.wait_for(operation, timeout=timeout_seconds)

    async def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: JsonObject,
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Run one sync POST off-loop and bound the caller's wait.

        Args:
            url: Absolute provider endpoint URL.
            headers: Provider request headers.
            payload: Complete JSON request body.
            timeout_seconds: Maximum time the async caller waits.

        Returns:
            The decoded transport response.
        """
        deadline = RequestDeadline.after(timeout_seconds)

        def dispatch() -> JsonHttpResponse:
            """Do not start paid work whose deadline expired while queued."""
            return self._transport.post(
                url,
                headers=headers,
                payload=payload,
                timeout_seconds=deadline.attempt_timeout(),
            )

        operation = asyncio.to_thread(dispatch)
        return await asyncio.wait_for(operation, timeout=timeout_seconds)
