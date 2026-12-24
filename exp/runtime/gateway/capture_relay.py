"""Preserve caller-facing capture facts at an outer ASGI relay.

The native collector still owns response content, eligibility, buffering and
delivery. This observer supplies only facts visible at the caller-facing hop.
Request bytes are retained in bounded chunks and handed off after the response;
JSON parsing and destination serialization stay on the native delivery worker.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Protocol, cast
from urllib.parse import unquote_plus

from exp.common.core.artifacts import JsonObject

if TYPE_CHECKING:
    from exp_gateway_native import CaptureCollector

_LOGGER = logging.getLogger(__name__)
# Twice the largest body serving accepts; a spilling collector keeps it whole.
MAXIMUM_WIRE_BYTES = 128 * 1024 * 1024
_HEADERS = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "api-key",
        "x-goog-api-key",
        "x-auth-token",
        "password",
        "passwd",
        "credential",
        "credentials",
    }
)
_QUERY = frozenset(
    {
        "key",
        "api_key",
        "apikey",
        "api-key",
        "token",
        "access_token",
        "id_token",
        "refresh_token",
        "auth",
        "authorization",
        "signature",
        "sig",
        "secret",
        "password",
        "passwd",
        "client_secret",
    }
)
_PATHS = frozenset({"/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/systemone"})
_Receive = Callable[[], Awaitable[object]]
_Send = Callable[[object], Awaitable[None]]


class _App(Protocol):
    """Minimal ASGI application contract for a byte-transparent observer."""

    async def __call__(self, scope: dict[str, object], receive: _Receive, send: _Send) -> None:
        """Serve a scope through the supplied receive and send channels."""
        ...


def _headers(raw: object) -> tuple[tuple[bytes, bytes], ...]:
    """Freeze ASGI header pairs without decoding or normalizing their values."""
    return tuple(cast("Sequence[tuple[bytes, bytes]]", raw or ()))


def redact_headers(headers: Sequence[tuple[bytes, bytes]]) -> list[list[str]]:
    """Keep ordered header names and redact the existing credential header set."""
    result: list[list[str]] = []
    for name, value in headers:
        key = name.decode("latin-1").lower()
        protected = key in _HEADERS or key.endswith(
            (
                "-secret",
                "-token",
                "-password",
                "-passwd",
                "-credential",
                "-credentials",
                "-authorization",
                "-authentication",
                "-api-key",
                "-auth",
            )
        )
        result.append([key, "<redacted>" if protected else value.decode("latin-1")])
    return result


def redact_query(query: str) -> str:
    """Redact credential query values without rewriting other encoded pairs."""
    parts: list[str] = []
    for pair in query.split("&"):
        name, sep, _ = pair.partition("=")
        key = re.sub(r"[\s-]+", "_", unquote_plus(name).strip().lower())
        protected = key in _QUERY or key.endswith(
            ("_token", "_secret", "_key", "signature", "_sig")
        )
        parts.append(f"{name}=<redacted>" if sep and protected else pair)
    return "&".join(parts)


class _WireBudget:
    """Wire-body bytes every in-flight request may retain together.

    The relay runs on one event loop, so plain integer accounting is exact.
    """

    def __init__(self, maximum_bytes: int) -> None:
        """Initialize the relay byte budget with no capacity in use."""
        self.maximum_bytes = maximum_bytes
        self.held = 0

    def reserve(self, size: int) -> bool:
        """Reserve bytes only when the entire payload fits."""
        if self.held + size > self.maximum_bytes:
            return False
        self.held += size
        return True

    def release(self, size: int) -> None:
        """Return capacity without allowing a negative balance."""
        self.held = max(0, self.held - size)


def _wall_iso(ns: int | None) -> str | None:
    """``datetime.now(UTC).isoformat()`` as of a ``time.time_ns()`` reading.

    ``datetime.now`` reads the same system clock and floors to the microsecond,
    so this is the string it would have returned at that instant.
    """
    if ns is None:
        return None
    seconds, remainder = divmod(ns, 1_000_000_000)
    return datetime.fromtimestamp(seconds, UTC).replace(microsecond=remainder // 1000).isoformat()


class _Observation:
    """Bounded caller-facing facts retained for one in-flight request."""

    def __init__(
        self,
        scope: dict[str, object],
        wire: bool,
        maximum_bytes: int,
        budget: _WireBudget | None = None,
    ) -> None:
        """Start the request clock and retain the configured wire-body limit."""
        self.scope = scope
        self.wire = wire
        self.maximum_bytes = maximum_bytes
        self.budget = budget
        self.received_at = datetime.now(UTC).isoformat()
        self.started = time.perf_counter()
        # Wall-clock nanoseconds and perf_counter readings of the first and last
        # nonempty delivery; formatted once in finish(), off the event loop.
        self.first_ns: int | None = None
        self.last_ns: int | None = None
        self.first_pc: float | None = None
        self.last_pc: float | None = None
        self.chunks: list[bytes] = []
        self.retained = 0
        self.total = 0
        self.truncated = False
        self.headers: tuple[tuple[bytes, bytes], ...] = ()
        self.request_id: str | None = None
        self.completed = False
        self.disconnected = False

    def keep(self, body: bytes) -> None:
        """Count all received bytes while retaining only a bounded prefix."""
        self.total += len(body)
        if not self.truncated:
            if self.retained + len(body) > self.maximum_bytes or (
                self.budget is not None and not self.budget.reserve(len(body))
            ):
                self.truncated = True
            else:
                self.chunks.append(body)
                self.retained += len(body)

    def release(self) -> None:
        """Return this request's retained bytes to the shared wire budget."""
        if self.budget is not None:
            self.budget.release(self.retained)
            self.retained = 0

    def delivered(self, body: bytes) -> None:
        """Record first and last nonempty body delivery without copying content.

        Runs on the event loop for every relayed chunk, so it only reads the two
        clocks; :meth:`finish` turns them into the timestamps and milliseconds.
        """
        if not body:
            return
        now_ns, now_pc = time.time_ns(), time.perf_counter()
        if self.first_ns is None:
            self.first_ns, self.first_pc = now_ns, now_pc
        self.last_ns, self.last_pc = now_ns, now_pc

    def _elapsed_ms(self, reading: float | None) -> float | None:
        """Milliseconds from the request start to a perf_counter ``reading``."""
        return None if reading is None else (reading - self.started) * 1000

    def finish(self, collector: CaptureCollector) -> None:
        """Join raw chunks and redact small metadata off the serving event loop."""
        assert self.request_id is not None
        wire: JsonObject | None = None
        if self.wire:
            query = self.scope.get("query_string", b"")
            client = self.scope.get("client")
            wire = {
                "method": str(self.scope.get("method", "")),
                "path": str(self.scope.get("path", "")),
                "query": redact_query(query.decode("latin-1") if isinstance(query, bytes) else ""),
                "headers": redact_headers(_headers(self.scope.get("headers"))),
                "body_bytes": self.total,
                "truncated": self.truncated,
                "received_at": self.received_at,
            }
            if isinstance(client, (tuple, list)) and client:
                wire["client"] = str(client[0])
        metadata: JsonObject = {
            "wire_request": wire,
            "headers": redact_headers(self.headers),
            "timing": {
                "received_at": self.received_at,
                "first_byte_at": _wall_iso(self.first_ns),
                "last_byte_at": _wall_iso(self.last_ns),
                "first_byte_ms": self._elapsed_ms(self.first_pc),
                "total_ms": self._elapsed_ms(self.last_pc),
            },
            "relay_completed": self.completed,
            "client_disconnected": self.disconnected,
        }
        collector.finish_relay(
            self.request_id, json.dumps(metadata, separators=(",", ":")), b"".join(self.chunks)
        )


class CaptureRelay:
    """Observe existing hosted wire/timing capture without owning hosted policy.

    Args:
        app: Outer caller-facing ASGI app, after presentation decorators.
        collector: Collector configured with relay_metadata=True.
        wire_capture: Existing wire capture kill switch, default false.
        wire_maximum_bytes: Retained request body bound, default 4 MiB. Up to
            128 MiB for a collector that spills to split records; serving
            itself refuses bodies above 64 MiB.
        wire_budget_bytes: Wire-body bytes all in-flight requests may retain
            together, unbounded by default. A request whose body would cross
            it keeps its facts and is marked truncated, so concurrency cannot
            multiply the per-request bound into worker memory.
    """

    def __init__(
        self,
        app: object,
        collector: CaptureCollector,
        *,
        wire_capture: bool = False,
        wire_maximum_bytes: int = 4_194_304,
        wire_budget_bytes: int | None = None,
    ) -> None:
        """Bind the native collector and the existing wire capture settings."""
        if not 1 <= wire_maximum_bytes <= MAXIMUM_WIRE_BYTES:
            raise ValueError("wire capture limit must be between 1 byte and 128 MiB")
        self.app = cast("_App", app)
        self.collector = collector
        self.wire_capture = wire_capture
        self.wire_maximum_bytes = wire_maximum_bytes
        if wire_budget_bytes is not None and wire_budget_bytes < 1:
            raise ValueError("wire capture budget must be positive")
        self.wire_budget = None if wire_budget_bytes is None else _WireBudget(wire_budget_bytes)

    async def __call__(self, scope: dict[str, object], receive: _Receive, send: _Send) -> None:
        """Forward bytes unchanged and hand metadata off only for eligible admissions."""
        if scope.get("type") != "http" or scope.get("path") not in _PATHS:
            await self.app(scope, receive, send)
            return
        observed = _Observation(scope, self.wire_capture, self.wire_maximum_bytes, self.wire_budget)

        async def receiving() -> object:
            """Observe request chunks and early disconnects without changing events."""
            event = await receive()
            if isinstance(event, dict):
                if event.get("type") == "http.disconnect" and not observed.completed:
                    observed.disconnected = True
                elif event.get("type") == "http.request" and observed.wire:
                    body = event.get("body", b"")
                    if isinstance(body, bytes):
                        observed.keep(body)
            return event

        async def sending(event: object) -> None:
            """Correlate eligible responses and time successful caller delivery."""
            if isinstance(event, dict) and event.get("type") == "http.response.start":
                observed.headers = _headers(event.get("headers"))
                request_id = next(
                    (
                        value.decode("latin-1")
                        for name, value in observed.headers
                        if name.lower() == b"x-request-id"
                    ),
                    None,
                )
                if request_id and self.collector.claim_relay(request_id):
                    observed.request_id = request_id
                else:
                    observed.chunks.clear()
                    observed.release()
            terminal = (
                isinstance(event, dict)
                and event.get("type") == "http.response.body"
                and not event.get("more_body", False)
            )
            if terminal:
                # ASGI receive may return http.disconnect as soon as send
                # completes the response, even on a healthy connection.
                observed.completed = True
            try:
                await send(event)
            except BaseException:
                observed.completed = False
                observed.disconnected = True
                raise
            if isinstance(event, dict) and event.get("type") == "http.response.body":
                body = event.get("body", b"")
                if isinstance(body, bytes):
                    observed.delivered(body)

        try:
            await self.app(scope, receiving if self.wire_capture else receive, sending)
        finally:
            if observed.request_id is not None:
                observed.disconnected |= not observed.completed
                try:
                    await asyncio.to_thread(observed.finish, self.collector)
                except Exception:  # noqa: BLE001 - observational failure must not rewrite serving.
                    _LOGGER.warning("capture.relay_failed request_id=%s", observed.request_id)
            # The collector owns its copy now; the relay's chunks are released.
            observed.chunks.clear()
            observed.release()
