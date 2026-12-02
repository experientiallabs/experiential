"""A small typed client for the public trace, session and request-log API.

The client speaks only the documented organization API (the Management API's "Sessions and
traces" and "Request log" routes) with one organization API key. It owns transport concerns:
bearer authentication, retries of rate-limited (429) and temporarily unavailable (503) reads
that honor ``Retry-After``, and one typed error for every refusal. It does not know how the key
was obtained; the command layer resolves that.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Final
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from exp.common.core.artifacts import JsonObject

DEFAULT_TIMEOUT_SECONDS: Final = 60.0
DEFAULT_MAX_RETRIES: Final = 3
# The API's contract for its per-organization read limit: wait Retry-After, retry once, then fail.
DEFAULT_RATE_LIMIT_RETRIES: Final = 1
# A server asking for a longer pause than this is treated as a failure the caller should see.
MAX_RETRY_WAIT_SECONDS: Final = 60.0
_BACKOFF_BASE_SECONDS: Final = 1.0
_RETRYABLE_STATUSES: Final = frozenset({429, 503})
# 503 codes that describe the deployment, not a transient condition: retrying cannot help.
_PERMANENT_UNAVAILABLE_CODES: Final = frozenset({"search_unavailable", "observability_unavailable"})
_USER_AGENT: Final = "exp-traces"

type QueryValue = str | int | Sequence[str]
type Query = Mapping[str, QueryValue | None]


class PlatformApiError(Exception):
    """The Platform API refused a request or could not be reached.

    Attributes:
        status: HTTP status, or ``None`` when no response arrived.
        code: The envelope's stable machine reason, when the route defines one.
        message: The envelope's human-readable message, or a transport description.
        action: The envelope's stable remediation action, when present.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        action: str | None = None,
    ) -> None:
        """Record one refusal.

        Args:
            message: Human-readable explanation from the API or the transport.
            status: HTTP status, or ``None`` when no response arrived.
            code: Stable machine reason from the error envelope.
            action: Stable remediation action from the error envelope.
        """
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.action = action

    def describe(self) -> str:
        """Return one line naming the message, the status and the code."""
        facts = [f"HTTP {self.status}"] if self.status is not None else []
        if self.code:
            facts.append(f"code {self.code}")
        suffix = f" ({', '.join(facts)})" if facts else ""
        return f"{self.message}{suffix}"


class _ErrorEnvelope(BaseModel):
    """The Platform error envelope on every ``/api`` route.

    Attributes:
        error: Human-readable message.
        code: Stable machine reason, when the route defines one.
        action: Stable remediation action, when the route defines one.
    """

    model_config = ConfigDict(extra="ignore")

    error: str
    code: str | None = None
    action: str | None = None


class Whoami(BaseModel):
    """The organization an API key belongs to (``GET /api/whoami``).

    Attributes:
        org_id: Organization id every org-scoped route needs.
        org_slug: Organization slug, when the API returns one.
        org_name: Organization display name, when the API returns one.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    org_id: str
    org_slug: str | None = None
    org_name: str | None = None


class Page(BaseModel):
    """One keyset page of a list or search read.

    Attributes:
        items: The page's rows, exactly as the API returned them.
        next_cursor: Cursor for the next page, ``None`` on the last page.
        total: Matching row count, when the route reports one.
    """

    model_config = ConfigDict(frozen=True)

    items: list[JsonObject]
    next_cursor: str | None
    total: int | None = None


def _query_params(query: Query) -> list[tuple[str, str | int | float | None]]:
    """Flatten a query mapping into ordered pairs, repeating list values and skipping ``None``.

    Args:
        query: Parameter names mapped to a scalar, a list (sent once per value) or ``None``.

    Returns:
        Ordered ``(name, value)`` pairs for ``httpx``.
    """
    pairs: list[tuple[str, str | int | float | None]] = []
    for name, value in query.items():
        match value:
            case None:
                continue
            case str() | int():
                pairs.append((name, str(value)))
            case _:
                pairs.extend((name, item) for item in value)
    return pairs


def retry_after_seconds(header: str | None, *, now: datetime | None = None) -> float | None:
    """Parse a ``Retry-After`` header as delay seconds or an HTTP date.

    Args:
        header: Raw header value, or ``None`` when absent.
        now: Clock used for HTTP-date values; defaults to the current UTC time.

    Returns:
        Non-negative seconds to wait, or ``None`` when the header is absent or unreadable.
    """
    if header is None or not header.strip():
        return None
    value = header.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    current = now if now is not None else datetime.now(tz=UTC)
    return max(0.0, (when - current).total_seconds())


def _error_from_response(response: httpx.Response) -> PlatformApiError:
    """Convert a refusal into one typed error, reading the envelope when it is JSON.

    Args:
        response: A non-2xx response.

    Returns:
        The error carrying the envelope's message, code and action when present.
    """
    try:
        envelope = _ErrorEnvelope.model_validate_json(response.content)
    except ValidationError:
        text = response.text.strip()[:300]
        message = text or response.reason_phrase or "request failed"
        return PlatformApiError(message, status=response.status_code)
    return PlatformApiError(
        envelope.error, status=response.status_code, code=envelope.code, action=envelope.action
    )


def _envelope_code(response: httpx.Response) -> str | None:
    """Return the error envelope's ``code``, or ``None`` when the body is not an envelope."""
    try:
        return _ErrorEnvelope.model_validate_json(response.content).code
    except ValidationError:
        return None


class TracesApiClient:
    """Read traces, sessions and the request log of one organization.

    Every read is a ``GET`` and is safe to resend. A rate limit (429) is retried once after
    its ``Retry-After``, as the API asks; temporary unavailability (503) and connection
    failures are retried a few times with backoff. A ``Retry-After`` header sets the wait;
    without one the wait doubles from one second with jitter.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        rate_limit_retries: int = DEFAULT_RATE_LIMIT_RETRIES,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Bind one API origin and organization API key.

        Args:
            base_url: API origin without a path, such as ``https://api.experientiallabs.ai``.
            api_key: Organization API key sent as a bearer token.
            max_retries: Retries after a 503 or a connection failure.
            rate_limit_retries: Retries after a 429.
            timeout: Per-request timeout in seconds.
            transport: Optional ``httpx`` transport, used by tests to serve fixtures.
            sleep: Wait function between retries, injectable for tests.
        """
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "User-Agent": _USER_AGENT,
            },
            timeout=timeout,
            transport=transport,
        )
        self._max_retries = max_retries
        self._rate_limit_retries = rate_limit_retries
        self._sleep = sleep
        self._org_id: str | None = None

    def close(self) -> None:
        """Close the underlying connection pool."""
        self._client.close()

    def __enter__(self) -> TracesApiClient:
        """Return this client for a ``with`` block."""
        return self

    def __exit__(self, *_exc: object) -> None:
        """Close the connection pool when the ``with`` block ends."""
        self.close()

    def _get(self, path: str, query: Query | None = None) -> httpx.Response:
        """Send one ``GET`` with retries and return the successful response.

        Args:
            path: Path below the API origin, already percent-encoded.
            query: Optional query parameters.

        Returns:
            A 2xx response.

        Raises:
            PlatformApiError: A refusal, an exhausted retry budget, or a transport failure.
        """
        params = _query_params(query or {})
        attempt = 0
        throttled = 0
        while True:
            try:
                response = self._client.get(path, params=params)
            except httpx.TransportError as exc:
                if attempt >= self._max_retries:
                    raise PlatformApiError(
                        f"could not reach {self._client.base_url}: {exc}"
                    ) from None
                self._sleep(self._backoff(attempt))
                attempt += 1
                continue
            if response.is_success:
                return response
            if not self._retryable(response):
                raise _error_from_response(response)
            if response.status_code == 429:
                if throttled >= self._rate_limit_retries:
                    raise _error_from_response(response)
                throttled += 1
            elif attempt >= self._max_retries:
                raise _error_from_response(response)
            wait = retry_after_seconds(response.headers.get("Retry-After"))
            if wait is not None and wait > MAX_RETRY_WAIT_SECONDS:
                raise _error_from_response(response)
            self._sleep(self._backoff(attempt) if wait is None else wait)
            if response.status_code != 429:
                attempt += 1

    @staticmethod
    def _retryable(response: httpx.Response) -> bool:
        """Return whether a refusal is transient: 429, or a 503 that is not permanent."""
        if response.status_code not in _RETRYABLE_STATUSES:
            return False
        return _envelope_code(response) not in _PERMANENT_UNAVAILABLE_CODES

    @staticmethod
    def _backoff(attempt: int) -> float:
        """Return the jittered exponential wait for one retry without ``Retry-After``."""
        base = _BACKOFF_BASE_SECONDS * (2**attempt)
        return min(MAX_RETRY_WAIT_SECONDS, base + random.uniform(0, base / 2))

    def _get_json(self, path: str, query: Query | None = None) -> JsonObject:
        """Send one ``GET`` and decode a JSON object body.

        Raises:
            PlatformApiError: The request failed or the body is not a JSON object.
        """
        response = self._get(path, query)
        try:
            body = response.json()
        except ValueError:
            raise PlatformApiError(
                f"{path} answered with a body that is not JSON", status=response.status_code
            ) from None
        if not isinstance(body, dict):
            raise PlatformApiError(f"{path} answered with JSON that is not an object")
        return body

    def _page(self, path: str, items_key: str, query: Query | None) -> Page:
        """Read one keyset page and lift its rows, cursor and total.

        Raises:
            PlatformApiError: The request failed or the page has no row list.
        """
        body = self._get_json(path, query)
        items = body.get(items_key)
        if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
            raise PlatformApiError(f"{path} answered without a {items_key!r} list")
        cursor = body.get("next_cursor")
        total = body.get("total")
        return Page(
            items=[item for item in items if isinstance(item, dict)],
            next_cursor=cursor if isinstance(cursor, str) and cursor else None,
            total=total if isinstance(total, int) else None,
        )

    def _tree(self, path: str, query: Query | None) -> JsonObject:
        """Read one ``SpanTree`` document and check it carries its ``roots`` list.

        Args:
            path: The ``.../tree`` route.
            query: Optional range parameters.

        Returns:
            The tree exactly as the API returned it.

        Raises:
            PlatformApiError: The request failed or the body is not a span tree.
        """
        body = self._get_json(path, query)
        if not isinstance(body.get("roots"), list):
            raise PlatformApiError(f"{path} answered without a 'roots' list")
        return body

    def whoami(self) -> Whoami:
        """Return the organization behind this key.

        Raises:
            PlatformApiError: The key is refused or the answer is malformed.
        """
        body = self._get_json("/api/whoami")
        try:
            return Whoami.model_validate(body)
        except ValidationError:
            raise PlatformApiError("/api/whoami answered without an org_id") from None

    def org_id(self) -> str:
        """Return the key's organization id, resolved once per client."""
        if self._org_id is None:
            self._org_id = self.whoami().org_id
        return self._org_id

    def _org_path(self, *segments: str) -> str:
        """Return an org-scoped path with every segment percent-encoded."""
        parts = [quote(self.org_id(), safe=""), *(quote(s, safe="") for s in segments)]
        return "/api/orgs/" + "/".join(parts)

    def list_traces(self, query: Query) -> Page:
        """List traces in a time range under the request filters (``GET .../traces``)."""
        return self._page(self._org_path("traces"), "traces", query)

    def trace_tree(self, trace_id: str, query: Query) -> JsonObject:
        """Return one trace as a nested span tree (``GET .../traces/{id}/tree``)."""
        return self._tree(self._org_path("traces", trace_id, "tree"), query)

    def search_trace(self, trace_id: str, query: Query) -> Page:
        """Search text inside one trace (``GET .../traces/{id}/search``)."""
        return self._page(self._org_path("traces", trace_id, "search"), "hits", query)

    def list_sessions(self, query: Query) -> Page:
        """List sessions in a time range under the request filters (``GET .../sessions``)."""
        return self._page(self._org_path("sessions"), "sessions", query)

    def get_session(self, session_id: str, query: Query | None = None) -> JsonObject:
        """Return one session's totals and neighbors (``GET .../sessions/{id}``)."""
        return self._get_json(self._org_path("sessions", session_id), query)

    def session_tree(self, session_id: str) -> JsonObject:
        """Return one session as a nested span tree (``GET .../sessions/{id}/tree``)."""
        return self._tree(self._org_path("sessions", session_id, "tree"), None)

    def list_session_requests(self, session_id: str, query: Query) -> Page:
        """List one session's requests in start order (``GET .../sessions/{id}/requests``)."""
        return self._page(self._org_path("sessions", session_id, "requests"), "requests", query)

    def search_session(self, session_id: str, query: Query) -> Page:
        """Search text inside one session (``GET .../sessions/{id}/search``)."""
        return self._page(self._org_path("sessions", session_id, "search"), "hits", query)

    def list_requests(self, query: Query) -> Page:
        """List the request log under the filters (``GET .../usage/requests``)."""
        return self._page(self._org_path("usage", "requests"), "requests", query)

    def get_request(self, request_id: str, *, include_body: bool = False) -> JsonObject:
        """Return one request (``GET .../usage/requests/{id}``), optionally with its body."""
        query: Query = {"include_body": "true"} if include_body else {}
        return self._get_json(self._org_path("usage", "requests", request_id), query)

    def search_requests(self, query: Query) -> Page:
        """Search stored request text across the organization (``GET .../requests/search``)."""
        return self._page(self._org_path("requests", "search"), "hits", query)
