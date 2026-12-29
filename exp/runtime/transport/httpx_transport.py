"""HTTPX provider transports with shared TLS, admission checks and response decoding."""

from __future__ import annotations

import asyncio
import os
import ssl
import weakref
from collections.abc import Mapping

import httpx
import truststore

from exp.common.core.artifacts import JsonObject
from exp.runtime.transport.contracts import (
    JsonHttpResponse,
    JsonHttpTransport,
    ProviderTransportError,
    parse_retry_after,
)


def validated_admission_origin(origin: str | None) -> httpx.URL | None:
    """Validate an explicit HTTPS authority whose admission receipts the caller trusts."""
    if origin is None:
        return None
    url = httpx.URL(origin)
    if (
        url.scheme != "https"
        or not url.host
        or url.userinfo
        or url.path != "/"
        or url.query
        or url.fragment
    ):
        raise ValueError("trusted admission origin must be an HTTPS origin without credentials")
    return url


def certified_admission_refusal(response: httpx.Response, trusted_origin: httpx.URL | None) -> bool:
    """Read a reserved non-dispatch receipt only from the exact authenticated trusted origin.

    The trusted server must strip downstream copies and emit this marker only for its own
    pre-dispatch refusals. Redirects, alternate ports, and unauthenticated responses cannot
    establish this accounting fact.
    """
    if (
        trusted_origin is None
        or response.status_code != 429
        or response.headers.get("x-gateway-admission-refused") != "true"
        or response.history
    ):
        return False
    request = response.request
    return (
        request.url.scheme == trusted_origin.scheme
        and request.url.host == trusted_origin.host
        and request.url.port == trusted_origin.port
        and not request.url.userinfo
        and bool(request.headers.get("Authorization", "").strip())
    )


def provider_ssl_context() -> ssl.SSLContext:
    """Verify provider TLS with native system trust, preserving explicit CA overrides.

    Native trust can resolve intermediate certificates and system-managed roots absent from
    static bundles. Explicit SSL_CERT_FILE or SSL_CERT_DIR settings retain HTTPX's selected
    trust boundary. Caller-owned clients remain untouched; SSL is never patched globally.
    """
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return httpx.create_ssl_context()
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def transport_error_message(error: httpx.TransportError) -> str:
    """Describe network failure classes without exposing exception text, URLs, or headers."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ssl.SSLCertVerificationError):
            return (
                "provider TLS certificate verification failed; check system certificate trust "
                "and SSL_CERT_FILE/SSL_CERT_DIR settings"
            )
        current = current.__cause__ or current.__context__
    for error_type, message in (
        (httpx.TimeoutException, "provider request timed out"),
        (httpx.ConnectError, "provider connection failed (ConnectError)"),
        (
            httpx.RemoteProtocolError,
            "provider connection closed unexpectedly (RemoteProtocolError)",
        ),
        (httpx.ReadError, "provider response could not be read (ReadError)"),
        (httpx.WriteError, "provider request could not be sent (WriteError)"),
        (httpx.ProxyError, "provider proxy connection failed (ProxyError)"),
    ):
        if isinstance(error, error_type):
            return message
    return "provider transport request failed"


def _decoded_response(
    response: httpx.Response, *, trusted_origin: httpx.URL | None = None
) -> JsonHttpResponse:
    """Decode one provider response body as a JSON object without revealing content.

    Args:
        response: Completed provider HTTP response.
        trusted_origin: Explicit authority for certified non-dispatch receipts, if configured.

    Returns:
        The status code paired with the decoded JSON object body.

    Raises:
        ProviderTransportError: The body is not decodable JSON or is not a JSON object.
    """
    retry_after = parse_retry_after(response.headers.get("Retry-After"))
    known_unbilled = certified_admission_refusal(response, trusted_origin)
    try:
        body = response.json()
    except ValueError as exc:
        raise ProviderTransportError(
            f"provider returned non-JSON HTTP {response.status_code}",
            status_code=response.status_code,
            retry_after_seconds=retry_after,
            known_unbilled=known_unbilled,
        ) from exc
    if not isinstance(body, dict):
        raise ProviderTransportError(
            f"provider returned non-object JSON HTTP {response.status_code}",
            status_code=response.status_code,
            retry_after_seconds=retry_after,
            known_unbilled=known_unbilled,
        )
    return JsonHttpResponse(
        status_code=response.status_code,
        body=body,
        retry_after_seconds=retry_after,
        known_unbilled=known_unbilled,
    )


class HttpxJsonTransport(JsonHttpTransport):
    """Reuse one blocking HTTPX client, leaving any injected client under caller ownership."""

    def __init__(
        self, client: httpx.Client | None = None, *, trusted_admission_origin: str | None = None
    ) -> None:
        """Bind an HTTP client and an optional explicit admission-receipt authority."""
        self._trusted_admission_origin = validated_admission_origin(trusted_admission_origin)
        self._client = client if client is not None else httpx.Client(verify=provider_ssl_context())

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Read one bounded provider metadata endpoint without logging credentials.

        Args:
            url: Absolute provider endpoint URL.
            headers: Provider request headers, including the resolved credential.
            timeout_seconds: Per-attempt request timeout.

        Returns:
            The HTTP status and decoded JSON response object.

        Raises:
            ProviderTransportError: The request fails or the response is not a JSON object.
        """
        try:
            response = self._client.get(url, headers=dict(headers), timeout=timeout_seconds)
        except httpx.TransportError as exc:
            raise ProviderTransportError(transport_error_message(exc)) from exc
        return _decoded_response(response, trusted_origin=self._trusted_admission_origin)

    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: JsonObject,
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Send one bounded JSON request without logging content or credentials.

        Args:
            url: Absolute provider endpoint URL.
            headers: Provider request headers, including the resolved credential.
            payload: Complete JSON request body.
            timeout_seconds: Per-attempt request timeout.

        Returns:
            The HTTP status and decoded JSON response object.

        Raises:
            ProviderTransportError: The request fails or the response is not a JSON object.
        """
        try:
            response = self._client.post(
                url,
                headers=dict(headers),
                json=payload,
                timeout=timeout_seconds,
            )
        except httpx.TransportError as exc:
            raise ProviderTransportError(transport_error_message(exc)) from exc
        return _decoded_response(response, trusted_origin=self._trusted_admission_origin)


_POOLED_MAX_CONNECTIONS = 256
_POOLED_MAX_KEEPALIVE_CONNECTIONS = 64

_shared_ssl_context: ssl.SSLContext | None = None
_pooled_clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
    weakref.WeakKeyDictionary()
)


def _default_ssl_context() -> ssl.SSLContext:
    """Return one process-wide verified TLS context shared by pooled clients.

    Building an ``ssl.SSLContext`` loads the system trust store and takes tens of
    milliseconds of blocking CPU, so every pooled client reuses one context instead
    of paying that cost on the event loop per request.
    """
    global _shared_ssl_context  # noqa: PLW0603 - one lazily built process-wide context.
    if _shared_ssl_context is None:
        _shared_ssl_context = provider_ssl_context()
    return _shared_ssl_context


class _CookieFreeTransport(httpx.AsyncBaseTransport):
    """Transport wrapper that removes ``Set-Cookie`` headers from responses.

    The pooled client is shared by every default transport on one event loop, so a
    provider-set cookie must not be stored and replayed on a later request made
    under a different credential context. Provider APIs authenticate per request
    through explicit headers and need no cookie state.
    """

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        """Wrap one connection-pooling transport.

        Args:
            inner: Transport that owns the actual connection pool.
        """
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        """Forward one request and strip cookie-setting headers from its response.

        Args:
            request: Outbound provider request.

        Returns:
            The provider response without ``Set-Cookie`` headers.
        """
        response = await self._inner.handle_async_request(request)
        if "set-cookie" in response.headers:
            del response.headers["set-cookie"]
        return response

    async def aclose(self) -> None:
        """Close the wrapped connection pool."""
        await self._inner.aclose()


def _pooled_client() -> httpx.AsyncClient:
    """Return the shared keep-alive client bound to the running event loop.

    Connections outlive individual requests so repeated provider calls reuse
    established TCP and TLS sessions. Each event loop owns one client because
    pooled sockets are loop-bound; the weak mapping lets a finished loop and its
    client be reclaimed together.
    """
    loop = asyncio.get_running_loop()
    client = _pooled_clients.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            transport=_CookieFreeTransport(
                httpx.AsyncHTTPTransport(
                    verify=_default_ssl_context(),
                    limits=httpx.Limits(
                        max_connections=_POOLED_MAX_CONNECTIONS,
                        max_keepalive_connections=_POOLED_MAX_KEEPALIVE_CONNECTIONS,
                    ),
                )
            ),
        )
        _pooled_clients[loop] = client
    return client


async def aclose_pooled_client() -> None:
    """Close and forget the pooled client owned by the running event loop.

    Long-lived server loops keep their pooled client for connection reuse.
    Sync compatibility entry points run each call on a temporary ``asyncio.run``
    loop, so they invoke this before the loop ends to release pooled sockets
    deterministically instead of leaving them to garbage collection.
    """
    loop = asyncio.get_running_loop()
    client = _pooled_clients.pop(loop, None)
    if client is not None and not client.is_closed:
        await client.aclose()


class HttpxAsyncJsonTransport:
    """Production async transport backed by ``httpx.AsyncClient``."""

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        trusted_admission_origin: str | None = None,
    ) -> None:
        """Use a caller-owned client or the shared per-event-loop pooled client.

        Args:
            client: Optional async client whose lifecycle remains with the caller.
                When omitted, requests run on one process-wide keep-alive client
                per event loop so connections and the TLS context are reused.
            trusted_admission_origin: Explicit HTTPS origin whose authenticated pre-dispatch
                refusal receipts may release billing reservations. Defaults to no trust.
        """
        self._client = client
        self._trusted_admission_origin = validated_admission_origin(trusted_admission_origin)

    async def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Read one provider endpoint with cancellable async I/O.

        Args:
            url: Absolute provider endpoint URL.
            headers: Provider headers, including resolved authentication.
            timeout_seconds: Remaining bound for this attempt.

        Returns:
            The status and decoded JSON object.

        Raises:
            ProviderTransportError: The request or response body fails safely.
        """
        try:
            client = self._client if self._client is not None else _pooled_client()
            response = await client.get(
                url,
                headers=dict(headers),
                timeout=timeout_seconds,
            )
        except httpx.TransportError as exc:
            raise ProviderTransportError(transport_error_message(exc)) from exc
        return _decoded_response(response, trusted_origin=self._trusted_admission_origin)

    async def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str],
        payload: JsonObject,
        timeout_seconds: float,
    ) -> JsonHttpResponse:
        """Send one provider request with cancellable async I/O.

        Args:
            url: Absolute provider endpoint URL.
            headers: Provider headers, including resolved authentication.
            payload: Complete JSON request body.
            timeout_seconds: Remaining bound for this attempt.

        Returns:
            The status and decoded JSON object.

        Raises:
            ProviderTransportError: The request or response body fails safely.
        """
        try:
            client = self._client if self._client is not None else _pooled_client()
            response = await client.post(
                url,
                headers=dict(headers),
                json=payload,
                timeout=timeout_seconds,
            )
        except httpx.TransportError as exc:
            raise ProviderTransportError(transport_error_message(exc)) from exc
        return _decoded_response(response, trusted_origin=self._trusted_admission_origin)
