"""Tests for provider HTTPX clients, TLS, sanitized responses and connection lifetime."""

from __future__ import annotations

import asyncio
import ssl
from pathlib import Path

import httpx
import pytest
import truststore

from exp.runtime.transport import httpx_transport
from exp.runtime.transport.contracts import ProviderTransportError
from exp.runtime.transport.httpx_transport import (
    HttpxAsyncJsonTransport,
    HttpxJsonTransport,
    provider_ssl_context,
)


def test_provider_tls_uses_system_trust_with_verification_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native trust never disables certificate or hostname verification."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    context = provider_ssl_context()
    assert isinstance(context, truststore.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.check_hostname


def test_provider_tls_does_not_ignore_an_explicit_ca_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A broken operator-selected trust boundary fails instead of silently using system roots."""
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "missing-ca.pem"))
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    with pytest.raises(FileNotFoundError):
        provider_ssl_context()


@pytest.mark.parametrize("method", ["get", "post"])
@pytest.mark.parametrize("certificate_error", [False, True])
def test_transport_names_network_failures_without_exposing_secrets(
    method: str, certificate_error: bool
) -> None:
    """Both JSON request paths identify certificate failures without logging exception text."""
    canary = "private-url-and-key-canary"

    def handler(request: httpx.Request) -> httpx.Response:
        """Raise a realistic HTTPX error chain with deliberately private exception text."""
        error = httpx.ConnectError(canary, request=request)
        if certificate_error:
            raise error from ssl.SSLCertVerificationError(1, canary)
        raise error

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transport = HttpxJsonTransport(client)
        with pytest.raises(ProviderTransportError) as caught:
            if method == "get":
                transport.get(
                    "https://provider.test/v1/models",
                    headers={"Authorization": "Bearer " + canary},
                    timeout_seconds=1,
                )
            else:
                transport.post(
                    "https://provider.test/v1/embeddings",
                    headers={"Authorization": "Bearer " + canary},
                    payload={"input": canary},
                    timeout_seconds=1,
                )
    message = str(caught.value)
    assert canary not in message
    assert (
        "TLS certificate verification failed" in message
        if certificate_error
        else ("ConnectError" in message)
    )


@pytest.mark.parametrize("body", [b"{}", b"not-json"])
def test_httpx_preserves_only_retry_delay_on_untrusted_response(body: bytes) -> None:
    """An arbitrary upstream marker never turns generic HTTPX into a trusted billing oracle."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Return a safe timing hint with an untrusted billing marker."""
        del request
        return httpx.Response(
            429, content=body, headers={"Retry-After": "1", "x-gateway-admission-refused": "true"}
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transport = HttpxJsonTransport(client)
        try:
            response = transport.post(
                "https://provider.test/v1", headers={}, payload={}, timeout_seconds=1
            )
        except ProviderTransportError as error:
            assert error.retry_after_seconds == 1
            assert not error.known_unbilled
        else:
            assert response.retry_after_seconds == 1
            assert not response.known_unbilled


@pytest.mark.parametrize(
    ("url", "trusted", "authenticated", "status", "redirected", "expected"),
    [
        ("https://gateway.test/v1", True, True, 429, False, True),
        ("https://gateway.test/v1", False, True, 429, False, False),
        ("https://gateway.test.attacker.test/v1", True, True, 429, False, False),
        ("https://gateway.test:444/v1", True, True, 429, False, False),
        ("https://name@gateway.test/v1", True, True, 429, False, False),
        ("http://gateway.test/v1", True, True, 429, False, False),
        ("https://gateway.test/v1", True, False, 429, False, False),
        ("https://gateway.test/v1", True, True, 200, False, False),
        ("https://gateway.test/v1", True, True, 503, False, False),
        ("https://gateway.test/v1", True, True, 429, True, False),
    ],
)
def test_admission_proof_requires_exact_authenticated_origin(
    url: str, trusted: bool, authenticated: bool, status: int, redirected: bool, expected: bool
) -> None:
    """A trusted receipt cannot cross origin, auth, status, or redirect boundaries."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Return a marked response after optionally redirecting the actual HTTPX request."""
        if redirected and request.url.path == "/v1":
            return httpx.Response(307, headers={"Location": "/redirected"})
        return httpx.Response(
            status,
            json={},
            headers={"x-gateway-admission-refused": "true", "Retry-After": "1"},
        )

    async def scenario() -> None:
        """Decode the response through the public explicitly configured transport seam."""
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), follow_redirects=True
        ) as client:
            transport = HttpxAsyncJsonTransport(
                client, trusted_admission_origin="https://gateway.test" if trusted else None
            )
            response = await transport.post(
                url,
                headers={"Authorization": "Bearer fixture"} if authenticated else {},
                payload={},
                timeout_seconds=1,
            )
            assert response.known_unbilled is expected
            assert response.retry_after_seconds == 1

    asyncio.run(scenario())


def test_cancellation_propagates_into_the_active_httpx_request() -> None:
    """Cancelling provider execution must cancel active async network work."""
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        """Block until cancellation and record that the handler received it."""
        del request
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        raise AssertionError("blocking handler returned unexpectedly")

    async def scenario() -> None:
        """Start one HTTPX call, cancel it, and verify propagation."""
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            transport = HttpxAsyncJsonTransport(client)
            task = asyncio.create_task(
                transport.post(
                    "https://provider.test/v1/responses",
                    headers={},
                    payload={},
                    timeout_seconds=5,
                )
            )
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert cancelled.is_set()

    asyncio.run(scenario())


def test_default_transports_share_one_pooled_client_per_event_loop() -> None:
    """Transports without an injected client reuse one loop-bound keep-alive client."""

    async def scenario() -> tuple[httpx.AsyncClient, httpx.AsyncClient]:
        """Return the pooled client observed by two independent lookups."""
        return httpx_transport._pooled_client(), httpx_transport._pooled_client()

    first, second = asyncio.run(scenario())
    assert first is second

    third = asyncio.run(scenario())[0]
    assert third is not first


def test_aclose_pooled_client_releases_the_loop_owned_client() -> None:
    """Sync compatibility loops close their pooled client before the loop ends."""

    async def scenario() -> httpx.AsyncClient:
        """Create one pooled client, close it through the cleanup hook, and return it."""
        client = httpx_transport._pooled_client()
        await httpx_transport.aclose_pooled_client()
        return client

    client = asyncio.run(scenario())
    assert client.is_closed


def test_pooled_client_never_stores_response_cookies() -> None:
    """A provider-set cookie must not leak into a later shared-client request."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Set a cookie and echo back whether the request carried one."""
        carried = "cookie" in request.headers
        return httpx.Response(
            200,
            json={"carried_cookie": carried},
            headers={"set-cookie": "session=leaked; Path=/"},
        )

    async def scenario() -> tuple[bool, int]:
        """Send two requests through one pooled-style client and inspect cookie reuse."""
        client = httpx.AsyncClient(
            transport=httpx_transport._CookieFreeTransport(httpx.MockTransport(handler)),
        )
        try:
            await client.get("https://provider.test/v1/models")
            second = await client.get("https://provider.test/v1/models")
            return bool(second.json()["carried_cookie"]), len(client.cookies)
        finally:
            await client.aclose()

    carried, stored = asyncio.run(scenario())
    assert not carried
    assert stored == 0


def test_httpx_decode_failure_does_not_expose_body_or_headers() -> None:
    """Malformed provider content must not appear in the surfaced transport error."""
    canary = "secret-response-canary"

    async def handler(request: httpx.Request) -> httpx.Response:
        """Return one malformed body carrying a value that must stay private."""
        del request
        return httpx.Response(200, text=canary)

    async def scenario() -> str:
        """Execute the malformed request and return its sanitized error string."""
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            transport = HttpxAsyncJsonTransport(client)
            with pytest.raises(ProviderTransportError) as error:
                await transport.get(
                    "https://provider.test/v1/models",
                    headers={"Authorization": "Bearer header-canary"},
                    timeout_seconds=1,
                )
            return str(error.value)

    message = asyncio.run(scenario())
    assert canary not in message
    assert "header-canary" not in message


@pytest.mark.parametrize("method", ["get", "post"])
def test_async_transport_names_connection_failures_without_exposing_secrets(method: str) -> None:
    """Async JSON transport uses the same safe failure diagnostics as embedding requests."""
    canary = "private-connection-canary"

    async def handler(request: httpx.Request) -> httpx.Response:
        """Raise one connection failure whose original message must stay private."""
        raise httpx.ConnectError(canary, request=request)

    async def scenario() -> str:
        """Exercise the actual async adapter with an injected failing network transport."""
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            transport = HttpxAsyncJsonTransport(client)
            with pytest.raises(ProviderTransportError) as caught:
                if method == "get":
                    await transport.get(
                        "https://provider.test/v1/models", headers={}, timeout_seconds=1
                    )
                else:
                    await transport.post(
                        "https://provider.test/v1/embeddings",
                        headers={},
                        payload={"input": canary},
                        timeout_seconds=1,
                    )
            return str(caught.value)

    message = asyncio.run(scenario())
    assert "ConnectError" in message
    assert canary not in message
