"""Shared HTTP sessions and response checks for batch providers."""

from __future__ import annotations

import json
from urllib.parse import urlsplit

import httpx

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.batch.contracts import BatchSubmitError, provider_error_message
from exp.runtime.gateway.batch.providers import AmbiguousProviderResponse

_REQUEST_TIMEOUT_SECONDS = 120.0


def batch_http_client(transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    """Build the short-lived HTTP client for one provider call.

    Args:
        transport: Optional injected transport, used by tests to serve
            wire-level fixtures without network access.
    """
    return httpx.AsyncClient(
        timeout=_REQUEST_TIMEOUT_SECONDS, follow_redirects=False, transport=transport
    )


def require_exact_host(url: str, host: str) -> str:
    """Return ``url`` unchanged after proving its authority is exactly ``host``.

    Raises:
        BatchSubmitError: When the scheme is not https, the hostname differs,
            userinfo is present, or a non-default port is set.
    """
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.hostname != host
        or parts.username is not None
        or parts.password is not None
        or (parts.port is not None and parts.port != 443)
    ):
        raise BatchSubmitError(f"provider returned a URL outside https://{host}/; refusing it")
    return url


def provider_error_detail(response: httpx.Response) -> str | None:
    """Return the provider's own error message from one failed response.

    OpenAI, Anthropic, and OpenRouter all answer failures with a JSON body
    whose ``error.message`` names the rejection (an unknown model, a
    malformed line, an exhausted quota). Only that field is read, through the
    shared :func:`provider_error_message` walker (nested envelopes, printable
    characters, whitespace-normalized, bounded): a body that is not JSON, or
    that carries no message string, yields None, so an HTML error page or an
    unexpected shape never reaches the caller.
    """
    try:
        parsed = response.json()
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return provider_error_message(parsed.get("error"))


def checked_response(response: httpx.Response, *, action: str) -> JsonObject:
    """Return the JSON object body of one successful provider response.

    Raises:
        BatchSubmitError: When the call failed (status plus the provider's
            own ``error.message`` when it carries one).
        AmbiguousProviderResponse: A successful body is not a JSON object.
    """
    if response.status_code >= 400:
        summary = f"provider {action} failed with status {response.status_code}"
        detail = provider_error_detail(response)
        raise BatchSubmitError(
            summary if detail is None else f"{summary}: {detail}",
            code="provider_error",
        )
    try:
        parsed = response.json()
    except json.JSONDecodeError as exc:
        raise AmbiguousProviderResponse(f"provider {action} returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise AmbiguousProviderResponse(f"provider {action} returned a non-object body")
    return parsed


def created_batch_id(response: httpx.Response) -> str:
    """Read the required provider ID from a successful creation response.

    Raises:
        BatchSubmitError: The provider rejected the call or omitted the ID.
        AmbiguousProviderResponse: The successful body was unreadable.
    """
    body = checked_response(response, action="batch create")
    batch_id = body.get("id")
    if not isinstance(batch_id, str) or not batch_id:
        raise BatchSubmitError("provider batch create returned no batch id")
    return batch_id
