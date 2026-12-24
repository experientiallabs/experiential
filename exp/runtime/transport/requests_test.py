"""Tests for JSON request helpers and stable retry identity."""

from __future__ import annotations

import asyncio

import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.transport.contracts import (
    JsonHttpResponse,
    ProviderTransportError,
    RequestDeadline,
    public_error_code,
)
from exp.runtime.transport.requests import get_json, post_json_async
from exp.runtime.transport.retry import RetryPolicy
from exp.runtime.transport.scripted import ScriptedAsyncJsonTransport, ScriptedJsonTransport

_IMMEDIATE_RETRY = RetryPolicy(maximum_attempts=2, initial_delay_seconds=0, maximum_delay_seconds=0)


def test_get_json_returns_the_first_success_body_for_one_attempt() -> None:
    """A success status is decoded once without any additional attempt."""
    transport = ScriptedJsonTransport([JsonHttpResponse(status_code=200, body={"data": []})])

    body: JsonObject = get_json(
        transport,
        "https://provider.test/v1/models",
        headers={"Authorization": "Bearer secret"},
        timeout_seconds=1.0,
        retry_policy=_IMMEDIATE_RETRY,
    )

    assert body == {"data": []}
    assert len(transport.requests) == 1


def test_get_json_retries_one_retryable_status_before_succeeding() -> None:
    """A retryable status is retried against the same endpoint within the attempt bound."""
    transport = ScriptedJsonTransport(
        [
            JsonHttpResponse(status_code=503, body={}),
            JsonHttpResponse(status_code=200, body={"data": [{"id": "model"}]}),
        ]
    )

    body = get_json(
        transport,
        "https://provider.test/v1/models",
        headers={"Authorization": "Bearer secret"},
        timeout_seconds=1.0,
        retry_policy=_IMMEDIATE_RETRY,
    )

    assert body == {"data": [{"id": "model"}]}
    assert [request.url for request in transport.requests] == [
        "https://provider.test/v1/models",
        "https://provider.test/v1/models",
    ]


def test_get_json_reports_a_rejected_credential_status_without_retrying() -> None:
    """A non-retryable status fails immediately and carries its status code."""
    transport = ScriptedJsonTransport([JsonHttpResponse(status_code=401, body={})])

    with pytest.raises(ProviderTransportError) as error:
        get_json(
            transport,
            "https://provider.test/v1/models",
            headers={"Authorization": "Bearer secret"},
            timeout_seconds=1.0,
            retry_policy=_IMMEDIATE_RETRY,
        )

    assert error.value.status_code == 401
    assert "secret" not in str(error.value)
    assert len(transport.requests) == 1


def test_a_refusal_keeps_only_its_identifier_code() -> None:
    """A short ``error.code`` identifier is retained; messages and free text never are."""
    transport = ScriptedJsonTransport(
        [
            JsonHttpResponse(
                status_code=400,
                body={"error": {"code": "invalid_provider_stream", "message": "private detail"}},
            )
        ]
    )
    with pytest.raises(ProviderTransportError) as raised:
        get_json(
            transport,
            "https://provider.test/v1/models",
            headers={},
            timeout_seconds=1.0,
            retry_policy=_IMMEDIATE_RETRY,
        )
    assert raised.value.error_code == "invalid_provider_stream"
    assert "private detail" not in str(raised.value)
    assert public_error_code({"error": {"code": "Not An Identifier, sk-123"}}) is None
    assert public_error_code({"error": "flat"}) is None
    assert ProviderTransportError("x", status_code=503, error_code="a b").error_code is None


def test_post_reuses_one_idempotency_identity_across_safe_retries() -> None:
    """Same-endpoint retries must retain the caller-owned attempt identity."""
    transport = ScriptedAsyncJsonTransport(
        [
            JsonHttpResponse(status_code=503, body={}),
            JsonHttpResponse(status_code=200, body={"ok": True}),
        ]
    )

    body = asyncio.run(
        post_json_async(
            transport,
            "https://provider.test/v1/responses",
            headers={"Authorization": "Bearer secret"},
            payload={"model": "exact-model"},
            deadline=RequestDeadline.after(2),
            retry_policy=_IMMEDIATE_RETRY,
            idempotency_key="attempt-stable",
        )
    )

    assert body == {"ok": True}
    assert [request.headers["Idempotency-Key"] for request in transport.requests] == [
        "attempt-stable",
        "attempt-stable",
    ]
