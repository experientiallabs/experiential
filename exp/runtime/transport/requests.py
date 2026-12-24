"""JSON request helpers with stable retry identity and sanitized status errors."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from uuid import uuid4

from exp.common.core.artifacts import JsonObject
from exp.runtime.transport.contracts import (
    AsyncJsonHttpTransport,
    JsonHttpResponse,
    JsonHttpTransport,
    ProviderTransportError,
    RequestDeadline,
    public_error_code,
)
from exp.runtime.transport.retry import (
    RetryClassification,
    RetryPolicy,
    classify_retry,
    run_with_retry,
    run_with_retry_async,
)


def get_json(
    transport: JsonHttpTransport,
    url: str,
    *,
    headers: Mapping[str, str],
    timeout_seconds: float,
    retry_policy: RetryPolicy,
) -> JsonObject:
    """Read one provider metadata endpoint with bounded same-endpoint retries.

    Args:
        transport: Explicit transport used for this request.
        url: Absolute provider endpoint URL.
        headers: Provider headers, including an already-resolved credential.
        timeout_seconds: Timeout for each attempt.
        retry_policy: Retry policy that never changes provider or endpoint.

    Returns:
        A successful response JSON object.

    Raises:
        ProviderTransportError: The endpoint failed or returned a non-success status.
    """

    def send() -> JsonObject:
        """Run one GET attempt and return its successful body."""
        return _successful_body(
            transport.get(url, headers=headers, timeout_seconds=timeout_seconds)
        )

    return run_with_retry(send, policy=retry_policy)


async def post_json_async(
    transport: AsyncJsonHttpTransport,
    url: str,
    *,
    headers: Mapping[str, str],
    payload: JsonObject,
    deadline: RequestDeadline,
    retry_policy: RetryPolicy,
    idempotency_key: str | None = None,
    attempt_timeout_seconds: float | None = None,
    classify: Callable[[Exception], RetryClassification] = classify_retry,
) -> JsonObject:
    """Send one JSON request with stable identity across safe endpoint retries.

    Args:
        transport: Async transport used for every same-endpoint attempt.
        url: Absolute provider endpoint URL.
        headers: Provider request headers.
        payload: Complete JSON request body.
        deadline: Absolute request-wide deadline.
        retry_policy: Total same-endpoint attempt and delay bounds.
        idempotency_key: Optional stable caller or gateway attempt identity.
        attempt_timeout_seconds: Optional smaller per-attempt bound.
        classify: Wire owner's retry policy; non-idempotent owners must refuse unknown resends.

    Returns:
        The first successful response body.
    """
    request_headers = {
        name: value for name, value in headers.items() if name.lower() != "idempotency-key"
    }
    request_headers["Idempotency-Key"] = idempotency_key or f"exp-{uuid4().hex}"

    async def send(timeout_seconds: float) -> JsonObject:
        """Send one POST attempt with the immutable request headers."""
        response = await transport.post(
            url,
            headers=request_headers,
            payload=payload,
            timeout_seconds=timeout_seconds,
        )
        return _successful_body(response)

    return await run_with_retry_async(
        send,
        policy=retry_policy,
        deadline=deadline,
        attempt_timeout_seconds=attempt_timeout_seconds,
        classify=classify,
    )


def _successful_body(response: JsonHttpResponse) -> JsonObject:
    """Return a 2xx response body or raise a status-bearing ProviderTransportError."""
    if 200 <= response.status_code < 300:
        return response.body
    raise ProviderTransportError(
        f"provider returned HTTP {response.status_code}",
        status_code=response.status_code,
        retry_after_seconds=response.retry_after_seconds,
        known_unbilled=response.known_unbilled,
        error_code=public_error_code(response.body),
    )
