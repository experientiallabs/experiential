"""Tests for neutral OpenAI-compatible protocol errors."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from exp.runtime.gateway import prompt_size
from exp.runtime.gateway.contracts import (
    GatewayFailure,
    GatewayFailureClass,
    GatewayRefusalReason,
)
from exp.runtime.models.providers.errors import (
    ProviderParameterError,
    UnsupportedReasoningEffortError,
    normalized_provider_failure,
)
from exp.runtime.openai_protocol.errors import (
    BROKEN_TOOL_CALL_CODE,
    BROKEN_TOOL_CALL_MESSAGE,
    CONTEXT_LENGTH_EXCEEDED_CODE,
    THROTTLED_RETRY_AFTER_SECONDS,
    UNAVAILABLE_RETRY_AFTER_SECONDS,
    OpenAIProtocolError,
    public_failure_error,
)


def _error_body(error: OpenAIProtocolError) -> dict[str, object]:
    """The inner ``error`` object of a public error envelope, narrowed to a dict."""
    body = error.json_body()
    inner = body["error"]
    assert isinstance(inner, dict)
    return inner


def test_monthly_quota_failure_uses_openai_insufficient_quota_shape() -> None:
    """Hard gateway exhaustion returns the standard HTTP and envelope semantics."""
    error = public_failure_error(
        GatewayFailure(
            failure_class=GatewayFailureClass.QUOTA_EXCEEDED,
            safe_message="monthly gateway allocation is exhausted",
        ),
        now=datetime(2026, 8, 19, 12, 0, tzinfo=UTC),
    )

    assert error.status_code == 429
    assert error.json_body() == {
        "error": {
            "message": (
                "monthly gateway allocation is exhausted. The allocation resets at "
                "2026-09-01T00:00:00Z; retry after that time or ask the gateway "
                "operator to raise the monthly budget."
            ),
            "type": "insufficient_quota",
            "param": None,
            "code": "insufficient_quota",
        }
    }


def test_quota_retry_after_counts_down_to_the_next_utc_month_boundary() -> None:
    """The advertised wait is the exact seconds until the UTC month rolls over."""
    now = datetime(2026, 12, 31, 23, 59, 0, tzinfo=UTC)
    error = public_failure_error(
        GatewayFailure(
            failure_class=GatewayFailureClass.QUOTA_EXCEEDED,
            safe_message="monthly gateway allocation is exhausted",
        ),
        now=now,
    )

    assert error.retry_after_seconds == 60
    assert error.headers() == {"Retry-After": "60"}
    assert "2027-01-01T00:00:00Z" in error.detail.message


def test_throttled_failure_advertises_a_default_retry_after() -> None:
    """Provider throttling keeps its frozen code and adds a short bounded wait."""
    error = public_failure_error(
        GatewayFailure(
            failure_class=GatewayFailureClass.THROTTLED,
            safe_message="provider throttled the request",
        )
    )

    assert error.status_code == 429
    assert error.detail.code == "unavailable_route"
    assert error.retry_after_seconds == THROTTLED_RETRY_AFTER_SECONDS
    assert error.headers() == {"Retry-After": str(THROTTLED_RETRY_AFTER_SECONDS)}


def test_unavailable_failure_is_a_retryable_503() -> None:
    """A transient roll condition is a retryable 503, never a closed 5xx."""
    error = public_failure_error(
        GatewayFailure(
            failure_class=GatewayFailureClass.UNAVAILABLE,
            safe_message="the gateway is updating; retry the request",
        )
    )

    assert error.status_code == 503
    assert error.detail.code == "gateway_unavailable"
    assert error.detail.type == "api_error"
    assert error.retry_after_seconds == UNAVAILABLE_RETRY_AFTER_SECONDS
    assert error.headers() == {"Retry-After": str(UNAVAILABLE_RETRY_AFTER_SECONDS)}


def test_refusal_failure_is_a_request_error_not_a_routing_failure() -> None:
    """A text-less provider refusal is a 400 with its own code, never a 502.

    The provider processed (and billed) the prompt and answered with a
    refusal; describing that as ``all_routes_failed`` misfiles the model's
    verdict as an infrastructure fault. OpenAI's own convention for a prompt
    its safety system rejects is a 400 ``invalid_request_error``.
    """
    error = public_failure_error(
        GatewayFailure(
            failure_class=GatewayFailureClass.REFUSAL,
            safe_message="provider refused the request",
        )
    )

    assert error.status_code == 400
    assert error.detail.code == "refusal"
    assert error.detail.type == "invalid_request_error"
    assert error.detail.message == (
        "The model's provider declined to answer this request. Rephrase the request or "
        "choose another model."
    )
    assert error.retry_after_seconds is None
    # A refusal with no named reason is explicitly unspecified so a client can
    # always read the field.
    assert error.detail.refusal_reason is GatewayRefusalReason.UNSPECIFIED
    assert _error_body(error)["refusal_reason"] == "unspecified"


def test_refusal_error_carries_its_bounded_category() -> None:
    """Include the provider refusal category when available.

    A classified refusal names its category on the public error and body,
    while the status, code, and type stay the same for every existing client.
    """
    for reason, wire in [
        (GatewayRefusalReason.CYBER_POLICY, "cyber_policy"),
        (GatewayRefusalReason.CBRN, "cbrn"),
        (GatewayRefusalReason.CONTENT_POLICY, "content_policy"),
        (GatewayRefusalReason.RECITATION, "recitation"),
        (GatewayRefusalReason.DATA_INSPECTION, "data_inspection"),
    ]:
        error = public_failure_error(
            GatewayFailure(
                failure_class=GatewayFailureClass.REFUSAL,
                safe_message="provider refused the request: content policy",
                refusal_reason=reason,
            )
        )
        assert error.status_code == 400
        assert error.detail.code == "refusal"
        assert error.detail.type == "invalid_request_error"
        assert error.detail.refusal_reason is reason
        assert _error_body(error)["refusal_reason"] == wire


def test_non_refusal_error_omits_the_refusal_reason_field() -> None:
    """Omit refusal metadata on unrelated failures.

    The refusal_reason field is additive: every other error keeps its exact
    envelope shape with no refusal_reason key at all.
    """
    error = public_failure_error(
        GatewayFailure(
            failure_class=GatewayFailureClass.THROTTLED,
            safe_message="provider throttled the request",
        )
    )
    assert error.detail.refusal_reason is None
    assert "refusal_reason" not in _error_body(error)


def test_guardrail_failure_uses_content_filter_shape() -> None:
    """A guardrail block is a sanitized 400 with no request content."""
    error = public_failure_error(
        GatewayFailure(
            failure_class=GatewayFailureClass.GUARDRAIL,
            safe_message="The request was blocked by a gateway guardrail.",
        )
    )

    assert error.status_code == 400
    assert error.detail.code == "content_filter"
    assert error.detail.type == "invalid_request_error"
    assert error.retry_after_seconds is None
    assert "prompt" not in error.detail.message


def test_non_retryable_failures_carry_no_retry_after_header() -> None:
    """Only quota and throttling errors advertise a wait."""
    error = public_failure_error(
        GatewayFailure(
            failure_class=GatewayFailureClass.AUTHENTICATION,
            safe_message="the key is not valid",
        )
    )

    assert error.retry_after_seconds is None
    assert error.headers() == {}


def test_unsupported_reasoning_effort_preserves_field_specific_error() -> None:
    """Normalized gateway accounting retains the corrective public error contract."""
    failure = normalized_provider_failure(
        UnsupportedReasoningEffortError(
            effort="minimal",
            supported_efforts=("high",),
            param="reasoning.effort",
        )
    )

    error = public_failure_error(failure)

    assert failure.failure_class is GatewayFailureClass.INVALID_REQUEST
    assert error.status_code == 400
    assert error.detail.code == "unsupported_parameter"
    assert error.detail.param == "reasoning.effort"
    assert "Supported values: 'high'" in error.detail.message


def test_invalid_route_parameter_preserves_field_specific_error() -> None:
    """Model-specific range failures use the caller field and invalid code."""
    failure = normalized_provider_failure(
        ProviderParameterError(
            message="The value 65000 exceeds the route maximum.",
            param="max_completion_tokens",
            code="invalid_parameter",
        )
    )

    error = public_failure_error(failure)

    assert error.status_code == 400
    assert error.detail.code == "invalid_parameter"
    assert error.detail.param == "max_completion_tokens"


def test_provider_explanation_replaces_the_generic_client_error_advice() -> None:
    """A relayed provider sentence names the refusal the caller must fix."""
    failure = GatewayFailure(
        failure_class=GatewayFailureClass.INVALID_REQUEST,
        safe_message=(
            "provider rejected the request; verify the request fields against "
            "the model alias capabilities"
        ),
        rejected_parameter="top_p",
        provider_detail="`top_p` is deprecated for this model.",
    )

    error = public_failure_error(failure)

    assert error.status_code == 400
    assert error.detail.param == "top_p"
    assert error.detail.message == (
        "provider rejected the request: `top_p` is deprecated for this model."
    )


def test_provider_explanation_is_ignored_outside_the_client_error_class() -> None:
    """Only a client error is caller-actionable, so only it relays a sentence."""
    failure = GatewayFailure(
        failure_class=GatewayFailureClass.PROVIDER_INTERNAL,
        safe_message="provider service failed; retry after a short delay",
        provider_detail="deployment gpt-internal-7 is unhealthy",
    )

    error = public_failure_error(failure)

    assert error.detail.message == (
        "The model's provider had a server error and no other provider for this model "
        "could take the request. Retry after a short delay; if it keeps failing, choose "
        "another model."
    )
    assert "gpt-internal-7" not in error.detail.message


@pytest.mark.parametrize("param", (None, "tools"))
def test_unsupported_capability_never_exposes_internal_identifiers(
    param: str | None,
) -> None:
    """Generic public mapping ignores internal capability names and messages."""
    error = public_failure_error(
        GatewayFailure(
            failure_class=GatewayFailureClass.UNSUPPORTED_CAPABILITY,
            safe_message="internal tinker_gateway_execution capability failed",
            safe_details={"capability": "tinker_gateway_execution"},
        ),
        param=param,
    )

    assert error.status_code == 400
    assert error.detail.code == "unsupported_capability"
    assert error.detail.param == param
    assert "tinker_gateway_execution" not in error.detail.message
    assert "internal" not in error.detail.message
    if param is not None:
        assert param in error.detail.message


def test_retry_after_must_be_positive() -> None:
    """A non-positive advertised wait is a programming error, not a response."""
    with pytest.raises(ValueError, match="retry_after_seconds must be positive"):
        OpenAIProtocolError(
            status_code=429,
            code="insufficient_quota",
            message="quota exhausted",
            retry_after_seconds=0,
        )


def test_a_rate_limit_error_type_renders_for_a_wait_for_reset_refusal() -> None:
    """A wait-for-reset 429 can wear ``rate_limit_error`` instead of a quota type."""
    error = OpenAIProtocolError(
        status_code=429,
        code="rate_limit_exceeded",
        message="this organization exceeded 240 dispatches per minute; retry in 60 seconds",
        error_type="rate_limit_error",
        retry_after_seconds=60,
    )
    body = _error_body(error)
    assert body["type"] == "rate_limit_error"
    assert body["code"] == "rate_limit_exceeded"
    assert error.headers() == {"Retry-After": "60"}


def test_a_context_window_overflow_carries_openais_code_on_every_path() -> None:
    """The gateway's estimate and a provider's verdict both read context_length_exceeded."""
    assert CONTEXT_LENGTH_EXCEEDED_CODE == prompt_size.CONTEXT_LENGTH_EXCEEDED_CODE
    estimate = ProviderParameterError(
        message=(
            "The prompt is at least 1,049,847 tokens (4,199,388 bytes of text), but the "
            "largest context window on this model route is 1,048,576 tokens."
        ),
        param="messages",
        code="context_length_exceeded",
    )
    error = public_failure_error(normalized_provider_failure(estimate), param=estimate.param)
    assert error.status_code == 400
    assert error.detail.code == "context_length_exceeded"
    assert error.detail.param == "messages"
    verdict = GatewayFailure(
        failure_class=GatewayFailureClass.INVALID_REQUEST,
        safe_message=(
            "provider rejected the request; verify the request fields against "
            "the model alias capabilities"
        ),
        provider_detail="This model's maximum context length is 1048576 tokens.",
        context_window_rejected=True,
        context_window_limit_tokens=1_048_576,
    )
    provider = public_failure_error(verdict)
    assert provider.detail.code == "context_length_exceeded"
    assert provider.detail.message.startswith("provider rejected the request: This model's")
    # Any other client error keeps its own code.
    other = GatewayFailure(
        failure_class=GatewayFailureClass.INVALID_REQUEST,
        safe_message="provider rejected the request",
    )
    assert public_failure_error(other).detail.code == "invalid_request"


def test_a_repeatedly_broken_tool_call_is_a_400_no_sdk_retries() -> None:
    """Stop SDK retries after repeated invalid tool output."""
    broken = public_failure_error(
        GatewayFailure(
            failure_class=GatewayFailureClass.MALFORMED_RESPONSE,
            safe_message="provider returned a malformed response; retry the request",
            malformed_tool_call=True,
        )
    )
    assert broken.status_code == 400
    assert broken.detail.code == BROKEN_TOOL_CALL_CODE
    assert broken.detail.type == "invalid_request_error"
    assert broken.detail.message == BROKEN_TOOL_CALL_MESSAGE
    garbled = public_failure_error(
        GatewayFailure(
            failure_class=GatewayFailureClass.MALFORMED_RESPONSE,
            safe_message="provider returned a malformed response; retry the request",
        )
    )
    assert (garbled.status_code, garbled.detail.code) == (502, "all_routes_failed")


def test_provider_quota_message_respects_credential_ownership_and_custom_origins() -> None:
    """Only callers paying with their own provider account get account guidance."""
    owned = GatewayFailure(
        failure_class=GatewayFailureClass.PROVIDER_QUOTA,
        customer_owned=True,
        safe_message="your connected account has exhausted its quota",
    )
    error = public_failure_error(owned)
    assert (error.status_code, error.detail.code) == (400, "provider_account_quota")
    assert error.detail.message == owned.safe_message
    opaque = public_failure_error(owned.model_copy(update={"tenant_origin": True}))
    assert (opaque.status_code, opaque.detail.code) == (502, "custom_endpoint_failed")
    assert owned.safe_message not in opaque.detail.message
    house = public_failure_error(owned.model_copy(update={"customer_owned": False}))
    assert (house.status_code, house.detail.code) == (502, "all_routes_failed")
    assert house.detail.message == "The model is temporarily unavailable. Please retry shortly."
