"""Stable OpenAI-shaped public errors for the shared serving boundary."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Literal

from pydantic import Field

from exp.common.core.artifacts import ContractModel, JsonObject
from exp.runtime.gateway.contracts import (
    GatewayFailure,
    GatewayFailureClass,
    GatewayProtocolError,
    GatewayRefusalReason,
)
from exp.runtime.openai_protocol.caller_copy import caller_copy

THROTTLED_RETRY_AFTER_SECONDS = 5
CONTEXT_LENGTH_EXCEEDED_CODE = "context_length_exceeded"
"""OpenAI's code for a context-window overflow; the same literal as ``prompt_size``'s
(imported there would be circular; ``errors_test`` pins the two equal)."""
UNAVAILABLE_RETRY_AFTER_SECONDS = 2


# The OpenAI error ``type`` vocabulary. ``rate_limit_error`` names a 429 the
# caller clears by waiting (OpenAI's own rate-limit code is
# ``rate_limit_exceeded``); clients such as Codex and DeepSeek Harness read
# ``insufficient_quota`` as an exhausted balance and replace the message with
# their own fixed billing text, so a wait-for-reset refusal must not wear it.
type OpenAIErrorType = Literal[
    "invalid_request_error",
    "authentication_error",
    "permission_error",
    "insufficient_quota",
    "rate_limit_error",
    "api_error",
]


class OpenAIErrorDetail(ContractModel):
    """One public OpenAI error without provider or credential details.

    Attributes:
        message: Diagnostic suitable for returning to the caller. Minimum length 1, maximum length
            2048.
        type: Public category of the protocol error.
        param: Field path associated with the error. Maximum length 512.
        code: Machine-readable failure category. Minimum length 1, maximum length 128.
        refusal_reason: The bounded refusal category, present only on a ``refusal`` error, so a
            caller reads which policy declined without any provider prose.
    """

    message: str = Field(min_length=1, max_length=2_048)
    type: OpenAIErrorType
    param: str | None = Field(default=None, max_length=512)
    code: str = Field(min_length=1, max_length=128)
    refusal_reason: GatewayRefusalReason | None = None


class OpenAIErrorEnvelope(ContractModel):
    """Top-level error shape parsed by official OpenAI clients.

    Attributes:
        error: Structured public error returned to the client.
    """

    error: OpenAIErrorDetail


class OpenAIProtocolError(GatewayProtocolError):
    """Field-specific public protocol error carrying its HTTP representation."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        error_type: OpenAIErrorType = "invalid_request_error",
        param: str | None = None,
        retry_after_seconds: int | None = None,
        refusal_reason: GatewayRefusalReason | None = None,
    ) -> None:
        """Create one sanitized public protocol failure.

        Args:
            status_code: HTTP status associated with the error.
            code: Stable machine-readable gateway code.
            message: Display-safe explanation and remediation.
            error_type: OpenAI error category.
            param: Exact public request field responsible for the error.
            retry_after_seconds: Optional positive wait advertised as ``Retry-After``.
            refusal_reason: Bounded refusal category, set only on a ``refusal``.
        """
        if retry_after_seconds is not None and retry_after_seconds <= 0:
            raise ValueError("retry_after_seconds must be positive")
        super().__init__(status_code=status_code, code=code, message=message)
        self.retry_after_seconds = retry_after_seconds
        self.detail = OpenAIErrorDetail(
            message=message,
            type=error_type,
            param=param,
            code=code,
            refusal_reason=refusal_reason,
        )

    def envelope(self) -> OpenAIErrorEnvelope:
        """Return the immutable OpenAI error envelope."""
        return OpenAIErrorEnvelope(error=self.detail)

    def json_body(self) -> JsonObject:
        """Return a JSON-compatible body suitable for an HTTP response.

        ``refusal_reason`` is additive: it appears only on a refusal, so every
        other error keeps its exact pre-existing envelope shape.
        """
        body = self.envelope().model_dump(mode="json")
        if self.detail.refusal_reason is None:
            error = body.get("error")
            if isinstance(error, dict):
                error.pop("refusal_reason", None)
        return body

    def headers(self) -> dict[str, str]:
        """Return transport headers implied by this error, such as ``Retry-After``."""
        if self.retry_after_seconds is None:
            return {}
        return {"Retry-After": str(self.retry_after_seconds)}


BROKEN_TOOL_CALL_CODE = "malformed_tool_call"
"""Public code when the model kept producing a broken tool call (native ``broken_tool_call``)."""

BROKEN_TOOL_CALL_MESSAGE = (
    "The model produced an invalid tool call for this conversation repeatedly. "
    "Retrying the same request will likely fail again; shorten or restructure "
    "the conversation, or try another model."
)
"""Caller sentence of :data:`BROKEN_TOOL_CALL_CODE`."""


def invalid_field(param: str, message: str | None = None) -> OpenAIProtocolError:
    """Build one field-specific invalid-request error.

    Args:
        param: Public request field path.
        message: Optional safe explanation.

    Returns:
        Stable invalid-parameter error.
    """
    return OpenAIProtocolError(
        status_code=400,
        code="invalid_parameter",
        message=message or f"Invalid value for '{param}'.",
        param=param,
    )


def unsupported_field(
    param: str, *, capability: bool = False, message: str | None = None
) -> OpenAIProtocolError:
    """Build one explicit unsupported field or capability error.

    Args:
        param: Public request field path.
        capability: Whether the field is conditionally supported by deployments.
        message: Optional safe explanation replacing the generic one.

    Returns:
        Stable pre-dispatch rejection.
    """
    code = "unsupported_capability" if capability else "unsupported_parameter"
    noun = "capability" if capability else "parameter"
    return OpenAIProtocolError(
        status_code=400,
        code=code,
        message=message
        or (
            f"The {noun} '{param}' is not supported by this gateway profile. "
            "Remove the field and resend the request."
        ),
        param=param,
    )


def public_failure_error(
    failure: GatewayFailure,
    *,
    param: str | None = None,
    now: datetime | None = None,
) -> OpenAIProtocolError:
    """Map one sanitized gateway failure to a stable public error.

    Quota exhaustion and provider throttling advertise a ``Retry-After`` wait. Gateway
    budgets are hard UTC-calendar-month allocations, so an exhausted quota reports the
    exact next month boundary as its reset time.

    Args:
        failure: Provider-neutral failure already stripped of sensitive details.
        param: Optional request field responsible for the failure.
        now: Injectable current UTC time used only to compute the quota reset boundary.

    Returns:
        OpenAI-shaped protocol error with no raw provider data.
    """
    mappings: dict[
        GatewayFailureClass,
        tuple[int, str, OpenAIErrorType],
    ] = {
        GatewayFailureClass.INVALID_REQUEST: (400, "invalid_request", "invalid_request_error"),
        GatewayFailureClass.UNSUPPORTED_CAPABILITY: (
            400,
            "unsupported_capability",
            "invalid_request_error",
        ),
        GatewayFailureClass.AUTHENTICATION: (401, "invalid_key", "authentication_error"),
        GatewayFailureClass.AUTHORIZATION: (403, "model_not_granted", "permission_error"),
        GatewayFailureClass.QUOTA_EXCEEDED: (429, "insufficient_quota", "insufficient_quota"),
        GatewayFailureClass.THROTTLED: (429, "unavailable_route", "api_error"),
        # 504 is replaced at the edge by the CDN's own "origin timed out"
        # page; a 503 keeps this retryable error visible to the caller.
        GatewayFailureClass.TIMEOUT: (503, "deadline_exceeded", "api_error"),
        GatewayFailureClass.CANCELLED: (499, "request_cancelled", "api_error"),
        GatewayFailureClass.GUARDRAIL: (400, "content_filter", "invalid_request_error"),
        # A refusal with no visible refusal text is the model's answer to the
        # request content, not a routing failure. OpenAI rejects such prompts
        # as a 400 ``invalid_request_error`` ("rejected as a result of our
        # safety system"); the provider billed the processed input, so a 502
        # would misdescribe a charged call as an infrastructure fault.
        GatewayFailureClass.REFUSAL: (400, "refusal", "invalid_request_error"),
        # The same family: the model's answer to the content was nothing. A
        # 4xx is what no OpenAI or Anthropic SDK auto-retries, so a
        # conversation that keeps yielding an empty turn surfaces once.
        GatewayFailureClass.EMPTY_COMPLETION: (400, "empty_completion", "invalid_request_error"),
        GatewayFailureClass.UNAVAILABLE: (503, "gateway_unavailable", "api_error"),
    }
    status, code, error_type = mappings.get(
        failure.failure_class,
        (502, "all_routes_failed", "api_error"),
    )
    detail_code = failure.safe_details.get("code")
    if (
        failure.failure_class is GatewayFailureClass.INVALID_REQUEST
        and isinstance(detail_code, str)
        and detail_code in {"invalid_parameter", "unsupported_parameter"}
    ):
        code = detail_code
        detail_param = failure.safe_details.get("param")
        if param is None and isinstance(detail_param, str):
            param = detail_param
    # A context-window overflow, the gateway's own estimate or a provider's
    # verdict, carries OpenAI's own code on every surface: Codex compacts on
    # it, and the Messages surface words it as Anthropic's "prompt is too
    # long" (``encode_messages::overflow`` in the native crate).
    if failure.failure_class is GatewayFailureClass.INVALID_REQUEST and (
        failure.context_window_rejected or detail_code == CONTEXT_LENGTH_EXCEEDED_CODE
    ):
        code = CONTEXT_LENGTH_EXCEEDED_CODE
    # The caller wording of the durable sentence; a relayed provider detail
    # rebuilds the message from the durable head below instead.
    message = caller_copy(failure.failure_class, failure.safe_message)
    if failure.failure_class is GatewayFailureClass.PROVIDER_QUOTA:
        # Match the native boundary. Custom origins stay opaque even for BYOK.
        if failure.tenant_origin:
            return OpenAIProtocolError(
                status_code=502,
                code="custom_endpoint_failed",
                message="your custom endpoint could not be reached or returned an invalid response",
                error_type="api_error",
            )
        if failure.customer_owned:
            return OpenAIProtocolError(
                status_code=400, code="provider_account_quota", message=failure.safe_message
            )
        message = "The model is temporarily unavailable. Please retry shortly."
    if (
        failure.failure_class is GatewayFailureClass.MALFORMED_RESPONSE
        and failure.malformed_tool_call
    ):
        # The model kept breaking its tool call: a 4xx no SDK retries, as above.
        status, code, error_type = 400, BROKEN_TOOL_CALL_CODE, "invalid_request_error"
        message = BROKEN_TOOL_CALL_MESSAGE
    if (
        failure.failure_class is GatewayFailureClass.INVALID_REQUEST
        and failure.provider_detail is not None
    ):
        message = failure.safe_message
        # The provider's own sentence names the field and the reason, so it
        # replaces the generic "verify the request fields" advice.
        message = f"{message.split(';')[0].strip()}: {failure.provider_detail}"
        if param is None and failure.rejected_parameter is not None:
            param = failure.rejected_parameter
    if failure.failure_class is GatewayFailureClass.UNSUPPORTED_CAPABILITY and isinstance(
        failure.safe_details.get("capability"), str
    ):
        if param is None:
            message = (
                "The requested capability is not supported by this model route. "
                "Remove the unsupported field or choose a different model."
            )
        else:
            message = (
                f"The capability '{param}' is not supported by this model route. "
                "Remove the field or choose a different model."
            )
    retry_after_seconds: int | None = None
    if failure.failure_class is GatewayFailureClass.THROTTLED:
        # A failure carrying its known throttle window advertises that wait
        # (floored at the default) so the header never contradicts the
        # message; without one the fixed default backoff applies.
        retry_after_seconds = max(
            THROTTLED_RETRY_AFTER_SECONDS,
            failure.retry_after_seconds or THROTTLED_RETRY_AFTER_SECONDS,
        )
    elif failure.failure_class in {GatewayFailureClass.UNAVAILABLE, GatewayFailureClass.TIMEOUT}:
        retry_after_seconds = UNAVAILABLE_RETRY_AFTER_SECONDS
    elif failure.failure_class is GatewayFailureClass.QUOTA_EXCEEDED:
        moment = now if now is not None else datetime.now(UTC)
        reset = _next_utc_month_start(moment)
        retry_after_seconds = max(1, math.ceil((reset - moment).total_seconds()))
        boundary = reset.isoformat().replace("+00:00", "Z")
        message = (
            f"{message}. The allocation resets at {boundary}; retry after that time "
            "or ask the gateway operator to raise the monthly budget."
        )
    # A refusal names its bounded category to the caller; an unnamed one is
    # explicitly ``unspecified`` so a client can always branch on the field.
    refusal_reason = (
        (failure.refusal_reason or GatewayRefusalReason.UNSPECIFIED)
        if failure.failure_class is GatewayFailureClass.REFUSAL
        else None
    )
    return OpenAIProtocolError(
        status_code=status,
        code=code,
        message=message,
        error_type=error_type,
        param=param,
        retry_after_seconds=retry_after_seconds,
        refusal_reason=refusal_reason,
    )


def validated_operation_headers(
    idempotency_key: str | None, client_request_id: str | None
) -> tuple[str | None, str | None]:
    """Validate the two caller identity headers as independent concepts.

    ``Idempotency-Key`` names one retriable operation and is the only header
    that keys replay and duplicate detection. ``X-Client-Request-Id`` is a
    caller correlation identity: Codex sends its session id there on every
    request of a session (captured live 2026-08-29), and the provider serves
    those requests without deduplication, so treating it as an operation key
    would reject the second request of every real session as a conflict. It
    is echoed on responses and scopes route affinity only, and the two
    headers may therefore carry different values.
    """
    for name, value in (
        ("Idempotency-Key", idempotency_key),
        ("X-Client-Request-Id", client_request_id),
    ):
        if value is not None and (
            not value or len(value) > 512 or any(ord(char) < 32 for char in value)
        ):
            raise invalid_field(name, f"{name} must be a non-empty display-safe value.")
    return idempotency_key, client_request_id


def _next_utc_month_start(moment: datetime) -> datetime:
    """Return the start of the UTC calendar month strictly after ``moment``.

    Args:
        moment: Timezone-aware current time.

    Returns:
        Midnight UTC on the first day of the following month.
    """
    anchored = moment.astimezone(UTC)
    if anchored.month == 12:
        return datetime(anchored.year + 1, 1, 1, tzinfo=UTC)
    return datetime(anchored.year, anchored.month + 1, 1, tzinfo=UTC)
