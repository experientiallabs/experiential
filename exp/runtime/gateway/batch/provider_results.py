"""Decode shared batch progress fields and per-line outcomes for settlement."""

from __future__ import annotations

import logging

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.batch.contracts import BatchLineResult, BatchStatus, BatchSubmitError
from exp.runtime.gateway.batch.line_wire import line_usage
from exp.runtime.gateway.contracts import GatewayFailureClass, GatewayUsage
from exp.runtime.models.providers.errors import ProviderResponseError, normalized_provider_failure

_LOGGER = logging.getLogger(__name__)


def openai_status(raw: str) -> BatchStatus:
    """Map one OpenAI-vocabulary status string onto the shared enum."""
    try:
        return BatchStatus(raw)
    except ValueError:
        _LOGGER.warning("unknown provider batch status %r treated as in_progress", raw)
        return BatchStatus.IN_PROGRESS


def progress_count(counts: JsonObject, key: str) -> int:
    """Read one progress count field tolerantly, defaulting to zero.

    Progress counts (``request_counts``) only drive the public batch object
    and the poller's terminal decision; money settles from the per-line
    results, which are read strictly. A malformed count must therefore never
    wedge polling, so a bool, negative, or non-integer value reads as zero.
    """
    value = counts.get(key, 0)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return 0
    return value


def line_result(
    custom_id: str,
    status_code: int,
    *,
    usage: GatewayUsage,
    response: JsonObject | None = None,
    error: JsonObject | None = None,
) -> BatchLineResult:
    """Build one line result carrying the provider's reported usage in full.

    ``usage`` is read from the provider's own body (``line_usage``), which for
    a translated result differs from the rendered response: the Message keeps
    the cache legs the rendered surface may not carry. An error result carries
    usage only when the provider served the line and its result could not be
    rendered; every other error result reports zero.
    """
    return BatchLineResult(
        custom_id=custom_id,
        status_code=status_code,
        response=response,
        error=error,
        input_tokens=usage.input_tokens or 0,
        output_tokens=usage.output_tokens or 0,
        cached_input_tokens=usage.cached_input_tokens,
        cache_creation_input_tokens=usage.cache_creation_input_tokens,
        reasoning_tokens=usage.reasoning_tokens,
    )


def unrenderable_line(
    custom_id: str, exc: ProviderResponseError | BatchSubmitError, *, usage: GatewayUsage
) -> BatchLineResult:
    """Fail one served line whose result the engine could not read or render.

    The caller-visible error object carries only the synchronous lane's
    sanitized failure message for a malformed provider response, never text
    derived from the provider body; a stored line body that no longer decodes
    (an engine-authored message) is reported as it is. The provider served
    the line, so its reported usage rides the result and still bills.
    """
    if isinstance(exc, ProviderResponseError):
        failure = normalized_provider_failure(exc)
        error: JsonObject = {
            "type": GatewayFailureClass.MALFORMED_RESPONSE.value,
            "message": failure.safe_message,
        }
    else:
        error = {"type": "invalid_request", "message": exc.message}
    return line_result(custom_id, 502, usage=usage, error=error)


def parse_output_line(raw: JsonObject) -> BatchLineResult | None:
    """Parse one OpenAI-shaped output JSONL object into a line result."""
    custom_id = raw.get("custom_id")
    if not isinstance(custom_id, str) or not custom_id:
        return None
    error = raw.get("error")
    response = raw.get("response")
    if isinstance(response, dict) and response.get("body") is not None:
        body = response.get("body")
        status_code = response.get("status_code")
        code = status_code if isinstance(status_code, int) else 200
        if not isinstance(body, dict):
            return None
        if code >= 400:
            return BatchLineResult(custom_id=custom_id, status_code=code, error=body)
        try:
            usage = line_usage(body)
        except ProviderResponseError as exc:
            # A malformed usage value fails the line as the synchronous lane
            # fails a malformed response; it never settles at zero tokens.
            return unrenderable_line(
                custom_id, exc, usage=GatewayUsage(input_tokens=0, output_tokens=0)
            )
        return line_result(custom_id, code, usage=usage, response=body)
    if isinstance(error, dict):
        return BatchLineResult(custom_id=custom_id, status_code=500, error=error)
    return None
