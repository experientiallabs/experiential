"""Anthropic Message Batches with per-line translation to the caller's surface."""

from __future__ import annotations

import json
import time

import httpx
from pydantic import JsonValue

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.batch.contracts import (
    BatchJob,
    BatchLine,
    BatchLineResult,
    BatchStatus,
    BatchSubmitError,
    BatchSurface,
)
from exp.runtime.gateway.batch.line_wire import (
    anthropic_line_params,
    anthropic_result_body,
    line_usage,
)
from exp.runtime.gateway.batch.provider_http import (
    batch_http_client,
    checked_response,
    created_batch_id,
    require_exact_host,
)
from exp.runtime.gateway.batch.provider_results import (
    line_result,
    progress_count,
    unrenderable_line,
)
from exp.runtime.gateway.batch.providers import ProviderBatchSnapshot
from exp.runtime.gateway.contracts import GatewayUsage
from exp.runtime.models.providers.errors import ProviderResponseError

ANTHROPIC_HOST = "api.anthropic.com"
_ANTHROPIC_VERSION = "2023-06-01"

_ANTHROPIC_UNSERVED_REASONS: dict[str, str] = {
    "canceled": "the provider canceled this request before it completed",
    "expired": "the provider expired this request before it completed",
}


def _anthropic_line_error(kind: JsonValue | None, error: JsonValue | None) -> JsonObject:
    """Shape one non-succeeded Anthropic result as a line error with a reason.

    An ``errored`` result carries the provider's own error object (its
    ``message`` is the reason). ``canceled`` and ``expired`` results carry no
    error object at all, so the reason is written here: the host ledgers the
    line as failed WITH a cause, never as completed with zero tokens. A
    result type the provider never documented is named as ``unknown``.
    """
    if isinstance(error, dict):
        return error
    name = kind if isinstance(kind, str) and kind else "unknown"
    return {
        "type": name,
        "message": _ANTHROPIC_UNSERVED_REASONS.get(
            name, f"the provider reported this request as {name}"
        ),
    }


class AnthropicBatchClient:
    """Anthropic Message Batches: inline requests, results via a returned URL."""

    provider = "anthropic"
    supports_cancel = True
    requires_uniform_model = False
    surfaces: tuple[BatchSurface, ...] = ("/v1/messages", "/v1/chat/completions", "/v1/responses")
    _base = f"https://{ANTHROPIC_HOST}/v1"

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        """Bind an optional injected transport for tests."""
        self._transport = transport

    def _headers(self, api_key: str) -> dict[str, str]:
        """Build the versioned Anthropic auth headers."""
        return {"x-api-key": api_key, "anthropic-version": _ANTHROPIC_VERSION}

    def line_request(self, line: BatchLine) -> JsonObject:
        """Messages params for one line, translated from its surface when needed."""
        return anthropic_line_params(line)

    async def submit(self, *, job: BatchJob, api_key: str) -> str:
        """Create one message batch with every line inline."""
        requests = [
            {"custom_id": line.custom_id, "params": self.line_request(line)} for line in job.lines
        ]
        async with batch_http_client(self._transport) as client:
            response = await client.post(
                f"{self._base}/messages/batches",
                headers=self._headers(api_key),
                json={"requests": requests},
            )
            return created_batch_id(response)

    async def poll(self, *, job: BatchJob, api_key: str) -> ProviderBatchSnapshot:
        """Map Anthropic processing status onto the shared vocabulary."""
        async with batch_http_client(self._transport) as client:
            response = await client.get(
                f"{self._base}/messages/batches/{job.provider_batch_id}",
                headers=self._headers(api_key),
            )
            body = checked_response(response, action="batch poll")
        counts = body.get("request_counts")
        counts = counts if isinstance(counts, dict) else {}
        processing = str(body.get("processing_status", "in_progress"))
        succeeded = progress_count(counts, "succeeded")
        canceled = progress_count(counts, "canceled")
        errored = progress_count(counts, "errored") + canceled + progress_count(counts, "expired")
        if processing == "ended":
            # Anthropic ends a canceled batch with the same "ended" status as a
            # completed one; only the per-line counts say what happened, so
            # the cut is reported as cancelled_lines and the engine, which
            # holds the caller's persisted cancellation intent, picks the
            # terminal status.
            status = BatchStatus.COMPLETED
        elif processing == "canceling":
            status = BatchStatus.CANCELLING
        else:
            status = BatchStatus.IN_PROGRESS
        return ProviderBatchSnapshot(
            status=status,
            completed=succeeded,
            failed=errored,
            cancelled_lines=canceled,
            results_ready=processing == "ended",
        )

    async def results(self, *, job: BatchJob, api_key: str) -> list[BatchLineResult]:
        """Fetch the results JSONL from the batch's exact-host-checked URL."""
        async with batch_http_client(self._transport) as client:
            response = await client.get(
                f"{self._base}/messages/batches/{job.provider_batch_id}",
                headers=self._headers(api_key),
            )
            body = checked_response(response, action="batch poll")
            results_url = body.get("results_url")
            if not isinstance(results_url, str) or not results_url:
                return []
            content = await client.get(
                require_exact_host(results_url, ANTHROPIC_HOST),
                headers=self._headers(api_key),
            )
            if content.status_code >= 400:
                raise BatchSubmitError(
                    f"provider result download failed with status {content.status_code}",
                    code="provider_error",
                )
        parsed: list[BatchLineResult] = []
        lines_by_id = {line.custom_id: line for line in job.lines}
        created_at = time.time()
        for raw_line in content.text.splitlines():
            text = raw_line.strip()
            if not text:
                continue
            raw = json.loads(text)
            if not isinstance(raw, dict):
                continue
            custom_id = raw.get("custom_id")
            result = raw.get("result")
            if not isinstance(custom_id, str) or not isinstance(result, dict):
                continue
            kind = result.get("type")
            if kind != "succeeded":
                parsed.append(
                    BatchLineResult(
                        custom_id=custom_id,
                        status_code=500,
                        error=_anthropic_line_error(kind, result.get("error")),
                    )
                )
                continue
            message = result.get("message")
            if not isinstance(message, dict):
                parsed.append(
                    BatchLineResult(
                        custom_id=custom_id,
                        status_code=502,
                        error={
                            "type": "malformed_response",
                            "message": "the provider reported success without a message object",
                        },
                    )
                )
                continue
            try:
                usage = line_usage(message)
            except ProviderResponseError as exc:
                parsed.append(
                    unrenderable_line(
                        custom_id, exc, usage=GatewayUsage(input_tokens=0, output_tokens=0)
                    )
                )
                continue
            line = lines_by_id.get(custom_id)
            if line is None:
                # A result for a line this job never submitted cannot be
                # rendered in a surface; the Message stays as the provider
                # sent it and the engine drops the unmatched custom id.
                parsed.append(line_result(custom_id, 200, usage=usage, response=message))
                continue
            try:
                body = anthropic_result_body(
                    line,
                    message,
                    request_id=f"{job.batch_id}:{custom_id}",
                    created_at=created_at,
                )
            except (ProviderResponseError, BatchSubmitError) as exc:
                # The provider served the line, so its reported usage rides
                # the error result and still bills; the caller learns the
                # result could not be rendered in their surface.
                parsed.append(unrenderable_line(custom_id, exc, usage=usage))
                continue
            parsed.append(line_result(custom_id, 200, usage=usage, response=body))
        return parsed

    async def cancel(self, *, job: BatchJob, api_key: str) -> None:
        """Request cancellation of one message batch."""
        async with batch_http_client(self._transport) as client:
            response = await client.post(
                f"{self._base}/messages/batches/{job.provider_batch_id}/cancel",
                headers=self._headers(api_key),
            )
            checked_response(response, action="batch cancel")
