"""OpenRouter beta batches with a single model and inline results."""

from __future__ import annotations

import json

import httpx

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.batch.contracts import (
    BatchJob,
    BatchLine,
    BatchLineResult,
    BatchStatus,
    BatchSubmitError,
    BatchSurface,
)
from exp.runtime.gateway.batch.provider_http import (
    batch_http_client,
    checked_response,
    created_batch_id,
)
from exp.runtime.gateway.batch.provider_results import (
    openai_status,
    parse_output_line,
    progress_count,
)
from exp.runtime.gateway.batch.providers import ProviderBatchSnapshot

OPENROUTER_HOST = "openrouter.ai"


class OpenRouterBatchClient:
    """OpenRouter beta batches: inline requests, inline results, no cancel."""

    provider = "openrouter"
    supports_cancel = False
    requires_uniform_model = True
    surfaces: tuple[BatchSurface, ...] = ("/v1/chat/completions", "/v1/responses", "/v1/messages")
    _base = f"https://{OPENROUTER_HOST}/api/beta"

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        """Bind an optional injected transport for tests."""
        self._transport = transport

    def line_request(self, line: BatchLine) -> JsonObject:
        """The caller's body as shaped; the model rides the batch, not the line."""
        return dict(line.body)

    async def submit(self, *, job: BatchJob, api_key: str) -> str:
        """Create one batch; endpoint and model serialize before requests."""
        model = job.lines[0].provider_model
        # The API stream-parses the body, so endpoint and model must appear
        # before the requests array; dict insertion order carries that.
        payload = {
            "endpoint": job.surface,
            "model": model,
            "requests": [
                {"custom_id": line.custom_id, "body": self.line_request(line)} for line in job.lines
            ],
        }
        async with batch_http_client(self._transport) as client:
            response = await client.post(
                f"{self._base}/batches",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
            return created_batch_id(response)

    async def poll(self, *, job: BatchJob, api_key: str) -> ProviderBatchSnapshot:
        """Read the batch object; the status vocabulary mirrors OpenAI's."""
        async with batch_http_client(self._transport) as client:
            response = await client.get(
                f"{self._base}/batches/{job.provider_batch_id}",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            body = checked_response(response, action="batch poll")
        counts = body.get("request_counts")
        counts = counts if isinstance(counts, dict) else {}
        status = openai_status(str(body.get("status", "in_progress")))
        error = body.get("error")
        failure = json.dumps(error)[:2_000] if isinstance(error, dict) else None
        return ProviderBatchSnapshot(
            status=status,
            completed=progress_count(counts, "completed"),
            failed=progress_count(counts, "failed"),
            results_ready=status is BatchStatus.COMPLETED,
            failure_message=failure,
        )

    async def results(self, *, job: BatchJob, api_key: str) -> list[BatchLineResult]:
        """Parse the inline results array of one completed batch."""
        async with batch_http_client(self._transport) as client:
            response = await client.get(
                f"{self._base}/batches/{job.provider_batch_id}",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            body = checked_response(response, action="batch poll")
        raw_results = body.get("results")
        parsed: list[BatchLineResult] = []
        if isinstance(raw_results, list):
            for raw in raw_results:
                if isinstance(raw, dict):
                    result = parse_output_line(raw)
                    if result is not None:
                        parsed.append(result)
        return parsed

    async def cancel(self, *, job: BatchJob, api_key: str) -> None:
        """Refuse cancellation: the provider exposes no cancel endpoint."""
        raise BatchSubmitError(
            "openrouter batches cannot be cancelled; the job runs to completion",
            code="cancel_unsupported",
        )
