"""OpenAI Batch API requests, status polling and JSONL output files."""

from __future__ import annotations

import json

import httpx

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.batch.contracts import (
    COMPLETION_WINDOW,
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

OPENAI_HOST = "api.openai.com"


class OpenAIBatchClient:
    """OpenAI Batch API: file upload, batch creation, polling, output files."""

    provider = "openai"
    supports_cancel = True
    requires_uniform_model = False
    surfaces: tuple[BatchSurface, ...] = ("/v1/chat/completions", "/v1/responses")
    _base = f"https://{OPENAI_HOST}/v1"

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        """Bind an optional injected transport for tests."""
        self._transport = transport

    def line_request(self, line: BatchLine) -> JsonObject:
        """The caller's body under the provider model id; the wire is native."""
        return {**line.body, "model": line.provider_model}

    async def submit(self, *, job: BatchJob, api_key: str) -> str:
        """Upload the input JSONL then create the provider batch."""
        payload = "\n".join(
            json.dumps(
                {
                    "custom_id": line.custom_id,
                    "method": "POST",
                    "url": line.surface,
                    "body": self.line_request(line),
                }
            )
            for line in job.lines
        ).encode("utf-8")
        headers = {"Authorization": f"Bearer {api_key}"}
        async with batch_http_client(self._transport) as client:
            upload = await client.post(
                f"{self._base}/files",
                headers=headers,
                data={"purpose": "batch"},
                files={"file": ("batch.jsonl", payload, "application/jsonl")},
            )
            uploaded = checked_response(upload, action="file upload")
            file_id = uploaded.get("id")
            if not isinstance(file_id, str) or not file_id:
                raise BatchSubmitError("provider file upload returned no file id")
            created = await client.post(
                f"{self._base}/batches",
                headers=headers,
                json={
                    "input_file_id": file_id,
                    "endpoint": job.surface,
                    "completion_window": COMPLETION_WINDOW,
                },
            )
            return created_batch_id(created)

    async def poll(self, *, job: BatchJob, api_key: str) -> ProviderBatchSnapshot:
        """Read the provider batch object and map its status and counts."""
        headers = {"Authorization": f"Bearer {api_key}"}
        async with batch_http_client(self._transport) as client:
            response = await client.get(
                f"{self._base}/batches/{job.provider_batch_id}", headers=headers
            )
            body = checked_response(response, action="batch poll")
        counts = body.get("request_counts")
        counts = counts if isinstance(counts, dict) else {}
        status = openai_status(str(body.get("status", "in_progress")))
        errors = body.get("errors")
        failure: str | None = None
        if status is BatchStatus.FAILED and isinstance(errors, dict):
            failure = json.dumps(errors.get("data", []))[:2_000]
        return ProviderBatchSnapshot(
            status=status,
            completed=progress_count(counts, "completed"),
            failed=progress_count(counts, "failed"),
            results_ready=status is BatchStatus.COMPLETED,
            failure_message=failure,
        )

    async def results(self, *, job: BatchJob, api_key: str) -> list[BatchLineResult]:
        """Download and parse the output and error files of one finished job."""
        headers = {"Authorization": f"Bearer {api_key}"}
        parsed: list[BatchLineResult] = []
        async with batch_http_client(self._transport) as client:
            poll = await client.get(
                f"{self._base}/batches/{job.provider_batch_id}", headers=headers
            )
            body = checked_response(poll, action="batch poll")
            for key in ("output_file_id", "error_file_id"):
                file_id = body.get(key)
                if not isinstance(file_id, str) or not file_id:
                    continue
                content = await client.get(f"{self._base}/files/{file_id}/content", headers=headers)
                if content.status_code >= 400:
                    raise BatchSubmitError(
                        f"provider result download failed with status {content.status_code}",
                        code="provider_error",
                    )
                for raw_line in content.text.splitlines():
                    text = raw_line.strip()
                    if not text:
                        continue
                    raw = json.loads(text)
                    if isinstance(raw, dict):
                        result = parse_output_line(raw)
                        if result is not None:
                            parsed.append(result)
        return parsed

    async def cancel(self, *, job: BatchJob, api_key: str) -> None:
        """Request cancellation of one provider batch."""
        headers = {"Authorization": f"Bearer {api_key}"}
        async with batch_http_client(self._transport) as client:
            response = await client.post(
                f"{self._base}/batches/{job.provider_batch_id}/cancel", headers=headers
            )
            checked_response(response, action="batch cancel")
