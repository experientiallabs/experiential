"""Exercise OpenAI batch uploads, lifecycle and result files over mock HTTP."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from exp.runtime.gateway.batch.contracts import BatchStatus, BatchSubmitError
from exp.runtime.gateway.batch.openai import OpenAIBatchClient
from exp.runtime.gateway.batch.providers_test import _job


def test_openai_submit_uploads_jsonl_then_creates_the_batch() -> None:
    """The upload carries per-line url/body and the create references the file."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        seen.append(request)
        if request.url.path == "/v1/files":
            assert b'"url": "/v1/chat/completions"' in request.content
            assert b'"model": "prov/model:batch"' in request.content
            rows = [
                json.loads(line)["body"]
                for line in request.content.splitlines()
                if line.startswith(b"{")
            ]
            assert rows[0]["safety_identifier"] == "caller-label"
            assert "safety_identifier" not in rows[1]
            return httpx.Response(200, json={"id": "file_prov"})
        assert request.url.path == "/v1/batches"
        body = json.loads(request.content)
        assert body == {
            "input_file_id": "file_prov",
            "endpoint": "/v1/chat/completions",
            "completion_window": "24h",
        }
        return httpx.Response(200, json={"id": "pb_9"})

    client = OpenAIBatchClient(transport=httpx.MockTransport(handler))
    job = _job("openai")
    first, second = job.lines
    labeled = first.model_copy(update={"body": {**first.body, "safety_identifier": "caller-label"}})
    job = job.model_copy(update={"lines": (labeled, second)})
    provider_id = asyncio.run(client.submit(job=job, api_key="sk-test"))
    assert provider_id == "pb_9"
    assert seen[0].headers["authorization"] == "Bearer sk-test"


def test_openai_poll_maps_status_counts_and_failure() -> None:
    """A failed provider batch surfaces its error data content-free."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        return httpx.Response(
            200,
            json={
                "id": "pb_1",
                "status": "failed",
                "request_counts": {"total": 2, "completed": 1, "failed": 1},
                "errors": {"data": [{"message": "input malformed"}]},
            },
        )

    client = OpenAIBatchClient(transport=httpx.MockTransport(handler))
    snapshot = asyncio.run(client.poll(job=_job("openai"), api_key="sk"))
    assert snapshot.status is BatchStatus.FAILED
    assert snapshot.completed == 1 and snapshot.failed == 1
    assert snapshot.failure_message is not None


def test_openai_results_merge_output_and_error_files() -> None:
    """Both result files parse into per-line results with usage."""
    output_line = {
        "id": "r1",
        "custom_id": "line-0",
        "response": {
            "status_code": 200,
            "body": {"usage": {"prompt_tokens": 7, "completion_tokens": 9}},
        },
        "error": None,
    }
    error_line = {"id": "r2", "custom_id": "line-1", "response": None, "error": {"code": "bad"}}

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        if request.url.path == "/v1/batches/pb_1":
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "output_file_id": "fo",
                    "error_file_id": "fe",
                },
            )
        if request.url.path == "/v1/files/fo/content":
            return httpx.Response(200, text=json.dumps(output_line))
        assert request.url.path == "/v1/files/fe/content"
        return httpx.Response(200, text=json.dumps(error_line))

    client = OpenAIBatchClient(transport=httpx.MockTransport(handler))
    results = asyncio.run(client.results(job=_job("openai"), api_key="sk"))
    by_id = {result.custom_id: result for result in results}
    assert by_id["line-0"].output_tokens == 9 and by_id["line-0"].error is None
    assert by_id["line-1"].error == {"code": "bad"}


def test_openai_cancel_posts_the_cancel_route() -> None:
    """Cancellation posts to the provider's cancel action."""
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        paths.append(request.url.path)
        return httpx.Response(200, json={"id": "pb_1", "status": "cancelling"})

    client = OpenAIBatchClient(transport=httpx.MockTransport(handler))
    asyncio.run(client.cancel(job=_job("openai"), api_key="sk"))
    assert paths == ["/v1/batches/pb_1/cancel"]


def test_openai_provider_error_maps_to_submit_error() -> None:
    """A 500 from the provider raises provider_error naming the status."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        return httpx.Response(500, json={"error": "boom"})

    client = OpenAIBatchClient(transport=httpx.MockTransport(handler))
    with pytest.raises(BatchSubmitError, match="status 500: boom"):
        asyncio.run(client.poll(job=_job("openai"), api_key="sk"))


def test_openai_results_carry_cached_and_reasoning_subsets() -> None:
    """Retain cached input and reasoning in OpenAI batch usage.

    Chat-shaped usage names cached prompt tokens and reasoning; total_tokens decides
    whether reasoning was reported additively (fold) or as a subset (pass through).
    """
    subset = {
        "custom_id": "line-0",
        "response": {
            "status_code": 200,
            "body": {
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 40,
                    "total_tokens": 140,
                    "prompt_tokens_details": {"cached_tokens": 60},
                    "completion_tokens_details": {"reasoning_tokens": 8},
                }
            },
        },
        "error": None,
    }
    additive = {
        "custom_id": "line-1",
        "response": {
            "status_code": 200,
            "body": {
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 40,
                    "total_tokens": 148,
                    "completion_tokens_details": {"reasoning_tokens": 8},
                }
            },
        },
        "error": None,
    }
    responses_shaped = {
        "custom_id": "line-2",
        "response": {
            "status_code": 200,
            "body": {
                "usage": {
                    "input_tokens": 50,
                    "output_tokens": 20,
                    "total_tokens": 70,
                    "input_tokens_details": {"cached_tokens": 25},
                    "output_tokens_details": {"reasoning_tokens": 5},
                }
            },
        },
        "error": None,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        if request.url.path == "/v1/batches/pb_1":
            return httpx.Response(200, json={"status": "completed", "output_file_id": "fo"})
        assert request.url.path == "/v1/files/fo/content"
        return httpx.Response(
            200, text="\n".join(json.dumps(line) for line in (subset, additive, responses_shaped))
        )

    client = OpenAIBatchClient(transport=httpx.MockTransport(handler))
    by_id = {r.custom_id: r for r in asyncio.run(client.results(job=_job("openai"), api_key="sk"))}
    assert (by_id["line-0"].input_tokens, by_id["line-0"].output_tokens) == (100, 40)
    assert by_id["line-0"].cached_input_tokens == 60
    assert by_id["line-0"].reasoning_tokens == 8
    assert by_id["line-0"].cache_creation_input_tokens is None
    assert (by_id["line-1"].input_tokens, by_id["line-1"].output_tokens) == (100, 48)
    assert by_id["line-1"].cached_input_tokens is None
    assert by_id["line-1"].reasoning_tokens == 8
    assert (by_id["line-2"].input_tokens, by_id["line-2"].output_tokens) == (50, 20)
    assert by_id["line-2"].cached_input_tokens == 25
    assert by_id["line-2"].reasoning_tokens == 5


def test_progress_counts_read_tolerantly() -> None:
    """Handle partial provider progress reports.

    request_counts only drive the public object and polling, never money, so a
    malformed count reads as zero instead of wedging the poller.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        return httpx.Response(
            200,
            json={
                "id": "pb_1",
                "status": "in_progress",
                "request_counts": {"total": 2, "completed": True, "failed": -1},
            },
        )

    snapshot = asyncio.run(
        OpenAIBatchClient(transport=httpx.MockTransport(handler)).poll(
            job=_job("openai"), api_key="sk"
        )
    )
    assert snapshot.status is BatchStatus.IN_PROGRESS
    assert (snapshot.completed, snapshot.failed) == (0, 0)


def test_malformed_usage_values_fail_the_line_with_a_safe_message() -> None:
    """Isolate invalid usage to a sanitized line failure.

    A negative usage count is a malformed provider response: the line
    fails (502 malformed_response) with the synchronous lane's sanitized message and
    zero usage, never a served line settled at no cost, and never provider text.
    """
    output_line = {
        "id": "r1",
        "custom_id": "line-0",
        "response": {
            "status_code": 200,
            "body": {"usage": {"prompt_tokens": -7, "completion_tokens": 9}},
        },
        "error": None,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        if request.url.path == "/v1/batches/pb_1":
            return httpx.Response(200, json={"status": "completed", "output_file_id": "fo"})
        return httpx.Response(200, text=json.dumps(output_line))

    client = OpenAIBatchClient(transport=httpx.MockTransport(handler))
    results = asyncio.run(client.results(job=_job("openai"), api_key="sk"))
    assert results[0].status_code == 502 and results[0].response is None
    assert results[0].error == {
        "type": "malformed_response",
        "message": "provider returned a malformed response; retry the request",
    }
    assert (results[0].input_tokens, results[0].output_tokens) == (0, 0)
