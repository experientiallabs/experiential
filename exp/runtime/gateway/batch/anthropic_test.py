"""Exercise Message Batches and translated results over a mock HTTP transport."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable

import httpx
import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.batch.anthropic import ANTHROPIC_HOST, AnthropicBatchClient
from exp.runtime.gateway.batch.contracts import BatchStatus, BatchSubmitError
from exp.runtime.gateway.batch.providers_test import _job


def test_anthropic_submit_sends_inline_requests_with_version_header() -> None:
    """Requests carry custom_id plus params, under the versioned headers."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        assert request.url.path == "/v1/messages/batches"
        assert request.headers["anthropic-version"] == "2023-06-01"
        assert request.headers["x-api-key"] == "ak"
        body = json.loads(request.content)
        assert body["requests"][0]["custom_id"] == "line-0"
        assert body["requests"][0]["params"]["model"] == "prov/model:batch"
        return httpx.Response(200, json={"id": "mb_1"})

    client = AnthropicBatchClient(transport=httpx.MockTransport(handler))
    assert asyncio.run(client.submit(job=_job("anthropic"), api_key="ak")) == "mb_1"


def test_anthropic_poll_maps_processing_states() -> None:
    """Map provider batch statuses to completion or failure."""

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        return httpx.Response(
            200,
            json={
                "processing_status": "ended",
                "request_counts": {
                    "processing": 0,
                    "succeeded": 1,
                    "errored": 1,
                    "canceled": 0,
                    "expired": 1,
                },
            },
        )

    client = AnthropicBatchClient(transport=httpx.MockTransport(handler))
    snapshot = asyncio.run(client.poll(job=_job("anthropic"), api_key="ak"))
    assert snapshot.status is BatchStatus.COMPLETED
    assert snapshot.completed == 1 and snapshot.failed == 2


def test_anthropic_chat_lines_submit_as_translated_messages_params() -> None:
    """Send translated Messages parameters for each Chat line.

    A Chat Completions job on the Anthropic client crosses to Messages params per line:
    no OpenAI fields reach the wire, and the streaming flag is absent.
    """
    seen: list[JsonObject] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "mb_chat"})

    client = AnthropicBatchClient(transport=httpx.MockTransport(handler))
    job = _job("anthropic", surface="/v1/chat/completions")
    assert asyncio.run(client.submit(job=job, api_key="ak")) == "mb_chat"
    requests = seen[0]["requests"]
    assert isinstance(requests, list) and len(requests) == 2
    first = requests[0]
    assert isinstance(first, dict) and first["custom_id"] == "line-0"
    params = first["params"]
    assert isinstance(params, dict)
    assert params["model"] == "prov/model:batch"
    assert params["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi 0"}]}]
    assert params["max_tokens"] == 16
    assert "stream" not in params
    assert client.surfaces == ("/v1/messages", "/v1/chat/completions", "/v1/responses")


def _anthropic_results_client(lines: list[JsonObject]) -> AnthropicBatchClient:
    """Serve one batch object plus the given results JSONL over the exact host."""
    rendered = "\n".join(json.dumps(line) for line in lines)

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        if request.url.path == "/v1/messages/batches/pb_1":
            return httpx.Response(
                200, json={"results_url": f"https://{ANTHROPIC_HOST}/v1/batches/pb_1/results"}
            )
        return httpx.Response(200, text=rendered)

    return AnthropicBatchClient(transport=httpx.MockTransport(handler))


def test_anthropic_chat_job_results_render_chat_completions_with_cache_usage() -> None:
    """Return Chat results with the original Messages cache usage.

    Each succeeded Message renders as the caller's chat.completion; the line's usage
    fields still come from Anthropic's own usage object (cache legs intact).
    """
    client = _anthropic_results_client(
        [
            {
                "custom_id": "line-0",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": "prov/model",
                        "content": [{"type": "text", "text": "Hello."}],
                        "stop_reason": "end_turn",
                        "usage": {
                            "input_tokens": 15,
                            "cache_creation_input_tokens": 4501,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 4,
                        },
                    },
                },
            },
            {
                "custom_id": "line-1",
                "result": {
                    "type": "succeeded",
                    "message": {"content": "not-a-list", "stop_reason": "end_turn"},
                },
            },
            {
                "custom_id": "unknown-line",
                "result": {
                    "type": "succeeded",
                    "message": {"content": [{"type": "text", "text": "stray"}]},
                },
            },
        ]
    )
    job = _job("anthropic", surface="/v1/chat/completions")
    results = {r.custom_id: r for r in asyncio.run(client.results(job=job, api_key="ak"))}
    served = results["line-0"]
    assert served.response is not None and served.response["object"] == "chat.completion"
    assert served.response["model"] == "model-batch"
    choices = served.response["choices"]
    assert isinstance(choices, list) and isinstance(choices[0], dict)
    assert choices[0]["finish_reason"] == "stop"
    message = choices[0]["message"]
    assert isinstance(message, dict) and message["content"] == "Hello."
    assert served.response["usage"] == {
        "prompt_tokens": 4516,
        "completion_tokens": 4,
        "total_tokens": 4520,
        "prompt_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 4501},
        "completion_tokens_details": None,
    }
    assert (served.input_tokens, served.output_tokens) == (4516, 4)
    assert served.cached_input_tokens == 0 and served.cache_creation_input_tokens == 4501
    # A Message the renderer cannot read fails only its line, with the sync
    # lane's sanitized malformed-response message rather than provider text.
    broken = results["line-1"]
    assert broken.error is not None and broken.status_code == 502
    assert broken.failure_reason == "provider returned a malformed response; retry the request"
    # A result for a line the job never carried keeps the provider's object.
    stray = results["unknown-line"]
    assert stray.response == {"content": [{"type": "text", "text": "stray"}]}


def test_anthropic_ended_batch_reports_the_cancelled_line_count() -> None:
    """Count cancelled lines in a finished Anthropic batch.

    An ended batch is COMPLETED at the provider seam whatever the job intent; the
    lines Anthropic cut ride the snapshot as cancelled_lines for the engine to judge.
    """

    def ended(canceled: int) -> Callable[[httpx.Request], httpx.Response]:
        """Serve one ended batch object with the given canceled count."""

        def handler(request: httpx.Request) -> httpx.Response:
            """Serve the scripted provider response for this exchange."""
            return httpx.Response(
                200,
                json={
                    "processing_status": "ended",
                    "request_counts": {
                        "processing": 0,
                        "succeeded": 2 - canceled,
                        "errored": 0,
                        "canceled": canceled,
                        "expired": 0,
                    },
                },
            )

        return handler

    cancelling = _job("anthropic").model_copy(update={"status": BatchStatus.CANCELLING})
    cut = asyncio.run(
        AnthropicBatchClient(transport=httpx.MockTransport(ended(1))).poll(
            job=cancelling, api_key="ak"
        )
    )
    assert cut.status is BatchStatus.COMPLETED and cut.results_ready
    assert (cut.completed, cut.failed, cut.cancelled_lines) == (1, 1, 1)
    ran = asyncio.run(
        AnthropicBatchClient(transport=httpx.MockTransport(ended(0))).poll(
            job=cancelling, api_key="ak"
        )
    )
    assert ran.status is BatchStatus.COMPLETED and ran.cancelled_lines == 0
    canceling = _job("anthropic")

    def mid_cancel(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        return httpx.Response(
            200, json={"processing_status": "canceling", "request_counts": {"processing": 2}}
        )

    pending = asyncio.run(
        AnthropicBatchClient(transport=httpx.MockTransport(mid_cancel)).poll(
            job=canceling, api_key="ak"
        )
    )
    assert pending.status is BatchStatus.CANCELLING and not pending.results_ready


def test_anthropic_results_follow_only_the_exact_host() -> None:
    """A spoofed results_url is refused before any credentialed fetch."""

    def spoofed(request: httpx.Request) -> httpx.Response:
        """Serve a batch object whose results_url points off the exact host."""
        return httpx.Response(
            200,
            json={"results_url": f"https://{ANTHROPIC_HOST}.evil.example/v1/results"},
        )

    client = AnthropicBatchClient(transport=httpx.MockTransport(spoofed))
    with pytest.raises(BatchSubmitError, match="outside"):
        asyncio.run(client.results(job=_job("anthropic"), api_key="ak"))


def test_anthropic_results_parse_succeeded_and_errored_lines() -> None:
    """The results JSONL maps message and error result kinds."""
    lines = "\n".join(
        [
            json.dumps(
                {
                    "custom_id": "line-0",
                    "result": {
                        "type": "succeeded",
                        "message": {"usage": {"input_tokens": 2, "output_tokens": 3}},
                    },
                }
            ),
            json.dumps(
                {
                    "custom_id": "line-1",
                    "result": {"type": "errored", "error": {"type": "invalid_request"}},
                }
            ),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        """Serve the scripted provider response for this exchange."""
        if request.url.path == "/v1/messages/batches/pb_1":
            return httpx.Response(
                200, json={"results_url": f"https://{ANTHROPIC_HOST}/v1/batches/pb_1/results"}
            )
        return httpx.Response(200, text=lines)

    client = AnthropicBatchClient(transport=httpx.MockTransport(handler))
    results = asyncio.run(client.results(job=_job("anthropic"), api_key="ak"))
    assert results[0].output_tokens == 3 and results[0].error is None
    assert results[1].error == {"type": "invalid_request"}


def test_anthropic_results_fold_cache_legs_into_input_and_name_the_subsets() -> None:
    """Preserve cache read and write subsets inside total input.

    Anthropic reports input_tokens EXCLUDING the cache legs; the line total folds
    them in (as the synchronous normalizer does) and names read and creation subsets.
    """
    client = _anthropic_results_client(
        [
            {
                "custom_id": "line-0",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "usage": {
                            "input_tokens": 15,
                            "cache_creation_input_tokens": 4501,
                            "cache_read_input_tokens": 0,
                            "output_tokens": 4,
                        }
                    },
                },
            },
            {
                "custom_id": "line-1",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "usage": {
                            "input_tokens": 9,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 4501,
                            "output_tokens": 16,
                        }
                    },
                },
            },
        ]
    )
    results = {
        r.custom_id: r for r in asyncio.run(client.results(job=_job("anthropic"), api_key="ak"))
    }
    written = results["line-0"]
    assert (written.input_tokens, written.output_tokens) == (4516, 4)
    assert written.cached_input_tokens == 0
    assert written.cache_creation_input_tokens == 4501
    assert written.reasoning_tokens is None
    read = results["line-1"]
    assert (read.input_tokens, read.output_tokens) == (4510, 16)
    assert read.cached_input_tokens == 4501
    assert read.cache_creation_input_tokens is None


def test_anthropic_canceled_and_expired_lines_carry_a_reason() -> None:
    """Results Anthropic never served carry no error object; the line still names why."""
    client = _anthropic_results_client(
        [
            {"custom_id": "line-0", "result": {"type": "canceled"}},
            {"custom_id": "line-1", "result": {"type": "expired"}},
            {
                "custom_id": "line-2",
                "result": {
                    "type": "errored",
                    "error": {
                        "type": "error",
                        "error": {"type": "invalid_request_error", "message": "max_tokens: 0"},
                    },
                },
            },
        ]
    )
    results = asyncio.run(client.results(job=_job("anthropic", lines=3), api_key="ak"))
    assert [r.error is not None for r in results] == [True, True, True]
    assert results[0].failure_reason == "the provider canceled this request before it completed"
    assert results[1].failure_reason == "the provider expired this request before it completed"
    # An errored result keeps the provider's error object verbatim, and the
    # reason is the nested actionable message, not the outer envelope type.
    assert results[2].error is not None and results[2].error["type"] == "error"
    assert results[2].failure_reason == "max_tokens: 0"


def test_unrenderable_result_error_carries_only_the_sanitized_message() -> None:
    """Keep provider details out of rendering errors.

    A served Message the renderer cannot read fails with the synchronous lane's
    safe message, not text derived from the provider body, and keeps its usage.
    """
    client = _anthropic_results_client(
        [
            {
                "custom_id": "line-0",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "content": "\x1b[31mnot-a-list",
                        "usage": {"input_tokens": 5, "output_tokens": 1},
                    },
                },
            }
        ]
    )
    results = asyncio.run(
        client.results(job=_job("anthropic", surface="/v1/chat/completions"), api_key="ak")
    )
    assert results[0].error == {
        "type": "malformed_response",
        "message": "provider returned a malformed response; retry the request",
    }
    assert (results[0].input_tokens, results[0].output_tokens) == (5, 1)


def test_anthropic_success_without_a_message_and_unknown_result_types_name_themselves() -> None:
    """Diagnose missing Messages results and unknown result kinds.

    A succeeded row lacking a message object is a malformed result with its own
    reason; a result type Anthropic never documented is named unknown, not None.
    """
    client = _anthropic_results_client(
        [
            {"custom_id": "line-0", "result": {"type": "succeeded", "message": "nope"}},
            {"custom_id": "line-1", "result": {}},
        ]
    )
    results = asyncio.run(client.results(job=_job("anthropic"), api_key="ak"))
    assert results[0].status_code == 502 and results[0].error is not None
    assert results[0].failure_reason == "the provider reported success without a message object"
    assert (results[0].input_tokens, results[0].output_tokens) == (0, 0)
    assert results[1].error == {
        "type": "unknown",
        "message": "the provider reported this request as unknown",
    }


def test_malformed_anthropic_usage_fails_with_a_safe_message() -> None:
    """A boolean usage count fails its line without disclosing provider text."""
    anthropic = _anthropic_results_client(
        [
            {
                "custom_id": "line-0",
                "result": {
                    "type": "succeeded",
                    "message": {
                        "content": [{"type": "text", "text": "ok"}],
                        "usage": {"input_tokens": 2, "output_tokens": True},
                    },
                },
            }
        ]
    )
    failed = asyncio.run(anthropic.results(job=_job("anthropic"), api_key="ak"))
    assert failed[0].status_code == 502
    assert failed[0].failure_reason == "provider returned a malformed response; retry the request"
