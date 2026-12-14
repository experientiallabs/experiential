"""Tests for native OpenAI Responses requests, embeddings and usage accounting."""

from __future__ import annotations

import pytest

from exp.common.core.artifacts import JsonObject, JsonValue
from exp.common.models import (
    EmbeddingClient,
    ModelClient,
    ToolCall,
    ToolChoice,
    Usage,
)
from exp.runtime.models.providers.errors import (
    ProviderResponseError,
    ProviderRetryableResponseError,
)
from exp.runtime.models.providers.openai import (
    OpenAIClient,
    openai_responses_request,
    openai_responses_response,
)
from exp.runtime.models.providers.openai_compatible_test import _relay_payload, _request, _snapshot
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.retry import RetryPolicy
from exp.runtime.transport.scripted import ScriptedJsonTransport


def test_openai_responses_client_preserves_native_tool_wire_usage_and_identity() -> None:
    """Direct OpenAI uses Responses, not the compatible chat-completions shape."""
    transport = ScriptedJsonTransport(
        [
            JsonHttpResponse(
                status_code=200,
                body={
                    "id": "resp_native",
                    "object": "response",
                    "created_at": 1.0,
                    "status": "completed",
                    "model": "gpt-5.4-2026-08-11",
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "call-new",
                            "name": "create_ticket",
                            "arguments": '{"priority":"urgent"}',
                        }
                    ],
                    "usage": {
                        "input_tokens": 13,
                        "output_tokens": 5,
                        "total_tokens": 18,
                        "input_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 0},
                        "output_tokens_details": {"reasoning_tokens": 0},
                    },
                },
            )
        ]
    )
    client = OpenAIClient(
        model=_snapshot("openai", "gpt-5.4"),
        api_key="fixture-openai-key",
        base_url="https://openai.fixture/v1",
        transport=transport,
    )

    response = client.complete(_request(tool_choice=ToolChoice(name="create_ticket")))

    assert isinstance(client, ModelClient)
    assert isinstance(client, EmbeddingClient)
    assert response.model.model_id == "gpt-5.4-2026-08-11"
    assert response.output.tool_calls == (
        ToolCall(
            call_id="call-new",
            name="create_ticket",
            arguments={"priority": "urgent"},
            raw_arguments='{"priority":"urgent"}',
        ),
    )
    assert response.economics.usage == Usage(
        input_tokens=13,
        output_tokens=5,
        cached_input_tokens=4,
        cache_write_input_tokens=0,
        reasoning_tokens=0,
    )
    url, headers, payload = transport.requests[0]
    assert url == "https://openai.fixture/v1/responses"
    assert headers["Authorization"] == "Bearer fixture-openai-key"
    assert payload["store"] is False
    assert payload["stream"] is False
    assert payload["tool_choice"] == {"type": "function", "name": "create_ticket"}
    inputs = payload["input"]
    assert isinstance(inputs, list)
    assert inputs[1] == {
        "type": "function_call",
        "call_id": "call-old",
        "name": "create_ticket",
        "arguments": '{"priority": "normal"}',
    }


def test_openai_reasoning_model_declarations_shape_the_wire_payload() -> None:
    """A no-temperature declaration drops the parameter and a pinned effort is sent verbatim."""
    transport = ScriptedJsonTransport(
        [
            JsonHttpResponse(
                status_code=200,
                body={
                    "id": "resp_reasoning",
                    "object": "response",
                    "created_at": 1.0,
                    "status": "completed",
                    "model": "gpt-5.6-luna",
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_reasoning",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                        }
                    ],
                },
            )
        ]
    )
    client = OpenAIClient(
        model=_snapshot("openai", "gpt-5.6-luna"),
        api_key="fixture-openai-key",
        base_url="https://openai.fixture/v1",
        transport=transport,
        supports_temperature=False,
        supports_reasoning=True,
        reasoning_effort="xhigh",
    )

    client.complete(_request())

    payload = transport.requests[0][2]
    assert "temperature" not in payload
    assert "top_p" not in payload
    assert payload["reasoning"] == {"effort": "xhigh"}


def test_openai_responses_forwards_top_p_on_sampling_models() -> None:
    """Direct OpenAI Responses keeps caller nucleus sampling on the native wire."""
    payload = openai_responses_request(
        "gpt-5.4",
        _request(top_p=1.0),
        supports_temperature=True,
        supports_reasoning=False,
    )

    assert payload["temperature"] == 0.2
    assert payload["top_p"] == 1.0


def test_openai_reasoning_model_omits_top_p_before_dispatch() -> None:
    """Pinned-sampling OpenAI models omit top_p instead of failing the request."""
    transport = ScriptedJsonTransport(
        [
            JsonHttpResponse(
                status_code=200,
                body={
                    "id": "resp_visible",
                    "object": "response",
                    "created_at": 2.0,
                    "status": "completed",
                    "model": "gpt-5.6-luna",
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_visible",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                        }
                    ],
                },
            )
        ]
    )
    client = OpenAIClient(
        model=_snapshot("openai", "gpt-5.6-luna"),
        api_key="fixture-openai-key",
        base_url="https://openai.fixture/v1",
        transport=transport,
        supports_temperature=False,
        supports_reasoning=True,
        reasoning_effort="xhigh",
    )

    client.complete(_request(top_p=1.0))
    assert "top_p" not in transport.requests[0].payload


def test_openai_embeddings_use_the_shared_normalized_response_contract() -> None:
    """Direct OpenAI reuses only the common non-streaming embedding conversion."""
    transport = ScriptedJsonTransport(
        [
            JsonHttpResponse(
                status_code=200,
                body={
                    "data": [
                        {"index": 0, "embedding": [3.0, 4.0]},
                        {"index": 1, "embedding": [0.0, 2.0]},
                    ]
                },
            )
        ]
    )
    client = OpenAIClient(
        model=_snapshot("openai", "text-embedding-3-small"),
        api_key="fixture-openai-key",
        base_url="https://openai.fixture/v1",
        transport=transport,
    )

    embeddings = client.embed(("first", "second"))

    assert tuple(item.values for item in embeddings) == ((0.6, 0.8), (0.0, 1.0))
    assert transport.requests[0][0] == "https://openai.fixture/v1/embeddings"


def _reasoning_only_response() -> JsonHttpResponse:
    """Return one incomplete Responses payload whose output is only hidden reasoning."""
    return JsonHttpResponse(
        status_code=200,
        body={
            "id": "resp_reasoning_only",
            "object": "response",
            "created_at": 1.0,
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "model": "gpt-5.6-luna",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "output": [{"type": "reasoning", "id": "rs_only", "summary": []}],
            "usage": {
                "input_tokens": 20,
                "output_tokens": 4_096,
                "total_tokens": 4_116,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 4_096},
            },
        },
    )


def test_openai_reasoning_only_allowance_stop_is_not_redrawn() -> None:
    """A known allowance stop cannot select a later successful model draw."""
    transport = ScriptedJsonTransport(
        [
            _reasoning_only_response(),
            JsonHttpResponse(
                status_code=200,
                body={
                    "id": "resp_visible",
                    "object": "response",
                    "created_at": 2.0,
                    "status": "completed",
                    "model": "gpt-5.6-luna",
                    "parallel_tool_calls": True,
                    "tool_choice": "auto",
                    "tools": [],
                    "output": [
                        {
                            "type": "message",
                            "id": "msg_visible",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
                        }
                    ],
                },
            ),
        ]
    )
    client = OpenAIClient(
        model=_snapshot("openai", "gpt-5.6-luna"),
        api_key="fixture-openai-key",
        base_url="https://openai.fixture/v1",
        transport=transport,
        retry_policy=RetryPolicy(maximum_attempts=2, initial_delay_seconds=0.0),
    )

    with pytest.raises(ProviderRetryableResponseError, match="no text or tool call") as raised:
        client.complete(_request())
    assert raised.value.hit_length_limit is True
    assert raised.value.response_body == _reasoning_only_response().body
    assert len(transport.requests) == 1


def test_openai_reasoning_only_output_retains_its_length_signal_and_body() -> None:
    """An empty allowance stop retains its wire evidence without retrying or faking output."""
    transport = ScriptedJsonTransport([_reasoning_only_response(), _reasoning_only_response()])
    client = OpenAIClient(
        model=_snapshot("openai", "gpt-5.6-luna"),
        api_key="fixture-openai-key",
        base_url="https://openai.fixture/v1",
        transport=transport,
        retry_policy=RetryPolicy(maximum_attempts=2, initial_delay_seconds=0.0),
    )

    with pytest.raises(ProviderRetryableResponseError, match="no text or tool call") as raised:
        client.complete(_request())

    assert raised.value.hit_length_limit is True
    assert raised.value.response_body == _reasoning_only_response().body
    assert len(transport.requests) == 1


@pytest.mark.parametrize("split", [None, {"ttl_30m_tokens": 10, "ttl_12h_tokens": 20}])
def test_responses_twelve_hour_write_subset_survives_sdk_conversion(
    split: JsonObject | None,
) -> None:
    """OpenAI's ``cache_write_tokens_details.ttl_12h_tokens`` lands on the write subset."""
    details: JsonObject = {"cached_tokens": 10, "cache_write_tokens": 30}
    if split is not None:
        details["cache_write_tokens_details"] = split
    payload: JsonObject = {
        "id": "resp_fixture",
        "object": "response",
        "created_at": 1.0,
        "status": "completed",
        "model": "fixture",
        "parallel_tool_calls": True,
        "tool_choice": "auto",
        "tools": [],
        "output": [
            {
                "type": "message",
                "id": "msg_fixture",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "done", "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "input_tokens_details": details,
            "output_tokens_details": {"reasoning_tokens": 7},
        },
    }
    response = openai_responses_response(payload, configured_model=_snapshot(), latency_seconds=1)
    assert response.economics.usage is not None
    assert response.economics.usage.cache_write_12h_input_tokens == (None if split is None else 20)
    # A 12-hour request bills split-less writes at 12 hours, as the native parser does.
    requested = openai_responses_response(
        payload,
        configured_model=_snapshot(),
        latency_seconds=1,
        twelve_hour_writes_requested=True,
    )
    assert requested.economics.usage is not None
    assert requested.economics.usage.cache_write_12h_input_tokens == (30 if split is None else 20)


@pytest.mark.parametrize("hour", [True, False, "2", 2.0, -1])
def test_responses_ttl_extra_requires_an_actual_nonnegative_integer(hour: JsonValue) -> None:
    """An untyped SDK extra cannot coerce a boolean, string or float into billed usage."""
    payload = _relay_payload(responses=True)
    usage = payload["usage"]
    assert isinstance(usage, dict)
    usage.pop("unreported_token_details")
    details = usage["input_tokens_details"]
    assert isinstance(details, dict)
    details["cache_write_tokens"] = 4
    details["cache_write_1h_tokens"] = hour
    with pytest.raises(ProviderResponseError, match="observability"):
        openai_responses_response(payload, configured_model=_snapshot(), latency_seconds=1)
