"""Protocol normalization preserves evidence while removing transport credentials."""

import json
import time
import zlib
from dataclasses import replace

import brotli
import pytest
import zstandard

from exp.common.core.artifacts import JsonObject, JsonValue, SourceIdentity
from exp.common.traces.ingest.otlp import normalize_otlp_payload
from exp.runtime.capture.normalization import CapturedExchange, capture_protocol, normalize_exchange


def _exchange(**changes: str | bytes | int | bool) -> CapturedExchange:
    """Return a bounded synthetic request and response for this test."""
    exchange = CapturedExchange(
        protocol="responses",
        host="api.openai.com",
        path="/v1/responses",
        started_ns=time.time_ns(),
        ended_ns=time.time_ns(),
        request=b'{"model":"gpt-test","input":"hello"}',
        response=b'{"model":"gpt-test","output":[],"usage":{"input_tokens":3,"output_tokens":7}}',
        status=200,
    )
    return replace(exchange, **changes)


def _attributes(exchange: CapturedExchange) -> JsonObject:
    """Normalize a synthetic exchange through the canonical OTLP contract."""
    payload = json.loads(normalize_exchange(exchange, max_body_bytes=4096)[0])
    result = normalize_otlp_payload(
        payload, source=SourceIdentity(kind="otlp", source_id="synthetic-capture")
    )
    assert result.issues == ()
    assert len(result.traces) == 1
    assert result.traces[0].conversation_id is None
    return result.traces[0].spans[0].attributes


def test_known_usage_and_redacted_copies_normalize_through_existing_cloud_contract() -> None:
    """Preserve known usage while stripping credential fields from copied payloads."""
    request = json.dumps(
        {
            "model": "gpt-test",
            "input": "hello Bearer TOP-SECRET",
            "api_key": "TOP-SECRET",
            "metadata": {"Cookie": "private-cookie", "token": "sk-proj-abcdefghijklmnop"},
        }
    ).encode()
    payload = normalize_exchange(_exchange(request=request), max_body_bytes=4096)[0]
    assert b"TOP-SECRET" not in payload
    assert b"private-cookie" not in payload
    assert b"sk-proj-" not in payload
    attributes = _attributes(_exchange(request=request))
    assert attributes["gen_ai.usage.input_tokens"] == 3
    assert attributes["gen_ai.usage.output_tokens"] == 7


@pytest.mark.parametrize("protocol", ["responses", "chat"])
@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("array_arguments", [False, True])
def test_json_tool_arguments_redact_known_credentials_in_every_uploaded_copy(
    protocol: str, streamed: bool, array_arguments: bool
) -> None:
    """Request history and returned tool arguments redact known keys inside JSON strings."""
    canary = "SYNTHETIC_CAPTURE_PASSWORD_CANARY"
    arguments: JsonValue = {
        "password": canary,
        "nested": [{"api_key": canary}],
        "query": "retain useful tool content",
        "events": [
            "login",
            "logout",
            {"arguments": '{"city":"SF"}', "partial_json": "literal value"},
        ],
    }
    if array_arguments:
        arguments = [arguments]
    encoded = json.dumps(arguments)
    if protocol == "responses":
        tool: JsonObject = {"type": "function_call", "name": "lookup", "arguments": encoded}
        request: JsonObject = {"model": "gpt-test", "input": [tool]}
        response: JsonObject = {"model": "gpt-test", "output": [tool]}
        events = [{"type": "response.completed", "response": response}]
    else:
        tool = {"type": "function", "function": {"name": "lookup", "arguments": encoded}}
        message: JsonObject = {"role": "assistant", "tool_calls": [tool]}
        request = {"model": "gpt-test", "messages": [message]}
        response = {"model": "gpt-test", "choices": [{"message": message}]}
        midpoint = len(encoded) // 2
        events = [
            {
                "model": "gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"name": "lookup", "arguments": encoded[:midpoint]},
                                }
                            ]
                        },
                    }
                ],
            },
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {"index": 0, "function": {"arguments": encoded[midpoint:]}}
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        ]
    body = (
        b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
        if streamed
        else json.dumps(response).encode()
    )
    exchange = _exchange(
        protocol=protocol,
        request=json.dumps(request).encode(),
        response=body,
        response_content_type="text/event-stream" if streamed else "application/json",
    )
    payload = normalize_exchange(exchange, max_body_bytes=4096)[0]
    assert canary.encode() not in payload
    attributes = _attributes(exchange)
    for key in ("gen_ai.input.messages", "gen_ai.output.messages"):
        messages = json.loads(str(attributes[key]))
        captured_tool = messages[0] if protocol == "responses" else messages[0]["tool_calls"][0]
        captured_arguments = (
            captured_tool["arguments"]
            if protocol == "responses"
            else captured_tool["function"]["arguments"]
        )
        assert isinstance(captured_arguments, str)
        decoded = json.loads(captured_arguments)
        if array_arguments:
            decoded = decoded[0]
        assert decoded == {
            "password": "[REDACTED]",
            "nested": [{"api_key": "[REDACTED]"}],
            "query": "retain useful tool content",
            "events": [
                "login",
                "logout",
                {"arguments": '{"city":"SF"}', "partial_json": "literal value"},
            ],
        }


@pytest.mark.parametrize(
    "arguments",
    [' { "query" : ["keep formatting", 2] }\n', '"a scalar"'],
)
def test_benign_json_tool_arguments_keep_original_string(arguments: str) -> None:
    """Argument redaction never reformats benign valid JSON."""
    request = {"model": "gpt-test", "input": [{"type": "function_call", "arguments": arguments}]}
    attributes = _attributes(_exchange(request=json.dumps(request).encode()))
    assert json.loads(str(attributes["exp.capture.request"]))["input"][0]["arguments"] == arguments


@pytest.mark.parametrize(
    "arguments", ['{"password":"ordinary-secret', "Bearer ordinary-secret", ""]
)
def test_malformed_tool_arguments_are_redacted(arguments: str) -> None:
    """Unreadable arguments cannot skip field-aware credential redaction."""
    request = {
        "model": "gpt-test",
        "input": [{"type": "function_call", "arguments": arguments}],
    }
    exchange = _exchange(request=json.dumps(request).encode())
    payload = normalize_exchange(exchange, max_body_bytes=4096)[0]
    assert b"ordinary-secret" not in payload
    attributes = _attributes(exchange)
    captured = json.loads(str(attributes["exp.capture.request"]))
    assert captured["input"][0]["arguments"] == "[REDACTED_INVALID_TOOL_ARGUMENTS]"


@pytest.mark.parametrize("protocol", ["responses", "chat", "messages"])
def test_interrupted_tool_streams_redact_partial_credentials_everywhere(protocol: str) -> None:
    """Incomplete tool JSON and isolated argument fragments cannot survive in raw events."""
    canary = "SYNTHETIC_PARTIAL_PASSWORD_CANARY"
    fragments = ['{"password":"', canary]
    events: list[JsonObject]
    if protocol == "responses":
        events = [
            {"type": "response.output_text.delta", "delta": "retain ordinary output"},
        ]
        for fragment in fragments:
            events.append({"type": "response.function_call_arguments.delta", "delta": fragment})
    elif protocol == "chat":
        events = [
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "content": "retain ordinary output Bearer "
                            if index == 0
                            else "SYNTHETIC_SPLIT_SECRET",
                            "tool_calls": [{"index": 0, "function": {"arguments": fragment}}],
                        },
                    }
                ]
            }
            for index, fragment in enumerate(fragments)
        ]
    else:
        events = [
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": "retain ordinary output Bearer "},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "SYNTHETIC_SPLIT_SECRET"},
            },
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "tool", "name": "lookup", "input": {}},
            },
        ]
        for fragment in fragments:
            events.append(
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": fragment},
                }
            )
    body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    body += b'data: {"password":"' + canary.encode() + b'",\n\n'
    payload = normalize_exchange(
        _exchange(
            protocol=protocol,
            response=body,
            response_content_type="text/event-stream",
            failed=True,
        ),
        max_body_bytes=4096,
    )[0]
    assert canary.encode() not in payload
    assert b"SYNTHETIC_SPLIT_SECRET" not in payload
    assert b"[REDACTED_INVALID_TOOL_ARGUMENTS]" in payload
    assert b"retain ordinary output" in payload


def test_custom_tool_freeform_input_remains_captured() -> None:
    """Custom tool input uses its own freeform field and is unaffected by JSON argument rules."""
    request = {
        "model": "gpt-test",
        "input": [{"type": "custom_tool_call", "name": "shell", "input": "echo hello"}],
    }
    attributes = _attributes(_exchange(request=json.dumps(request).encode()))
    assert json.loads(str(attributes["exp.capture.request"]))["input"][0]["input"] == "echo hello"


@pytest.mark.parametrize("nesting", [60, 1500])
def test_deep_json_tool_arguments_are_bounded_and_redacted(nesting: int) -> None:
    """Parsed deep values and parser recursion failures cannot retain known credentials."""
    canary = "SYNTHETIC_DEEP_CREDENTIAL_CANARY"
    arguments = "[" * nesting + json.dumps({"password": canary}) + "]" * nesting
    request = {"model": "gpt-test", "input": [{"type": "function_call", "arguments": arguments}]}
    payload = normalize_exchange(
        _exchange(request=json.dumps(request).encode()), max_body_bytes=4096
    )[0]
    assert canary.encode() not in payload
    assert b"[REDACTED_DEEP_VALUE]" in payload


def test_cancelled_sse_keeps_request_and_complete_events_without_inventing_usage() -> None:
    """Retain interrupted stream evidence without manufacturing token counts."""
    body = b'data: {"type":"response.output_text.delta","delta":"partial"}\n\ndata: {"type":'
    attributes = _attributes(
        _exchange(response=body, response_content_type="text/event-stream", failed=True)
    )
    assert "gen_ai.usage.input_tokens" not in attributes
    assert "partial" in str(attributes["exp.capture.events"])
    assert attributes["exp.capture.interrupted"] is True


@pytest.mark.parametrize("streamed", [True, False])
@pytest.mark.parametrize("completed", [True, False])
def test_terminal_response_survives_later_transport_failure(
    streamed: bool, completed: bool
) -> None:
    """A disconnect after provider completion cannot turn a finished model call into a failure."""
    response = {
        "id": "resp_test_completion",
        "status": "completed" if completed else "incomplete",
        "model": "test",
        "output": [],
        "metadata": {"record_id": 18446744073709551617},
        "usage": {"input_tokens": 23, "output_tokens": 17},
    }
    body = json.dumps(response).encode()
    if streamed:
        event = {"type": f"response.{response['status']}", "response": response}
        body = b"data: " + json.dumps(event).encode() + b"\n\n"
    exchange = _exchange(
        response=body,
        response_content_type="text/event-stream" if streamed else "application/json",
        failed=True,
    )
    attributes = _attributes(exchange)
    assert attributes["exp.capture.transport_error"] is True
    assert attributes["exp.capture.interrupted"] is not completed
    assert attributes["gen_ai.usage.input_tokens"] == 23
    assert attributes["gen_ai.usage.output_tokens"] == 17
    assert json.loads(str(attributes["exp.capture.response"]))["metadata"] == response["metadata"]
    assert "exp.capture.events" not in attributes
    span = json.loads(normalize_exchange(exchange, max_body_bytes=4096)[0])["resourceSpans"][0][
        "scopeSpans"
    ][0]["spans"][0]
    assert span["status"]["code"] == (1 if completed else 2)


@pytest.mark.parametrize("protocol", ["chat", "messages"])
@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize("provider_error", [False, True])
def test_stream_completion_and_provider_errors_remain_separate_from_transport_errors(
    protocol: str, completed: bool, provider_error: bool
) -> None:
    """Terminal SSE events survive late disconnects without masking actual provider failures."""
    events: list[JsonObject]
    if protocol == "messages":
        events = [
            {"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
            {"type": "message_delta", "usage": {"output_tokens": 7}},
        ]
        if completed:
            events.append({"type": "message_stop"})
    else:
        events = [{"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 7}}]
    if provider_error:
        events.append({"type": "error", "error": {"type": "overloaded_error"}})
    body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    if protocol == "chat" and completed:
        body += b"data: [DONE]\n\n"
    exchange = _exchange(
        protocol=protocol, response=body, response_content_type="text/event-stream", failed=True
    )
    attributes = _attributes(exchange)
    assert attributes["exp.capture.completed"] is completed
    assert attributes["exp.capture.interrupted"] is not completed
    assert attributes["gen_ai.usage.input_tokens"] == 3
    assert attributes["gen_ai.usage.output_tokens"] == 7
    span = json.loads(normalize_exchange(exchange, max_body_bytes=4096)[0])["resourceSpans"][0][
        "scopeSpans"
    ][0]["spans"][0]
    assert span["status"]["code"] == (2 if provider_error or not completed else 1)


@pytest.mark.parametrize("encoding", ["gzip", "deflate", "br", "zstd"])
@pytest.mark.parametrize("completed", [False, True])
def test_interrupted_compressed_sse_retains_complete_events_without_compression_footer(
    encoding: str, completed: bool
) -> None:
    """A missing compression footer must not discard already received model output or usage."""
    body = b'data: {"type":"response.output_text.delta","delta":"retained text"}\n\n'
    if completed:
        body += b'data: {"type":"response.completed","response":{"output":[],'
        body += b'"usage":{"input_tokens":3,"output_tokens":7}}}\n\n'
    if encoding == "br":
        brotli_compressor = brotli.Compressor()
        compressed = brotli_compressor.process(body) + brotli_compressor.flush()
    elif encoding == "zstd":
        zstd_compressor = zstandard.ZstdCompressor().compressobj()
        compressed = zstd_compressor.compress(body) + zstd_compressor.flush(
            zstandard.COMPRESSOBJ_FLUSH_BLOCK
        )
    else:
        compressor = zlib.compressobj(wbits=31 if encoding == "gzip" else 15)
        compressed = compressor.compress(body) + compressor.flush(zlib.Z_SYNC_FLUSH)
    exchange = _exchange(
        response=compressed,
        response_encoding=encoding,
        response_content_type="text/event-stream",
        failed=True,
    )
    attributes = _attributes(exchange)
    assert attributes["exp.capture.interrupted"] is not completed
    assert attributes["exp.capture.completed"] is completed
    if completed:
        assert attributes["gen_ai.usage.input_tokens"] == 3
        assert attributes["gen_ai.usage.output_tokens"] == 7
    else:
        assert "retained text" in str(attributes["exp.capture.events"])
        assert "gen_ai.usage.input_tokens" not in attributes


@pytest.mark.parametrize("encoding", ["gzip", "deflate", "br"])
@pytest.mark.parametrize("oversized", [False, True])
def test_partial_compression_never_invents_a_terminal_event_or_bypasses_limits(
    encoding: str, oversized: bool
) -> None:
    """Incomplete SSE records and excessive decompression cannot produce reported usage."""
    body = b'data: {"type":"response.completed","response":{"usage":'
    body += b'{"input_tokens":3,"output_tokens":7}}}'
    if oversized:
        body += b"\n\n:" + b"x" * 5000 + b"\n\n"
    if encoding == "br":
        brotli_compressor = brotli.Compressor()
        compressed = brotli_compressor.process(body) + brotli_compressor.flush()
    else:
        compressor = zlib.compressobj(wbits=31 if encoding == "gzip" else 15)
        compressed = compressor.compress(body) + compressor.flush(zlib.Z_SYNC_FLUSH)
    attributes = _attributes(
        _exchange(
            response=compressed,
            response_encoding=encoding,
            response_content_type="text/event-stream",
            failed=True,
        )
    )
    assert attributes["exp.capture.completed"] is False
    assert attributes["exp.capture.interrupted"] is True
    assert "gen_ai.usage.input_tokens" not in attributes


@pytest.mark.parametrize("encoding", ["gzip", "deflate", "br"])
def test_complete_http_response_still_requires_a_complete_compression_frame(encoding: str) -> None:
    """Partial decompression is restricted to transport-interrupted SSE captures."""
    body = b'data: {"type":"response.completed","response":{"output":[]}}\n\n'
    if encoding == "br":
        brotli_compressor = brotli.Compressor()
        compressed = brotli_compressor.process(body) + brotli_compressor.flush()
    else:
        compressor = zlib.compressobj(wbits=31 if encoding == "gzip" else 15)
        compressed = compressor.compress(body) + compressor.flush(zlib.Z_SYNC_FLUSH)
    with pytest.raises(ValueError, match="incomplete"):
        _attributes(
            _exchange(
                response=compressed,
                response_encoding=encoding,
                response_content_type="text/event-stream",
                failed=False,
            )
        )


def test_anthropic_stream_merges_tool_arguments_and_usage() -> None:
    """Reconstruct Anthropic tool input and token counts from stream events."""
    events = [
        {
            "type": "message_start",
            "message": {"model": "claude-test", "usage": {"input_tokens": 9}},
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "tool_use", "name": "f", "id": "t", "input": {}},
        },
        {"type": "content_block_stop", "index": 99},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"partial_json": '{"x":18446744073709551617,"password":"TOOL_SECRET"}'},
        },
        {"type": "message_delta", "usage": {"output_tokens": 4}},
    ]
    body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    attributes = _attributes(
        _exchange(
            protocol="messages",
            request=b'{"model":"claude-test","messages":[{"role":"user","content":"go"}]}',
            response=body,
            response_content_type="text/event-stream",
        )
    )
    raw_response = attributes["exp.capture.response"]
    assert isinstance(raw_response, str)
    response = json.loads(raw_response)
    assert response["content"][0]["input"] == {
        "x": 18446744073709551617,
        "password": "[REDACTED]",
    }
    assert "TOOL_SECRET" not in str(attributes)
    assert "capture_input_source_json" not in str(attributes)
    assert attributes["gen_ai.usage.input_tokens"] == 9
    assert attributes["gen_ai.usage.output_tokens"] == 4


def _anthropic_usage_attributes(usage: JsonObject, *, streamed: bool) -> JsonObject:
    """Normalize the same synthetic Anthropic usage through JSON or separate SSE events."""
    if streamed:
        initial = {key: value for key, value in usage.items() if key != "output_tokens"}
        events = [
            {"type": "message_start", "message": {"usage": initial}},
            {"type": "message_delta", "usage": {"output_tokens": usage["output_tokens"]}},
        ]
        response = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    else:
        response = json.dumps({"content": [], "usage": usage}).encode()
    return _attributes(
        _exchange(
            protocol="messages",
            response=response,
            response_content_type="text/event-stream" if streamed else "application/json",
        )
    )


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize(
    ("cache_usage", "expected_input"),
    [
        ({}, 3),
        ({"cache_creation_input_tokens": 100}, 103),
        ({"cache_read_input_tokens": 1_000}, 1_003),
        ({"cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}, 3),
        (
            {
                "cache_creation_input_tokens": 100,
                "cache_read_input_tokens": 1_000,
                "cache_creation": {
                    "ephemeral_5m_input_tokens": 40,
                    "ephemeral_1h_input_tokens": 60,
                },
            },
            1_103,
        ),
    ],
)
def test_anthropic_input_total_includes_cache_once_and_preserves_raw_usage(
    streamed: bool, cache_usage: JsonObject, expected_input: int
) -> None:
    """Count each Anthropic input category once without changing the copied provider breakdown."""
    usage: JsonObject = {"input_tokens": 3, "output_tokens": 7, **cache_usage}
    attributes = _anthropic_usage_attributes(usage, streamed=streamed)
    assert attributes["gen_ai.usage.input_tokens"] == expected_input
    assert attributes["gen_ai.usage.output_tokens"] == 7
    assert json.loads(str(attributes["exp.capture.response"]))["usage"] == usage


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("cache_key", ["cache_creation_input_tokens", "cache_read_input_tokens"])
@pytest.mark.parametrize("invalid", [True, -1, None, "100", 100.0])
def test_anthropic_invalid_cache_count_keeps_total_usage_unknown(
    streamed: bool, cache_key: str, invalid: JsonValue
) -> None:
    """An invalid reported cache category cannot produce a misleading complete token total."""
    usage: JsonObject = {"input_tokens": 3, "output_tokens": 7, cache_key: invalid}
    attributes = _anthropic_usage_attributes(usage, streamed=streamed)
    assert "gen_ai.usage.input_tokens" not in attributes
    assert "gen_ai.usage.output_tokens" not in attributes
    assert json.loads(str(attributes["exp.capture.response"]))["usage"] == usage


@pytest.mark.parametrize("protocol", ["responses", "chat"])
@pytest.mark.parametrize("streamed", [False, True])
def test_openai_cached_input_is_already_in_the_provider_total(
    protocol: str, streamed: bool
) -> None:
    """Preserve OpenAI's inclusive total without adding its nested cached-token breakdown."""
    if protocol == "responses":
        usage = {
            "input_tokens": 1_003,
            "output_tokens": 7,
            "input_tokens_details": {"cached_tokens": 1_000},
        }
        response = {"output": [], "usage": usage}
        events = [{"type": "response.completed", "response": response}]
    else:
        usage = {
            "prompt_tokens": 1_003,
            "completion_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 1_000},
        }
        response = {"choices": [], "usage": usage}
        events = [response]
    body = (
        b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
        if streamed
        else json.dumps(response).encode()
    )
    attributes = _attributes(
        _exchange(
            protocol=protocol,
            response=body,
            response_content_type="text/event-stream" if streamed else "application/json",
        )
    )
    assert attributes["gen_ai.usage.input_tokens"] == 1_003
    assert attributes["gen_ai.usage.output_tokens"] == 7
    assert json.loads(str(attributes["exp.capture.response"]))["usage"] == usage


@pytest.mark.parametrize("encoding", ["br", "zstd"])
def test_compressed_copies_are_bounded(encoding: str) -> None:
    """Decode valid compressed bodies and reject decompression beyond the cap."""
    raw = _exchange().request
    compressed = (
        brotli.compress(raw) if encoding == "br" else zstandard.ZstdCompressor().compress(raw)
    )
    assert (
        _attributes(_exchange(request=compressed, request_encoding=encoding))[
            "gen_ai.request.model"
        ]
        == "gpt-test"
    )
    expanded = b"x" * 100000
    bomb = (
        brotli.compress(expanded)
        if encoding == "br"
        else zstandard.ZstdCompressor().compress(expanded)
    )
    with pytest.raises(ValueError, match="limit"):
        normalize_exchange(_exchange(request=bomb, request_encoding=encoding), max_body_bytes=4096)[
            0
        ]


def test_paths_exclude_login_billing_and_unrelated_traffic() -> None:
    """Select inference endpoints while excluding authentication and other traffic."""
    assert capture_protocol("POST", "/backend-api/codex/responses?key=secret") == "responses"
    assert capture_protocol("GET", "/v1/responses") == "responses"
    for path in ("/oauth/token", "/v1/messages/batches", "/backend-api/accounts", "/login"):
        assert capture_protocol("POST", path) is None


def test_chat_stream_reassembles_tool_arguments_and_final_usage() -> None:
    """Join streamed chat tool arguments and retain final provider token counts."""
    events = [
        {
            "model": "chat-test",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "function": {"name": "f", "arguments": '{"x":'},
                            }
                        ]
                    },
                }
            ],
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]},
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 3},
        },
    ]
    events.append({"choices": [{"delta": {"content": "unindexed"}}]})
    body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    attributes = _attributes(
        _exchange(
            protocol="chat",
            request=b'{"model":"chat-test","messages":[{"role":"user","content":"go"}]}',
            response=body,
            response_content_type="text/event-stream",
        )
    )
    raw = attributes["exp.capture.response"]
    assert isinstance(raw, str)
    response = json.loads(raw)
    assert response["choices"][0]["message"]["tool_calls"][0]["function"] == {
        "name": "f",
        "arguments": '{"x":1}',
    }
    assert attributes["gen_ai.usage.input_tokens"] == 2
    assert attributes["gen_ai.usage.output_tokens"] == 3


def test_provider_stream_errors_are_failed_spans_even_with_http_200() -> None:
    """Mark provider stream failures independently of the HTTP status code."""
    body = b'data: {"type":"error","error":{"message":"provider unavailable"}}\n\n'
    payload = json.loads(
        normalize_exchange(
            _exchange(
                protocol="messages",
                response=body,
                response_content_type="text/event-stream",
            ),
            max_body_bytes=4096,
        )[0]
    )
    span = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert span["status"]["code"] == 2


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("finish_reason", ["stop", "content_filter"])
def test_chat_refusals_preserve_text_and_finish_reason_as_failed_spans(
    streamed: bool, finish_reason: str
) -> None:
    """Keep explicit refusal evidence for streamed and ordinary Chat Completions."""
    message = {"role": "assistant", "content": None, "refusal": "Cannot provide that."}
    if streamed:
        events = [
            {"choices": [{"index": 0, "delta": {"refusal": "Cannot provide "}}]},
            {"choices": [{"index": 0, "delta": {"refusal": "that."}}]},
            {"choices": [{"index": 0, "finish_reason": finish_reason}]},
        ]
        body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    else:
        body = json.dumps(
            {"choices": [{"message": message, "finish_reason": finish_reason}]}
        ).encode()
    exchange = _exchange(
        protocol="chat",
        response=body,
        response_content_type="text/event-stream" if streamed else "application/json",
    )
    attributes = _attributes(exchange)
    response = json.loads(str(attributes["exp.capture.response"]))
    assert response["choices"][0]["message"]["refusal"] == message["refusal"]
    assert response["choices"][0]["finish_reason"] == finish_reason
    assert attributes["exp.capture.refused"] is True
    payload = json.loads(normalize_exchange(exchange, max_body_bytes=4096)[0])
    assert payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["status"]["code"] == 2


def test_chat_content_filter_is_a_refusal_without_text_but_ordinary_text_is_not() -> None:
    """Use provider refusal fields rather than guessing from model-authored prose."""
    filtered = _exchange(
        protocol="chat",
        response=b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"content_filter"}]}\n\n',
        response_content_type="text/event-stream",
    )
    assert _attributes(filtered)["exp.capture.refused"] is True
    ordinary = _exchange(
        protocol="chat",
        response=(
            b'{"choices":[{"message":{"role":"assistant","content":"I refuse"},'
            b'"finish_reason":"stop"}]}'
        ),
    )
    assert _attributes(ordinary)["exp.capture.refused"] is False


@pytest.mark.parametrize("protocol", ["responses", "messages"])
@pytest.mark.parametrize("streamed", [False, True])
def test_responses_and_messages_refusals_preserve_provider_evidence(
    protocol: str, streamed: bool
) -> None:
    """Treat explicit Responses refusal blocks and Anthropic refusal stops consistently."""
    if protocol == "responses":
        response = {
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "Cannot."}]}],
        }
        events = [{"type": "response.completed", "response": response}]
    else:
        response = {"content": [{"type": "text", "text": "Cannot."}], "stop_reason": "refusal"}
        events = [
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": "Cannot."},
            },
            {"type": "message_delta", "delta": {"stop_reason": "refusal"}},
        ]
    body = (
        b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
        if streamed
        else json.dumps(response).encode()
    )
    exchange = _exchange(
        protocol=protocol,
        response=body,
        response_content_type="text/event-stream" if streamed else "application/json",
    )
    attributes = _attributes(exchange)
    assert "Cannot." in str(attributes["gen_ai.output.messages"])
    assert attributes["exp.capture.refused"] is True
    payload = json.loads(normalize_exchange(exchange, max_body_bytes=4096)[0])
    assert payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["status"]["code"] == 2


# Gemini CLI 0.x with a Google sign-in: a Cloud Code Assist envelope around a Gemini request
# carrying history with a prior tool round trip, and an SSE reply whose frames nest each
# `GenerateContentResponse` under `response`.
_CODE_ASSIST_REQUEST: JsonObject = {
    "model": "gemini-2.5-pro",
    "project": "able-sphere-4k2lq",
    "user_prompt_id": "5d1f2c9a7e0b4.1",
    "request": {
        "contents": [
            {"role": "user", "parts": [{"text": "List the files in src and read main.py"}]},
            {
                "role": "model",
                "parts": [
                    {"text": "Listing the directory.", "thoughtSignature": "CiQB0e2Kb..."},
                    {"functionCall": {"name": "list_directory", "args": {"path": "src"}}},
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "list_directory",
                            "response": {"output": "main.py\nutil.py"},
                        }
                    }
                ],
            },
        ],
        "systemInstruction": {
            "role": "user",
            "parts": [{"text": "You are an interactive CLI agent."}],
        },
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "read_file",
                        "description": "Reads a file.",
                        "parametersJsonSchema": {
                            "type": "object",
                            "properties": {"absolute_path": {"type": "string"}},
                        },
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0,
            "thinkingConfig": {"includeThoughts": True, "thinkingBudget": -1},
        },
        "session_id": "0b7c3f60-3d52-4a35-9a8d-6f7d1c2e9b11",
    },
}
_CODE_ASSIST_FRAMES: list[JsonObject] = [
    {
        "response": {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "**Reading main.py**\n", "thought": True}],
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 8123, "totalTokenCount": 8123},
            "modelVersion": "gemini-2.5-pro",
            "createTime": "2026-12-03T14:02:11.402918Z",
            "responseId": "Q0EwafbXGbOV2PgP0p-YsAU",
        },
        "traceId": "a3b6e1d2c4f50718",
    },
    {
        "response": {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"text": "I'll read it now."},
                            {
                                "functionCall": {
                                    "name": "read_file",
                                    "args": {"absolute_path": "/work/src/main.py"},
                                },
                                "thoughtSignature": "CiQB0e2Kb2...",
                            },
                        ],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 8123,
                "candidatesTokenCount": 31,
                "thoughtsTokenCount": 112,
                "cachedContentTokenCount": 6044,
                "totalTokenCount": 8266,
            },
            "modelVersion": "gemini-2.5-pro",
            "responseId": "Q0EwafbXGbOV2PgP0p-YsAU",
        },
        "traceId": "a3b6e1d2c4f50718",
    },
]


def _sse(frames: list[JsonObject], *, newline: bytes = b"\r\n") -> bytes:
    """Encode frames as Google's `alt=sse` stream does."""
    return b"".join(b"data: " + json.dumps(frame).encode() + newline * 2 for frame in frames)


def _gemini_exchange(**changes: str | bytes | int | bool) -> CapturedExchange:
    """Return a Gemini CLI Code Assist stream exchange."""
    defaults: dict[str, str | bytes | int | bool] = {
        "protocol": "generate_content",
        "host": "cloudcode-pa.googleapis.com",
        "path": "/v1internal:streamGenerateContent",
        "request": json.dumps(_CODE_ASSIST_REQUEST).encode(),
        "response": _sse(_CODE_ASSIST_FRAMES),
        "response_content_type": "text/event-stream",
    }
    return _exchange(**(defaults | changes))


def _span_json(attributes: JsonObject, key: str) -> JsonValue:
    """Decode one structured attribute the OTLP contract carries as JSON text."""
    value = attributes[key]
    return json.loads(value) if isinstance(value, str) else value


def test_gemini_paths_select_generate_content_and_exclude_other_google_traffic() -> None:
    """Select every Gemini inference spelling and nothing else on the same hosts."""
    for path in (
        "/v1internal:streamGenerateContent?alt=sse",
        "/v1internal:generateContent",
        "/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse&key=secret",
        "/v1beta/models/gemini-2.5-flash:generateContent",
        "/v1/models/gemini-2.5-pro:generateContent",
        "/v1beta/tunedModels/my-tuned-1:generateContent",
        "/v1/projects/p/locations/us-central1/publishers/google/models/gemini-2.5-pro:"
        "streamGenerateContent",
    ):
        assert capture_protocol("POST", path) == "generate_content", path
    for method, path in (
        ("GET", "/v1internal:streamGenerateContent"),
        ("POST", "/v1internal:loadCodeAssist"),
        ("POST", "/v1internal:onboardUser"),
        ("POST", "/v1internal:countTokens"),
        ("POST", "/v1internal:fetchAvailableModels"),
        ("POST", "/v1beta/models/gemini-2.5-flash:countTokens"),
        ("POST", "/v1beta/models/text-embedding-004:embedContent"),
        ("POST", "/v1beta/cachedContents"),
        ("POST", "/upload/v1beta/files"),
        ("POST", "/v1beta/models/a/b:generateContent"),
    ):
        assert capture_protocol(method, path) is None, path


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
def test_code_assist_stream_maps_to_the_shared_capture_record(newline: bytes) -> None:
    """Unwrap Gemini CLI's envelope and record messages, tools, thoughts and usage."""
    exchange = _gemini_exchange(response=_sse(_CODE_ASSIST_FRAMES, newline=newline))
    _, counts, receipt = normalize_exchange(exchange, max_body_bytes=65536)
    assert counts == (8123, 143)
    assert "completed=True" in receipt
    attributes = _attributes_with_limit(exchange, 65536)
    assert attributes["gen_ai.provider.name"] == "gcp.gen_ai"
    assert attributes["gen_ai.request.model"] == "gemini-2.5-pro"
    assert attributes["exp.capture.protocol"] == "generate_content"
    assert attributes["exp.capture.completed"] is True
    assert attributes["gen_ai.usage.input_tokens"] == 8123
    assert attributes["gen_ai.usage.output_tokens"] == 143
    assert attributes["gen_ai.prompt"] == "List the files in src and read main.py"
    assert _span_json(attributes, "gen_ai.input.messages") == [
        {"role": "system", "content": "You are an interactive CLI agent."},
        {"role": "user", "content": "List the files in src and read main.py"},
        {
            "role": "assistant",
            "content": "Listing the directory.",
            "tool_calls": [
                {
                    "id": "list_directory",
                    "type": "function",
                    "function": {"name": "list_directory", "arguments": '{"path": "src"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "list_directory",
            "name": "list_directory",
            "content": '{"output": "main.py\\nutil.py"}',
        },
    ]
    assert _span_json(attributes, "gen_ai.output.messages") == [
        {
            "role": "assistant",
            "content": "I'll read it now.",
            "reasoning_content": "**Reading main.py**\n",
            "tool_calls": [
                {
                    "id": "read_file",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"absolute_path": "/work/src/main.py"}',
                    },
                }
            ],
        }
    ]
    response = _span_json(attributes, "exp.capture.response")
    assert isinstance(response, dict)
    assert response["usageMetadata"] == {
        "promptTokenCount": 8123,
        "candidatesTokenCount": 31,
        "thoughtsTokenCount": 112,
        "cachedContentTokenCount": 6044,
        "totalTokenCount": 8266,
    }
    assert "traceId" not in response
    request = _span_json(attributes, "exp.capture.request")
    assert isinstance(request, dict) and request["project"] == "able-sphere-4k2lq"


def _attributes_with_limit(exchange: CapturedExchange, limit: int) -> JsonObject:
    """Normalize through the canonical OTLP contract with a larger body bound."""
    payload = json.loads(normalize_exchange(exchange, max_body_bytes=limit)[0])
    result = normalize_otlp_payload(
        payload, source=SourceIdentity(kind="otlp", source_id="synthetic-capture")
    )
    assert result.issues == ()
    return result.traces[0].spans[0].attributes


def test_code_assist_non_streaming_reply_is_unwrapped() -> None:
    """Read model, output and usage from a `v1internal:generateContent` envelope."""
    reply = _CODE_ASSIST_FRAMES[1] | {}
    exchange = _gemini_exchange(
        path="/v1internal:generateContent",
        response=json.dumps(reply).encode(),
        response_content_type="application/json; charset=UTF-8",
    )
    attributes = _attributes_with_limit(exchange, 65536)
    assert attributes["gen_ai.usage.output_tokens"] == 143
    assert attributes["exp.capture.completed"] is True
    output = _span_json(attributes, "gen_ai.output.messages")
    assert isinstance(output, list) and output[0]["content"] == "I'll read it now."


def test_public_api_stream_names_model_from_path_and_redacts_credentials() -> None:
    """An AI Studio stream records the path model and never the query's API key."""
    request = {
        "contents": [{"role": "user", "parts": [{"text": "Say hi. key sk-proj-abcdefghijklmnop"}]}],
        "systemInstruction": {"parts": [{"text": "Be brief."}, {"text": "Use English."}]},
        "generationConfig": {"maxOutputTokens": 64},
    }
    frames: list[JsonObject] = [
        {
            "candidates": [{"content": {"role": "model", "parts": [{"text": "Hi"}]}, "index": 0}],
            "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 9},
            "modelVersion": "gemini-2.5-flash",
            "responseId": "abc",
        },
        {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": " there!"}]},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 9,
                "candidatesTokenCount": 3,
                "totalTokenCount": 12,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 9}],
            },
            "modelVersion": "gemini-2.5-flash",
            "responseId": "abc",
        },
    ]
    exchange = _exchange(
        protocol="generate_content",
        host="generativelanguage.googleapis.com",
        path="/v1beta/models/gemini-2.5-flash:streamGenerateContent",
        request=json.dumps(request).encode(),
        response=_sse(frames),
        response_content_type="text/event-stream",
    )
    payload = normalize_exchange(exchange, max_body_bytes=8192)[0]
    assert b"sk-proj-" not in payload
    attributes = _attributes_with_limit(exchange, 8192)
    assert attributes["gen_ai.provider.name"] == "gcp.gemini"
    assert attributes["gen_ai.request.model"] == "gemini-2.5-flash"
    assert attributes["exp.capture.path"] == exchange.path
    assert (attributes["gen_ai.usage.input_tokens"], attributes["gen_ai.usage.output_tokens"]) == (
        9,
        3,
    )
    messages = _span_json(attributes, "gen_ai.input.messages")
    assert isinstance(messages, list)
    assert messages[0] == {"role": "system", "content": "Be brief.\nUse English."}
    output = _span_json(attributes, "gen_ai.output.messages")
    assert output == [{"role": "assistant", "content": "Hi there!"}]
    assert "exp.capture.response_id_hash" in attributes

    without_version = [
        {key: value for key, value in frame.items() if key != "modelVersion"} for frame in frames
    ]
    attributes = _attributes_with_limit(replace(exchange, response=_sse(without_version)), 8192)
    assert attributes["gen_ai.request.model"] == "gemini-2.5-flash"


def test_json_array_stream_without_sse_keeps_complete_elements() -> None:
    """A stream without `alt=sse` is one JSON array; an interrupted one keeps whole elements."""
    first, last = (frame["response"] for frame in _CODE_ASSIST_FRAMES)
    assert isinstance(first, dict) and isinstance(last, dict)
    body = ("[" + json.dumps(first) + ",\r\n" + json.dumps(last) + "]").encode()
    exchange = _exchange(
        protocol="generate_content",
        host="generativelanguage.googleapis.com",
        path="/v1beta/models/gemini-2.5-pro:streamGenerateContent",
        request=json.dumps(_CODE_ASSIST_REQUEST["request"]).encode(),
        response=body,
        response_content_type="application/json; charset=UTF-8",
    )
    attributes = _attributes_with_limit(exchange, 65536)
    assert attributes["exp.capture.completed"] is True
    assert attributes["gen_ai.usage.output_tokens"] == 143

    interrupted = replace(exchange, response=body[: body.index(b",\r\n") + 5], failed=True)
    attributes = _attributes_with_limit(interrupted, 65536)
    assert attributes["exp.capture.completed"] is False
    assert attributes["exp.capture.interrupted"] is True
    assert "gen_ai.usage.input_tokens" not in attributes
    output = _span_json(attributes, "gen_ai.output.messages")
    assert isinstance(output, list) and output[0]["reasoning_content"] == "**Reading main.py**\n"


def test_interrupted_code_assist_stream_is_incomplete_without_inventing_usage() -> None:
    """A cut stream keeps complete frames and reports no output totals it never saw."""
    stream = _sse(_CODE_ASSIST_FRAMES)
    exchange = _gemini_exchange(response=stream[: len(stream) - 40], failed=True)
    payload, counts, _ = normalize_exchange(exchange, max_body_bytes=65536)
    assert counts is None
    attributes = _attributes_with_limit(exchange, 65536)
    assert attributes["exp.capture.completed"] is False
    assert attributes["exp.capture.interrupted"] is True
    assert json.loads(payload)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["status"] == {
        "code": 2
    }


@pytest.mark.parametrize(
    "reply",
    [
        {
            "candidates": [{"finishReason": "SAFETY", "index": 0}],
            "usageMetadata": {"promptTokenCount": 12, "totalTokenCount": 12},
            "modelVersion": "gemini-2.5-flash",
        },
        {
            "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
            "usageMetadata": {"promptTokenCount": 12, "totalTokenCount": 12},
            "modelVersion": "gemini-2.5-flash",
        },
    ],
)
def test_gemini_safety_blocks_are_refusals(reply: JsonObject) -> None:
    """Record finish and prompt blocks as refused failed spans with known input usage."""
    exchange = _exchange(
        protocol="generate_content",
        host="generativelanguage.googleapis.com",
        path="/v1beta/models/gemini-2.5-flash:generateContent",
        request=b'{"contents":[{"role":"user","parts":[{"text":"x"}]}]}',
        response=json.dumps(reply).encode(),
    )
    attributes = _attributes_with_limit(exchange, 8192)
    assert attributes["exp.capture.refused"] is True
    assert attributes["gen_ai.usage.input_tokens"] == 12
    assert attributes["gen_ai.usage.output_tokens"] == 0
    ordinary = {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "MAX_TOKENS"}
        ],
        "modelVersion": "gemini-2.5-flash",
    }
    attributes = _attributes_with_limit(
        replace(exchange, response=json.dumps(ordinary).encode()), 8192
    )
    assert attributes["exp.capture.refused"] is False


def test_code_assist_errors_are_failed_spans() -> None:
    """An HTTP error body and an envelope error inside a 200 stream both fail the span."""
    error: JsonObject = {
        "error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}
    }
    exchange = _gemini_exchange(
        path="/v1internal:generateContent",
        status=429,
        response=json.dumps(error).encode(),
        response_content_type="application/json",
    )
    _, counts, receipt = normalize_exchange(exchange, max_body_bytes=65536)
    assert counts is None and "error" in receipt
    attributes = _attributes_with_limit(exchange, 65536)
    assert attributes["gen_ai.request.model"] == "gemini-2.5-pro"
    in_stream = _gemini_exchange(response=_sse([_CODE_ASSIST_FRAMES[0], error]))
    assert "error" in normalize_exchange(in_stream, max_body_bytes=65536)[2].split(" · ")[-2]


def test_gemini_media_parts_keep_type_and_reference() -> None:
    """Inline media and file references map to typed blocks without their bytes."""
    request = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "What is in this image?"},
                    {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}},
                    {"fileData": {"mimeType": "application/pdf", "fileUri": "files/abc"}},
                ],
            }
        ]
    }
    exchange = _exchange(
        protocol="generate_content",
        host="generativelanguage.googleapis.com",
        path="/v1beta/models/gemini-2.5-flash:generateContent",
        request=json.dumps(request).encode(),
        response=b'{"candidates":[{"content":{"role":"model","parts":[{"text":"A cat."}]},'
        b'"finishReason":"STOP"}],"modelVersion":"gemini-2.5-flash"}',
    )
    attributes = _attributes_with_limit(exchange, 8192)
    assert _span_json(attributes, "gen_ai.input.messages") == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "inline_data", "mime_type": "image/png"},
                {"type": "file", "mime_type": "application/pdf", "file_uri": "files/abc"},
            ],
        }
    ]
    assert attributes["gen_ai.prompt"] == "What is in this image?"
    assert "gen_ai.usage.input_tokens" not in attributes


def test_gemini_tool_results_redact_credential_fields_before_serializing() -> None:
    """A tool result's credential fields are redacted in the message copy, not only the raw one."""
    request = {
        "contents": [
            {"role": "user", "parts": [{"text": "Log in"}]},
            {"role": "model", "parts": [{"functionCall": {"name": "login", "args": {}}}]},
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "login",
                            "response": {"password": "private-password-123", "ok": True},
                        }
                    }
                ],
            },
        ]
    }
    exchange = _exchange(
        protocol="generate_content",
        host="generativelanguage.googleapis.com",
        path="/v1beta/models/gemini-2.5-flash:generateContent",
        request=json.dumps(request).encode(),
        response=b'{"candidates":[{"content":{"role":"model","parts":[{"text":"Done."}]},'
        b'"finishReason":"STOP"}],"modelVersion":"gemini-2.5-flash"}',
    )
    payload = normalize_exchange(exchange, max_body_bytes=8192)[0]
    assert b"private-password-123" not in payload
    messages = _span_json(_attributes_with_limit(exchange, 8192), "gen_ai.input.messages")
    assert isinstance(messages, list)
    assert messages[2] == {
        "role": "tool",
        "tool_call_id": "login",
        "name": "login",
        "content": '{"password": "[REDACTED]", "ok": true}',
    }


@pytest.mark.parametrize("wrapped", [False, True])
def test_streamed_prompt_block_with_empty_candidates_is_a_refusal_with_usage(
    wrapped: bool,
) -> None:
    """A candidate-less blocked stream frame is refused, keeps input usage, and never panics."""
    block: JsonObject = {
        "candidates": [],
        "promptFeedback": {"blockReason": "PROHIBITED_CONTENT"},
        "usageMetadata": {"promptTokenCount": 17, "totalTokenCount": 17},
        "modelVersion": "gemini-2.5-pro",
    }
    frame: JsonObject = {"response": block, "traceId": "t"} if wrapped else block
    exchange = _gemini_exchange(
        host="cloudcode-pa.googleapis.com" if wrapped else "generativelanguage.googleapis.com",
        path=(
            "/v1internal:streamGenerateContent"
            if wrapped
            else "/v1beta/models/gemini-2.5-pro:streamGenerateContent"
        ),
        response=_sse([frame]),
    )
    attributes = _attributes_with_limit(exchange, 65536)
    assert attributes["exp.capture.refused"] is True
    assert attributes["gen_ai.usage.input_tokens"] == 17
    assert attributes["gen_ai.usage.output_tokens"] == 0
    response = _span_json(attributes, "exp.capture.response")
    assert isinstance(response, dict)
    assert response["promptFeedback"] == {"blockReason": "PROHIBITED_CONTENT"}


def test_interrupted_array_stream_inside_a_multibyte_character_keeps_complete_frames() -> None:
    """A JSON-array stream cut mid-character keeps the elements before the cut."""
    first = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Bonjour "}]}}],
        "modelVersion": "gemini-2.5-flash",
    }
    second = '{"candidates":[{"content":{"role":"model","parts":[{"text":"café'
    body = ("[" + json.dumps(first) + ",\r\n").encode() + second.encode()[:-1]
    exchange = _exchange(
        protocol="generate_content",
        host="generativelanguage.googleapis.com",
        path="/v1beta/models/gemini-2.5-flash:streamGenerateContent",
        request=b'{"contents":[{"role":"user","parts":[{"text":"Greet me"}]}]}',
        response=body,
        response_content_type="application/json; charset=UTF-8",
        failed=True,
    )
    attributes = _attributes_with_limit(exchange, 8192)
    assert attributes["exp.capture.interrupted"] is True
    output = _span_json(attributes, "gen_ai.output.messages")
    assert output == [{"role": "assistant", "content": "Bonjour "}]


def _flash_stream(
    frames: list[JsonObject], **changes: str | bytes | int | bool
) -> CapturedExchange:
    """Return a public-API Gemini stream exchange."""
    defaults: dict[str, str | bytes | int | bool] = {
        "protocol": "generate_content",
        "host": "generativelanguage.googleapis.com",
        "path": "/v1beta/models/gemini-2.5-flash:streamGenerateContent",
        "request": b'{"contents":[{"role":"user","parts":[{"text":"Name a color"}]}],'
        b'"generationConfig":{"candidateCount":2}}',
        "response": _sse(frames),
        "response_content_type": "text/event-stream",
    }
    return _exchange(**(defaults | changes))


def _part(text: str, index: int, finish: str | None = None) -> JsonObject:
    """Return one streamed candidate chunk."""
    candidate: JsonObject = {
        "content": {"role": "model", "parts": [{"text": text}]},
        "index": index,
    }
    if finish is not None:
        candidate["finishReason"] = finish
    return candidate


def test_multi_candidate_streams_assemble_each_candidate_by_index() -> None:
    """`candidateCount > 1` keeps every alternative, whether chunks share frames or not."""
    usage: JsonObject = {"promptTokenCount": 4, "candidatesTokenCount": 6, "totalTokenCount": 10}
    shared: list[JsonObject] = [
        {"candidates": [_part("Bl", 0), _part("Re", 1)], "modelVersion": "gemini-2.5-flash"},
        {
            "candidates": [_part("ue", 0, "STOP"), _part("d", 1, "STOP")],
            "usageMetadata": usage,
            "modelVersion": "gemini-2.5-flash",
        },
    ]
    separate: list[JsonObject] = [
        {"candidates": [_part("Bl", 0)], "modelVersion": "gemini-2.5-flash"},
        {"candidates": [_part("Re", 1)], "modelVersion": "gemini-2.5-flash"},
        {"candidates": [_part("ue", 0, "STOP")], "modelVersion": "gemini-2.5-flash"},
        {"candidates": [_part("d", 1, "STOP")], "usageMetadata": usage},
    ]
    for frames in (shared, separate):
        attributes = _attributes_with_limit(_flash_stream(frames), 8192)
        assert attributes["exp.capture.completed"] is True
        assert _span_json(attributes, "gen_ai.output.messages") == [
            {"role": "assistant", "content": "Blue"},
            {"role": "assistant", "content": "Red"},
        ]
        assert attributes["gen_ai.usage.output_tokens"] == 6
    unfinished: list[JsonObject] = [*separate[:3], {"candidates": [_part("d", 1)]}]
    attributes = _attributes_with_limit(_flash_stream(unfinished), 8192)
    assert attributes["exp.capture.completed"] is False


@pytest.mark.parametrize("encoding", ["gzip", "br"])
def test_interrupted_compressed_array_stream_keeps_complete_elements(encoding: str) -> None:
    """A compressed JSON-array stream cut before its footer keeps the flushed elements."""
    first = {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "Partial"}]}}],
        "modelVersion": "gemini-2.5-flash",
    }
    plain = ("[" + json.dumps(first) + ",\r\n").encode()
    if encoding == "gzip":
        compressor = zlib.compressobj(wbits=31)
        body = compressor.compress(plain) + compressor.flush(zlib.Z_SYNC_FLUSH)
    else:
        brotli_compressor = brotli.Compressor()
        body = brotli_compressor.process(plain) + brotli_compressor.flush()
    exchange = _flash_stream(
        [],
        response=body,
        response_encoding=encoding,
        response_content_type="application/json",
        failed=True,
    )
    attributes = _attributes_with_limit(exchange, 8192)
    assert _span_json(attributes, "gen_ai.output.messages") == [
        {"role": "assistant", "content": "Partial"}
    ]


def test_gemini_tool_results_keep_ordinary_arguments_fields() -> None:
    """Tool output named `arguments` is data, not tool-call arguments, and stays intact."""
    request = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "parse",
                            "response": {"arguments": "not json, --verbose", "token": "t0p"},
                        }
                    }
                ],
            }
        ]
    }
    exchange = _flash_stream(
        [{"candidates": [_part("ok", 0, "STOP")]}], request=json.dumps(request).encode()
    )
    messages = _span_json(_attributes_with_limit(exchange, 8192), "gen_ai.input.messages")
    assert messages == [
        {
            "role": "tool",
            "tool_call_id": "parse",
            "name": "parse",
            "content": '{"arguments": "not json, --verbose", "token": "[REDACTED]"}',
        }
    ]


def test_blocked_stream_records_no_assistant_output() -> None:
    """A prompt block leaves output empty instead of a placeholder assistant message."""
    block: JsonObject = {
        "candidates": [],
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 5, "totalTokenCount": 5},
        "modelVersion": "gemini-2.5-flash",
    }
    attributes = _attributes_with_limit(_flash_stream([block]), 8192)
    assert attributes["exp.capture.refused"] is True
    assert _span_json(attributes, "gen_ai.output.messages") == []
    response = _span_json(attributes, "exp.capture.response")
    assert isinstance(response, dict) and "candidates" not in response
