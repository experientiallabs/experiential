"""Cross-check declared tool exchanges through file loaders and streaming Prepare."""

import json
from contextlib import ExitStack
from pathlib import Path

import pytest
from pydantic import JsonValue

from exp.build.prepare.collection import prepare_collection
from exp.build.prepare.contracts import PrepareInput
from exp.common.traces.ingest.preparation import PREPARATION_POLICY
from exp.common.traces.ingest.sources import CANONICAL_TRACE_SOURCES, load_trace_source
from exp.common.traces.ingest.trace_extensions import collect_tools

_USER = {"role": "user", "content": "Look up the stock in Oslo"}
_ARGS = {"city": "Oslo"}
_TOOL = {
    "name": "stock",
    "description": "Find store inventory",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}
_FUNCTION = {"type": "function", "function": _TOOL}
_CALL = {
    "type": "function",
    "id": "c1",
    "function": {"name": "stock", "arguments": json.dumps(_ARGS)},
}
_ANSWER = {"role": "assistant", "tool_calls": [_CALL]}
_RESULT = {"role": "tool", "tool_call_id": "c1", "content": "17 units"}
_MODEL = {"model": "test-model", "provider": "openai"}
_START = "2026-04-12T12:00:00Z"
_LATER = "2026-04-12T12:00:01Z"


def _otel(flat: bool) -> JsonValue:
    """Use a GenAI output part and a sibling tool execution under a shared parent."""
    model = {
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": "test-model",
        "gen_ai.provider.name": "openai",
        "gen_ai.input.messages": [
            {"role": "user", "parts": [{"type": "text", "content": _USER["content"]}]}
        ],
        "gen_ai.output.messages": [
            {
                "role": "assistant",
                "parts": [{"type": "tool_call", "id": "c1", "name": "stock", "arguments": _ARGS}],
            }
        ],
        "gen_ai.tool.definitions": [{"type": "function", **_TOOL}],
    }
    result = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "stock",
        "gen_ai.tool.call.id": "c1",
        "gen_ai.tool.call.result": "17 units",
    }
    spans: list[JsonValue] = []
    for i, (name, attrs) in enumerate((("chat test-model", model), ("execute_tool stock", result))):
        if flat:
            spans.append(
                {
                    "name": name,
                    "trace_id": "trace",
                    "span_id": f"s{i}",
                    "parent_span_id": "parent",
                    "start_time": _LATER if i else _START,
                    "end_time": _LATER,
                    "attributes": attrs,
                }
            )
        else:
            spans.append(
                {
                    "name": name,
                    "traceId": "A" * 32,
                    "spanId": f"{i + 10:016X}",
                    "parentSpanId": "d" * 16,
                    "startTimeUnixNano": str(1700000000000000000 + i * 1000000000),
                    "endTimeUnixNano": "1700000001000000000",
                    "attributes": [
                        {
                            "key": key,
                            "value": {
                                "stringValue": value
                                if isinstance(value, str)
                                else json.dumps(value)
                            },
                        }
                        for key, value in attrs.items()
                    ],
                }
            )
    return spans if flat else {"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}


def _phoenix() -> JsonValue:
    """Represent OpenInference's indexed dotted attributes without nested message objects."""
    llm = {
        "openinference.span.kind": "LLM",
        "llm.model_name": "test-model",
        "llm.provider": "openai",
        "llm.input_messages.0.message.role": "user",
        "llm.input_messages.0.message.content": _USER["content"],
        "llm.output_messages.0.message.role": "assistant",
        "llm.output_messages.0.message.tool_calls.0.tool_call.id": "c1",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": "stock",
        "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": json.dumps(
            _ARGS
        ),
        "llm.tools.0.tool.json_schema": json.dumps(_FUNCTION),
    }
    tool = {
        "openinference.span.kind": "TOOL",
        "tool.name": "stock",
        "tool.call_id": "c1",
        "input.value": json.dumps(_ARGS),
        "output.value": "17 units",
    }
    return [
        {
            "context": {"trace_id": "t", "span_id": str(i)},
            "name": name,
            "start_time": _LATER if i else _START,
            "end_time": _LATER,
            "attributes": attrs,
        }
        for i, (name, attrs) in enumerate((("chat", llm), ("stock", tool)))
    ]


def _export(source: str) -> JsonValue:
    """Declare one tool request and its visible observation in each supported dialect."""
    if source in ("otlp", "otel-genai"):
        return _otel(source == "otel-genai")
    if source == "phoenix":
        return _phoenix()
    if source == "chat-json":
        return {**_MODEL, "messages": [_USER, _ANSWER, _RESULT], "tools": [_FUNCTION]}
    if source == "experiential":
        return {
            "request": {
                "protocol": "chat_completions",
                "request_id": "r",
                "context": {"messages": [_USER, _ANSWER, _RESULT], "tools": [_FUNCTION]},
            },
            "response": {
                "kind": "json",
                "status": 200,
                "body": {
                    "model": "test-model",
                    "choices": [
                        {"finish_reason": "stop", "message": {"role": "assistant", "content": "17"}}
                    ],
                },
            },
        }
    if source == "langsmith":
        return {
            "runs": [
                {
                    "id": "m",
                    "trace_id": "t",
                    "run_type": "llm",
                    "start_time": _START,
                    "end_time": _LATER,
                    "inputs": {"messages": [_USER]},
                    "outputs": {"messages": [_ANSWER]},
                    "extra": {
                        "metadata": {"ls_model_name": "test-model", "ls_provider": "openai"},
                        "invocation_params": {"tools": [_FUNCTION]},
                    },
                },
                {
                    "id": "s",
                    "trace_id": "t",
                    "run_type": "tool",
                    "name": "stock",
                    "start_time": _LATER,
                    "end_time": _LATER,
                    "inputs": _ARGS,
                    "outputs": {"text": "17 units"},
                },
            ]
        }
    if source == "langfuse":
        return {
            "data": [
                {
                    "traceId": "t",
                    "id": "m",
                    "type": "GENERATION",
                    "startTime": _START,
                    "endTime": _LATER,
                    "input": {"messages": [_USER], "tools": [_FUNCTION]},
                    "output": _ANSWER,
                    **_MODEL,
                },
                {
                    "traceId": "t",
                    "id": "s",
                    "type": "TOOL",
                    "name": "stock",
                    "startTime": _LATER,
                    "endTime": _LATER,
                    "input": _ARGS,
                    "output": "17 units",
                },
            ]
        }
    if source == "braintrust":
        return {
            "events": [
                {
                    "id": "a",
                    "root_span_id": "t",
                    "span_id": "m",
                    "metrics": {"start": 1710000000.0, "end": 1710000001.0},
                    "span_attributes": {"type": "llm"},
                    "metadata": {**_MODEL, "tools": [_FUNCTION]},
                    "input": [_USER],
                    "output": [{"message": _ANSWER}],
                },
                {
                    "id": "b",
                    "root_span_id": "t",
                    "span_id": "s",
                    "metrics": {"start": 1710000001.0, "end": 1710000002.0},
                    "span_attributes": {"type": "tool", "name": "stock"},
                    "input": _ARGS,
                    "output": "17 units",
                },
            ]
        }
    if source == "mastra":
        return {
            "spans": [
                {
                    "traceId": "t",
                    "spanId": "m",
                    "spanType": "model_generation",
                    "startedAt": _START,
                    "endedAt": _LATER,
                    "attributes": {**_MODEL, "tools": [{"type": "function", **_TOOL}]},
                    "input": {"messages": [_USER]},
                    "output": {
                        "toolCalls": [{"toolName": "stock", "toolCallId": "c1", "input": _ARGS}]
                    },
                },
                {
                    "traceId": "t",
                    "spanId": "s",
                    "spanType": "tool_call",
                    "startedAt": _LATER,
                    "endedAt": _LATER,
                    "name": "stock",
                    "attributes": {"toolCallId": "c1"},
                    "input": _ARGS,
                    "output": "17 units",
                },
            ]
        }
    assert source == "posthog"
    return [
        {
            "event": "$ai_generation",
            "timestamp": _START,
            "properties": {
                "$ai_trace_id": "t",
                "$ai_span_id": "m",
                "$ai_model": "test-model",
                "$ai_provider": "openai",
                "$ai_input": [_USER],
                "$ai_tools": [_FUNCTION],
                "$ai_output_choices": [_ANSWER],
            },
        },
        {
            "event": "$ai_span",
            "timestamp": _LATER,
            "properties": {
                "$ai_trace_id": "t",
                "$ai_span_id": "s",
                "$ai_span_name": "stock",
                "$ai_tool_call_id": "c1",
                "$ai_input_state": _ARGS,
                "$ai_output_state": "17 units",
            },
        },
    ]


@pytest.mark.parametrize("source", CANONICAL_TRACE_SOURCES)
@pytest.mark.parametrize("lines", [False, True], ids=["json", "jsonl"])
def test_file_exchange_reaches_prepare(tmp_path: Path, source: str, lines: bool) -> None:
    """Retain the visible input, schema, observed action, result and declared model."""
    path = tmp_path / ("export.jsonl" if lines else "export.json")
    document = _export(source)
    if lines:
        if isinstance(document, dict):
            for key in ("events", "data", "runs", "spans"):
                if key in document:
                    document = document[key]
                    break
        rows = document if isinstance(document, list) else [document]
        path.write_text("".join(json.dumps(record) + "\n" for record in rows))
    else:
        path.write_text(json.dumps(document))
    loaded = load_trace_source(source, path)
    assert not loaded.issues and len(loaded.traces) == 1, loaded.issues
    inputs = PrepareInput(path=path, source=source)
    with ExitStack() as stack:
        batch = prepare_collection(
            inputs,
            redaction=inputs.redaction,
            policy=PREPARATION_POLICY,
            transformations=(),
            stack=stack,
        )
        evidence = batch.evidence
    assert not batch.report.issues and not evidence.issues
    assert len(evidence.requests) == 1
    assert (
        evidence.request_messages(evidence.requests[0].request_id)[0]["content"] == _USER["content"]
    )
    assert evidence.calls[-1].model_id == "test-model"
    (action,) = (a for c in evidence.calls for a in c.actions)
    assert action.name == "stock" and action.tool_call_id == "c1" and action.result_span_id
    assert action.result == "17 units"
    assert (
        json.loads(action.arguments) if isinstance(action.arguments, str) else action.arguments
    ) == _ARGS
    schemas = collect_tools(
        [{"tools": evidence.inputs[0].tools}], keys=("tools",), error_type=ValueError
    )
    assert len(schemas) == 1 and schemas[0].name == "stock"
    assert schemas[0].input_schema == _TOOL["parameters"]
    assert all(
        json.loads(row)["tool_calls_without_results"] == 0 for row in batch.mapping.splitlines()
    )


def test_capture_history_is_distinct_from_measured_responses(tmp_path: Path) -> None:
    """An exchange can repeat prior messages without claiming a new call or model for them."""
    records = []
    for i, (context, reply) in enumerate(
        (([_USER], _ANSWER), ([_USER, _ANSWER, _RESULT], {"role": "assistant", "content": "17"}))
    ):
        records.append(
            {
                "request": {
                    "protocol": "chat_completions",
                    "request_id": f"r{i}",
                    "context": {"messages": context, "tools": [_FUNCTION]},
                },
                "response": {
                    "kind": "json",
                    "status": 200,
                    "body": {
                        "model": f"model-{i}",
                        "choices": [
                            {"finish_reason": "stop" if i else "tool_calls", "message": reply}
                        ],
                    },
                },
            }
        )
    path = tmp_path / "events.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    inputs = PrepareInput(path=path, source="experiential")
    with ExitStack() as stack:
        batch = prepare_collection(
            inputs,
            redaction=inputs.redaction,
            policy=PREPARATION_POLICY,
            transformations=(),
            stack=stack,
        )
        calls = batch.evidence.calls
    assert {call.model_id for call in calls} == {"model-0", "model-1", None}
    assert len(calls) == 3 and batch.report.accepted_traces == 2
    assert any("model turns from submitted history=1" in d for d in batch.report.diagnostics)
    original = next(c for c in calls if c.model_id == "model-0")
    historical = next(c for c in calls if c.model_id is None)
    assert original.actions[0].tool_call_id == historical.actions[0].tool_call_id == "c1"
    assert original.actions[0].result_span_id is None
    assert historical.actions[0].result == "17 units"


@pytest.mark.parametrize("encoded", [False, True])
def test_later_prompt_supplies_missing_execution_result(tmp_path: Path, encoded: bool) -> None:
    """Backfill linked executions from native and JSON-encoded content messages alike."""
    spans = _otel(flat=True)
    assert isinstance(spans, list)
    first, tool = spans
    assert isinstance(first, dict) and isinstance(tool, dict)
    model, execution = first["attributes"], tool["attributes"]
    assert isinstance(model, dict) and isinstance(execution, dict)
    del execution["gen_ai.tool.call.result"]
    messages = [_USER, _ANSWER, _RESULT]
    spans.append(
        {
            **first,
            "span_id": "s2",
            "start_time": "2026-04-12T12:00:02Z",
            "end_time": "2026-04-12T12:00:03Z",
            "attributes": {
                **model,
                "gen_ai.input.messages": json.dumps(messages) if encoded else messages,
                "gen_ai.output.messages": [{"role": "assistant", "content": "17 units"}],
            },
        }
    )
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(spans))
    inputs = PrepareInput(path=path, source="otel-genai")
    with ExitStack() as stack:
        batch = prepare_collection(
            inputs,
            redaction=inputs.redaction,
            policy=PREPARATION_POLICY,
            transformations=(),
            stack=stack,
        )
        assert not batch.report.issues and not batch.evidence.issues
        (action,) = (a for call in batch.evidence.calls for a in call.actions)
        assert action.tool_call_id == "c1" and action.result == "17 units"
