"""Check the public OTLP reader against GenAI part and execution semantics."""

from copy import deepcopy

from exp.common.core.artifacts import JsonObject, SourceIdentity
from exp.common.traces.ingest.otel_genai import normalize_otel_genai_payloads
from exp.common.traces.ingest.otlp import TraceNormalizationResult

_SOURCE = SourceIdentity(kind="file", source_id="example")


def _model() -> JsonObject:
    """Represent one model invocation with two independent tool requests."""
    return {
        "trace_id": "t",
        "span_id": "m",
        "name": "chat example",
        "start_time": "2026-04-12T12:00:00Z",
        "end_time": "2026-04-12T12:00:01Z",
        "attributes": {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": "example",
            "gen_ai.provider.name": "openai",
            "gen_ai.usage.input_tokens": 12,
            "gen_ai.usage.output_tokens": 8,
            "gen_ai.input.messages": [
                {"role": "user", "parts": [{"type": "text", "content": "Compare time zones"}]}
            ],
            "gen_ai.output.messages": [
                {
                    "role": "assistant",
                    "parts": [
                        {
                            "type": "tool_call",
                            "id": "c1",
                            "name": "lookup",
                            "arguments": {"city": "Oslo"},
                        },
                        {
                            "type": "tool_call",
                            "id": "c2",
                            "name": "lookup",
                            "arguments": {"city": "Boston"},
                        },
                    ],
                }
            ],
        },
    }


def _tool(key: str, value: str) -> JsonObject:
    """Return a separately instrumented execution with an explicit call ID."""
    return {
        "trace_id": "t",
        "span_id": "reply-" + key,
        "name": "execute_tool lookup",
        "start_time": "2026-04-12T12:00:02Z",
        "end_time": "2026-04-12T12:00:03Z",
        "attributes": {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": "lookup",
            "gen_ai.tool.call.id": key,
            "gen_ai.tool.call.result": value,
        },
    }


def _normalize(*spans: JsonObject) -> TraceNormalizationResult:
    """Read native JSON attribute arrays through the shared flat-span path."""
    return normalize_otel_genai_payloads(spans, source=_SOURCE)


def test_parallel_parts_keep_invocation_and_usage() -> None:
    """Actions with independent execution order share one producer and one usage record."""
    model = _model()
    untouched = deepcopy(model)
    result = _normalize(model, _tool("c2", "Eastern"), _tool("c1", "Central European"))
    assert not result.issues and untouched == model
    (trace,) = result.traces
    first, second, *results = trace.spans
    assert first.attributes["exp.source.span.id"] == second.attributes["exp.source.span.id"] == "m"
    assert first.span_id != second.span_id
    assert first.usage and first.usage.input_tokens == 12 and second.usage is None
    assert [s.attributes["gen_ai.tool.call.id"] for s in (first, second)] == ["c1", "c2"]
    assert {
        r.attributes["gen_ai.tool.call.id"]: r.attributes["gen_ai.tool.message"] for r in results
    } == {"c1": "Central European", "c2": "Eastern"}


def test_conflicting_or_ambiguous_results_are_rejected() -> None:
    """Do not use span order to override conflicting IDs, timing or names."""
    wrong = _tool("c1", "wrong")
    attrs = wrong["attributes"]
    assert isinstance(attrs, dict)
    attrs["gen_ai.tool.name"] = "different"
    assert _normalize(_model(), wrong, _tool("c2", "x")).issues
    assert _normalize(_model(), _tool("c1", "x"), _tool("c1", "y"), _tool("c2", "z")).issues


def test_missing_execution_spans_do_not_create_fake_observations() -> None:
    """Instrumentation can record generated calls without recording any tool execution."""
    result = _normalize(_model())
    assert not result.issues
    (trace,) = result.traces
    assert len(trace.spans) == 2
    assert all(s.attributes["gen_ai.operation.name"] == "chat" for s in trace.spans)
    assert all("gen_ai.tool.message" not in s.attributes for s in trace.spans)


def test_tool_response_in_input_is_not_another_action() -> None:
    """Use later input as observation evidence only for the named, recorded execution."""
    earlier = _model()
    later = deepcopy(earlier)
    later.update(
        span_id="final", start_time="2026-04-12T12:00:04Z", end_time="2026-04-12T12:00:05Z"
    )
    attrs = later["attributes"]
    assert isinstance(attrs, dict)
    start = attrs["gen_ai.input.messages"]
    out = attrs["gen_ai.output.messages"]
    assert isinstance(start, list) and isinstance(out, list)
    attrs["gen_ai.input.messages"] = [
        *start,
        *out,
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "c1", "response": "Oslo time"}],
        },
    ]
    attrs["gen_ai.output.messages"] = [
        {"role": "assistant", "parts": [{"type": "text", "content": "Done"}]}
    ]
    first = _tool("c1", "")
    fields = first["attributes"]
    assert isinstance(fields, dict)
    del fields["gen_ai.tool.call.result"]
    result = _normalize(earlier, first, _tool("c2", "Boston time"), later)
    assert not result.issues
    (trace,) = result.traces
    assert len(trace.spans) == 5
    assert trace.spans[-1].attributes["gen_ai.output.messages"] == [
        {"role": "assistant", "content": "Done"}
    ]
    response = next(
        s
        for s in trace.spans
        if s.attributes.get("gen_ai.operation.name") == "execute_tool"
        and s.attributes["gen_ai.tool.call.id"] == "c1"
    )
    assert response.attributes["gen_ai.tool.message"] == "Oslo time"
