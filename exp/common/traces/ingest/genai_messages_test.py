"""Check the public OTLP reader against GenAI part and execution semantics."""

from copy import deepcopy

from exp.common.core.artifacts import JsonObject, SourceIdentity
from exp.common.traces.ingest.otel_genai import normalize_otel_genai_payloads
from exp.common.traces.ingest.otlp import TraceNormalizationResult
from exp.common.traces.ingest.preparation import tool_observations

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


def test_mixed_content_and_parts_preserve_explicit_calls_and_results() -> None:
    """Visible text can accompany structured actions and execution identities."""
    row = _model()
    attrs = row["attributes"]
    assert isinstance(attrs, dict)
    messages = attrs["gen_ai.output.messages"]
    assert isinstance(messages, list) and isinstance(messages[0], dict)
    messages[0]["content"] = "Checking both."
    attrs["gen_ai.input.messages"] = [
        {"role": "user", "content": "Find both."},
        {
            "role": "tool",
            "content": "visible",
            "parts": [{"type": "tool_call_response", "id": "old", "response": "visible"}],
        },
    ]
    (trace,) = _normalize(row).traces
    first, second = trace.spans
    assert [x.attributes["gen_ai.tool.call.id"] for x in (first, second)] == ["c1", "c2"]
    inputs = first.attributes["gen_ai.input.messages"]
    outputs = first.attributes["gen_ai.output.messages"]
    assert isinstance(inputs, list) and isinstance(inputs[-1], dict)
    assert inputs[-1]["tool_call_id"] == "old" and inputs[-1]["content"] == "visible"
    assert isinstance(outputs, list) and isinstance(outputs[0], dict)
    assert outputs[0]["content"] == "Checking both."


def test_parallel_call_fields_apply_only_to_the_matching_declaration() -> None:
    """Keep span-level attributes from overwriting independent parallel siblings."""
    row = _model()
    attrs = row["attributes"]
    assert isinstance(attrs, dict)
    attrs.update(
        {
            "gen_ai.tool.call.id": "c1",
            "gen_ai.tool.name": "lookup",
            "gen_ai.tool.call.arguments": '{"city":"Oslo"}',
        }
    )
    result = _normalize(row, _tool("c2", "Eastern"), _tool("c1", "Central"))
    assert not result.issues
    (trace,) = result.traces
    assert trace.spans[1].attributes["gen_ai.tool.call.arguments"] == {"city": "Boston"}
    attrs["gen_ai.tool.call.arguments"] = '{"city":"wrong"}'
    assert _normalize(row, _tool("c1", "wrong")).issues


def test_parent_alone_does_not_identify_a_parallel_result() -> None:
    """The invocation's parent ID cannot identify a specific parallel call."""
    execution = _tool("unknown", "Eastern")
    execution["parent_span_id"] = "m"
    attrs = execution["attributes"]
    assert isinstance(attrs, dict)
    del attrs["gen_ai.tool.call.id"]
    (trace,) = _normalize(_model(), execution).traces
    assert not tool_observations(trace)


def test_explicit_content_retains_additional_text_and_media() -> None:
    """Keep both the prompt and ordered supplemental evidence in mixed encodings."""
    row = _model()
    attrs = row["attributes"]
    assert isinstance(attrs, dict)
    image: JsonObject = {"type": "image", "content": "image-ref"}
    attrs["gen_ai.input.messages"] = [
        {
            "role": "user",
            "content": "Describe this.",
            "parts": [image, {"type": "text", "content": "Focus on the sky."}],
        }
    ]
    (trace,) = _normalize(row).traces
    assert trace.spans[0].attributes["gen_ai.input.messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe this."},
                image,
                {"type": "text", "text": "Focus on the sky."},
            ],
        }
    ]


def test_repeated_content_prefix_is_not_duplicated() -> None:
    """A part already represented by the leading content appears once."""
    row = _model()
    attrs = row["attributes"]
    assert isinstance(attrs, dict)
    inputs = attrs["gen_ai.input.messages"]
    assert isinstance(inputs, list) and isinstance(inputs[0], dict)
    inputs[0]["content"] = "Compare time zones"
    (trace,) = _normalize(row).traces
    assert trace.spans[0].attributes["gen_ai.input.messages"] == [
        {"role": "user", "content": "Compare time zones"}
    ]


def test_equivalent_tool_call_arguments_may_use_different_encodings() -> None:
    """Compare both declarations by decoded arguments and retain the original wire form."""
    row = _model()
    attrs = row["attributes"]
    assert isinstance(attrs, dict)
    output = attrs["gen_ai.output.messages"]
    assert isinstance(output, list) and isinstance(output[0], dict)
    first: JsonObject = {"name": "lookup", "arguments": '{"city": "Oslo"}'}
    output[0]["tool_calls"] = [
        {"type": "function", "id": "c1", "function": first},
        {
            "type": "function",
            "id": "c2",
            "function": {"name": "lookup", "arguments": '{"city":"Boston"}'},
        },
    ]
    (trace,) = _normalize(row).traces
    assert trace.spans[0].attributes["gen_ai.tool.call.arguments"] == '{"city": "Oslo"}'
    first["arguments"] = '{"city":"Paris"}'
    assert _normalize(row).issues


def test_mixed_list_content_uses_the_same_text_projection_as_parts() -> None:
    """Repeated leading text is visible once and metadata survives normalization."""
    row = _model()
    attrs = row["attributes"]
    assert isinstance(attrs, dict)
    leading: JsonObject = {"type": "text", "content": "Weather", "label": "user"}
    more: JsonObject = {"type": "text", "content": "today"}
    attrs["gen_ai.input.messages"] = [
        {"role": "user", "content": [leading], "parts": [leading, more]},
        {"role": "user", "content": [leading, more], "parts": [leading]},
    ]
    (trace,) = _normalize(row).traces
    expected: JsonObject = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Weather", "label": "user"},
            {"type": "text", "text": "today"},
        ],
    }
    assert trace.spans[0].attributes["gen_ai.input.messages"] == [expected, expected]


def test_message_with_only_action_parts_still_projects_list_content() -> None:
    """An explicit list can supply the sole text alongside assistant calls."""
    row = _model()
    attrs = row["attributes"]
    assert isinstance(attrs, dict)
    output = attrs["gen_ai.output.messages"]
    assert isinstance(output, list) and isinstance(output[0], dict)
    output[0]["content"] = [{"type": "text", "content": "Looking up weather."}]
    (trace,) = _normalize(row).traces
    messages = trace.spans[0].attributes["gen_ai.output.messages"]
    assert isinstance(messages, list) and isinstance(messages[0], dict)
    assert messages[0]["content"] == [{"type": "text", "text": "Looking up weather."}]


def test_shared_prefix_keeps_text_once_and_annotations_from_both_arrays() -> None:
    """Merge only redundant leading parts, keeping distinct tails and intentional repeats."""
    row = _model()
    attrs = row["attributes"]
    assert isinstance(attrs, dict)
    standard: JsonObject = {"type": "text", "text": "Look", "label": "prompt"}
    genai: JsonObject = {"type": "text", "content": "Look", "source": "user"}
    annotated: JsonObject = {"type": "text", "text": "Look", "source": "user"}
    image: JsonObject = {"type": "image", "content": "sky"}
    attrs["gen_ai.input.messages"] = [
        {"role": "user", "content": "Look", "parts": [genai]},
        {"role": "user", "content": [standard, image], "parts": [genai, genai]},
        {"role": "user", "content": [standard], "parts": [{"type": "text", "content": "Look"}]},
    ]
    (trace,) = _normalize(row).traces
    assert trace.spans[0].attributes["gen_ai.input.messages"] == [
        {"role": "user", "content": [annotated]},
        {"role": "user", "content": [{**standard, "source": "user"}, image, annotated]},
        {"role": "user", "content": [standard]},
    ]
