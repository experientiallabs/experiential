"""Project OpenTelemetry GenAI message parts onto canonical messages and tool actions."""

from __future__ import annotations

from pydantic import JsonValue

from exp.common.core.artifacts import JsonObject, sha256_json, strict_equal
from exp.common.traces import TraceSpan
from exp.common.traces.ingest.trace_extensions import json_value

_INPUT = "gen_ai.input.messages"
_OUTPUT = "gen_ai.output.messages"
_CALL = "gen_ai.tool.call.id"
_NAME = "gen_ai.tool.name"
_ARGS = "gen_ai.tool.call.arguments"


def _call_declaration(value: JsonValue) -> JsonValue:
    """Compare redundant call declarations without changing their wire arguments."""
    if not isinstance(value, dict) or not isinstance(function := value.get("function"), dict):
        return value
    normalized = function.copy()
    if "arguments" in normalized:
        normalized["arguments"] = json_value(normalized["arguments"])
    return {**value, "function": normalized}


def _content_part(part: JsonValue) -> JsonValue:
    """Normalize GenAI text in either content array without dropping annotations."""
    if (
        not isinstance(part, dict)
        or part.get("type") != "text"
        or not isinstance(part.get("content"), str)
    ):
        return part
    if "text" in part and part["text"] != part["content"]:
        raise ValueError("Conflicting GenAI text declarations")
    item = part.copy()
    item["text"] = item.pop("content")
    return item


def _combine_content(prefix: list[JsonValue], parts: list[JsonValue]) -> list[JsonValue]:
    """Coalesce the common leading sequence while preserving annotations and both tails."""
    shared: list[JsonValue] = []
    for left, right in zip(prefix, parts, strict=False):
        if strict_equal(left, right):
            shared.append(left)
        elif (
            isinstance(left, dict)
            and isinstance(right, dict)
            and left.get("type") == right.get("type") == "text"
            and isinstance(left.get("text"), str)
            and left["text"] == right.get("text")
            and all(strict_equal(left[k], right[k]) for k in left.keys() & right.keys())
        ):
            shared.append({**left, **right})
        else:
            break
    n = len(shared)
    return [*shared, *prefix[n:], *parts[n:]]


def _message(message: JsonObject) -> JsonObject:
    """Preserve the ordered content of a message while exposing explicit text and calls."""
    parts = message.get("parts")
    if not isinstance(parts, list):
        return message
    result = {k: v for k, v in message.items() if k != "parts"}
    content: list[JsonValue] = []
    calls: list[JsonValue] = []
    for part in parts:
        if (
            isinstance(part, dict)
            and part.get("type") == "tool_call"
            and message.get("role") == "assistant"
        ):
            function: JsonObject = {"name": part.get("name")}
            if "arguments" in part:
                function["arguments"] = part["arguments"]
            calls.append({"id": part.get("id"), "type": "function", "function": function})
        elif (
            isinstance(part, dict)
            and part.get("type") == "tool_call_response"
            and message.get("role") == "tool"
            and len(parts) == 1
        ):
            if part.get("id") is not None:
                if result.get("tool_call_id") not in (None, part["id"]):
                    raise ValueError("Conflicting tool result identities")
                result["tool_call_id"] = part["id"]
            if result.get("content") is None:
                result["content"] = part.get("response")
        else:
            content.append(_content_part(part))
    if calls:
        supplied = result.get("tool_calls")
        if supplied is None or supplied == []:
            result["tool_calls"] = calls
        elif not isinstance(supplied, list) or [_call_declaration(v) for v in supplied] != [
            _call_declaration(v) for v in calls
        ]:
            raise ValueError("Conflicting tool call declarations")
    existing = result.get("content")
    if isinstance(existing, list):
        existing = [_content_part(v) for v in existing]
        result["content"] = existing
    if existing is not None:
        if not content:
            return result
        if isinstance(existing, str):
            prefix: list[JsonValue] = [{"type": "text", "text": existing}]
        else:
            prefix = existing if isinstance(existing, list) else [existing]
        content = _combine_content(prefix, content)
    if (
        not isinstance(result.get("content"), list)
        and len(content) == 1
        and isinstance(content[0], dict)
        and content[0].keys() == {"type", "text"}
        and content[0].get("type") == "text"
        and isinstance(content[0].get("text"), str)
    ):
        result["content"] = content[0]["text"]
    elif content:
        result["content"] = content
    return result


def _messages(attributes: JsonObject, key: str) -> list[JsonValue]:
    """Normalize structured and JSON-encoded part arrays, leaving other encodings intact."""
    raw = json_value(attributes.get(key))
    if not isinstance(raw, list) or not any(isinstance(m, dict) and "parts" in m for m in raw):
        return []
    messages: list[JsonValue] = [_message(m) if isinstance(m, dict) else m for m in raw]
    attributes[key] = messages
    return messages


def model_spans(span: TraceSpan) -> tuple[TraceSpan, ...]:
    """Expand only the current output's action parts, keeping one invocation and usage.

    Every generated action has its own span ID. The original span identity
    links parallel actions and distinguishes them from subsequent executions.
    """
    attrs = span.attributes.copy()
    _messages(attrs, _INPUT)
    output = _messages(attrs, _OUTPUT)
    normalized = span.model_copy(update={"attributes": attrs})
    calls: list[JsonValue] = []
    for message in output:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        items = message.get("tool_calls")
        if isinstance(items, list):
            calls.extend(items)
    if not calls:
        return (normalized,)
    # Singular attributes describe one action, even when the output declares siblings.
    owner = 0
    if len(calls) > 1 and _CALL in attrs:
        matching = [
            i for i, c in enumerate(calls) if isinstance(c, dict) and c.get("id") == attrs[_CALL]
        ]
        if len(matching) != 1:
            raise ValueError("Span tool ID must identify one output call")
        owner = matching[0]
    expanded: list[TraceSpan] = []
    for index, call in enumerate(calls):
        func = call.get("function") if isinstance(call, dict) else None
        if (
            not isinstance(func, dict)
            or not isinstance(func.get("name"), str)
            or not func["name"].strip()
        ):
            raise ValueError("GenAI output tool calls need a tool name")
        assert isinstance(call, dict)
        fields = attrs.copy()
        fields.setdefault("exp.source.span.id", span.span_id)
        for key, value in (
            (_NAME, func["name"]),
            (_CALL, call.get("id")),
            (_ARGS, func.get("arguments")),
        ):
            if index != owner:
                fields.pop(key, None)
            if value is None:
                continue
            if key in fields:
                same = (
                    (json_value(attrs[key]) == json_value(value))
                    if key == _ARGS
                    else (attrs[key] == value)
                )
                if not same:
                    raise ValueError("GenAI output contradicts the span's tool declaration")
            fields[key] = value
        projected = span.model_copy(update={"attributes": fields})
        if index:
            projected = projected.model_copy(
                update={"span_id": sha256_json([span.span_id, "tool", index])[:16], "usage": None}
            )
        expanded.append(projected)
    return tuple(expanded)


def bind_visible_results(spans: list[TraceSpan]) -> None:
    """Fill missing execution content only from a later, explicitly linked tool response.

    Some exporters record the call ID on the execution and carry the observed
    result only in subsequent prompts. Never manufacture an execution, override
    a captured result or select between conflicting observations.
    """
    pending: dict[str, TraceSpan] = {}
    observed: dict[str, tuple[JsonValue, str]] = {}
    conflicts: set[str] = set()
    for span in spans:
        attrs = span.attributes
        if attrs.get("gen_ai.operation.name") == "execute_tool":
            key = attrs.get(_CALL)
            if isinstance(key, str) and "gen_ai.tool.message" not in attrs:
                pending[key] = span
            continue
        if not pending:
            continue
        messages = json_value(attrs.get(_INPUT))
        if not isinstance(messages, list):
            continue
        for message in messages:
            if not isinstance(message, dict) or message.get("role") != "tool":
                continue
            key = message.get("tool_call_id")
            if not isinstance(key, str) or key not in pending or "content" not in message:
                continue
            if pending[key].ended_at > span.started_at:
                continue
            value = message["content"]
            if key in observed and observed[key][0] != value:
                conflicts.add(key)
            else:
                observed.setdefault(key, (value, span.span_id))
    for key, (value, source) in observed.items():
        if key not in conflicts:
            pending[key].attributes.update(
                {"gen_ai.tool.message": value, "exp.source.tool.result.span_id": source}
            )
