"""Resolve sanitized preparation records into evidence for tagging and family review."""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy

from pydantic import JsonValue

from exp.build.analyze.base import EvidenceView, Level, Views, estimate_tokens
from exp.build.prepare.evidence_records import (
    HistoryIndex,
    HistoryMessage,
    PreparedCall,
    PreparedEvidence,
    PreparedInput,
    PreparedRequest,
    ToolAction,
)
from exp.common.core.artifacts import JsonObject, canonical_json_bytes, sha256_json, stable_id
from exp.common.project.request_budget import has_duplicate_recorded_json_keys
from exp.common.traces.ingest.trace_extensions import json_value

VIEW_VERSION = 2


def _shape(path: str, data: JsonValue) -> Iterator[str]:
    """Describe nested result types without using customer values as features."""
    if isinstance(data, dict):
        for key, value in data.items():
            yield from _shape(f"{path}.{key}", value)
    elif isinstance(data, list):
        for value in data:
            yield from _shape(f"{path}[]", value)
    yield f"{path}:{type(data).__name__}"


def _schema_features(tools: JsonValue) -> Iterator[str]:
    """Include available operations even if the actor never attempted them."""
    if tools is None:
        return
    for tool in tools if isinstance(tools, list) else [tools]:
        yield f"schema:{sha256_json(tool)}"
        if isinstance(tool, dict):
            body = tool.get("function", tool)
            if isinstance(body, dict) and isinstance(body.get("name"), str):
                yield f"available:{body['name']}"


def _action_features(action: ToolAction) -> Iterator[str]:
    """Include observed actions and the structures of arguments and observations."""
    yield f"called:{action.name}"
    yield from _shape(f"{action.name}.arguments", json_value(action.arguments))
    if action.result_span_id is not None:
        yield from _shape(f"{action.name}.result", json_value(action.result))


def _input(item: PreparedInput) -> JsonObject:
    """Keep tool definitions, policy, context and explicit input fidelity."""
    return item.model_dump(mode="json", exclude={"history_id", "input_id"})


def _action(action: ToolAction) -> JsonObject:
    """Keep distinct attempts, including missing results and source-ordered pairings."""
    body = action.model_dump(mode="json")
    body["observed"] = action.result_span_id is not None
    return body


def _call(call: PreparedCall) -> JsonObject:
    """Keep each distinct invocation and its ordered, paired observations."""
    return {
        "call_id": call.call_id,
        "input_id": call.input_id,
        "model": call.model_id,
        "status": call.status,
        "output": _output(call),
        "actions": [_action(action) for action in call.actions],
    }


def _output(call: PreparedCall) -> JsonValue:
    """Avoid repeating standard function calls already represented by the actions.

    Preserve any other assistant content and nonstandard or mismatched tool
    payloads verbatim. Compare canonical JSON so booleans never equal integers.
    """
    output = call.output
    if not call.actions or not isinstance(output, list) or len(output) != 1:
        return output
    message = output[0]
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return output
    tools: list[JsonValue] = [
        {
            "type": "function",
            "id": action.tool_call_id,
            "function": {"name": action.name, "arguments": action.arguments},
        }
        for action in call.actions
    ]
    if canonical_json_bytes(message.get("tool_calls")) != canonical_json_bytes(tools):
        return output
    return [{key: value for key, value in message.items() if key != "tool_calls"}]


def _execution_delta(call: PreparedCall, messages: list[JsonObject]) -> JsonObject:
    """Reference matching results in arrival order, retaining any ambiguous suffix in full."""
    explicit: JsonObject = {"additional_messages": list(messages)}
    output = call.output
    if not isinstance(output, list):
        return explicit
    if canonical_json_bytes(messages[: len(output)]) != canonical_json_bytes(output):
        return explicit
    results = [a for a in call.actions if a.result_span_id is not None]
    pending = {a.tool_call_id: a for a in results}
    observations = messages[len(output) :]
    if len(observations) != len(results) or len(pending) != len(results):
        return explicit
    order: list[str] = []
    for observed in observations:
        call_id = observed.get("tool_call_id")
        if not isinstance(call_id, str) or call_id not in pending:
            return explicit
        action = pending.pop(call_id)
        order.append(call_id)
        expected: JsonObject = {
            "role": "tool",
            "tool_call_id": action.tool_call_id,
            "content": action.result,
        }
        if "name" in observed:
            expected["name"] = action.name
        if "tool_is_error" in observed:
            expected["tool_is_error"] = action.failed
        if canonical_json_bytes(observed) != canonical_json_bytes(expected):
            return explicit
    if order != [a.tool_call_id for a in results]:
        return {"tool_result_order": list(order)}
    return {}


def _input_changes(
    previous: PreparedInput,
    current: PreparedInput,
    last: PreparedCall | None,
    records: dict[str, HistoryMessage],
    history: list[JsonValue],
) -> tuple[JsonObject, list[JsonValue]]:
    """Describe an input relative to the preceding invocation or the opening request.

    An ordinary tool loop appends the previous output and its observations.
    Walk the prepared prefix links to check that assumption. Explicitly record
    a different suffix, including an empty one, or a full replacement history
    when the previous prefix is no longer visible. Return the request changes
    and the full message sequence for independently scored child views.
    """
    before = _input(previous)
    changes: JsonObject = {
        key: value
        for key, value in _input(current).items()
        if canonical_json_bytes(value) != canonical_json_bytes(before[key])
    }
    fields: JsonObject = {"input_changes": changes} if changes else {}
    cursor = current.history_id
    added: list[JsonObject] = []
    while cursor is not None and cursor != previous.history_id:
        part = records[cursor]
        added.append(deepcopy(part.message))
        cursor = part.previous
    added.reverse()
    if cursor != previous.history_id:
        fields["messages"] = list(added)
        return fields, list(added)
    if last is not None:
        fields.update(_execution_delta(last, added))
    elif added:
        fields["additional_messages"] = list(added)
    return fields, [*history, *added]


def _unit(
    level: Level,
    identifier: str,
    request: PreparedRequest,
    group: str,
    state: JsonObject,
    features: set[str],
) -> EvidenceView:
    """Bind a sanitized representation to a unique subject and lineage."""
    return EvidenceView(
        level=level,
        unit_id=identifier,
        request_id=request.request_id,
        conversation_id=request.conversation_id,
        group_id=group,
        state={"view_version": VIEW_VERSION, **state},
        features=tuple(sorted(features)),
    )


def action_id(call_id: str, span_id: str) -> str:
    """Address a tool invocation within its owning model call."""
    return stable_id("action", [call_id, span_id])


def observation_id(call_id: str, result_span_id: str) -> str:
    """Address an observed response within its owning model call."""
    return stable_id("observation", [call_id, result_span_id])


def _children(
    request: PreparedRequest,
    group: str,
    call: PreparedCall,
    item: PreparedInput,
    state: JsonObject,
) -> Iterator[EvidenceView]:
    """Expose each invocation and paired tool transition at the declared scope."""
    features = set(_schema_features(item.tools))
    for action in call.actions:
        features.update(_action_features(action))
    yield _unit("call", call.call_id, request, group, state, features)
    for action in call.actions:
        focused = {**state, "focus": {"span_id": action.span_id}}
        action_features = set(_action_features(action))
        yield _unit(
            "action",
            action_id(call.call_id, action.span_id),
            request,
            group,
            focused,
            action_features,
        )
        if action.result_span_id is not None:
            yield _unit(
                "observation",
                observation_id(call.call_id, action.result_span_id),
                request,
                group,
                focused,
                action_features,
            )


def evidence_views(evidence: PreparedEvidence) -> Views:
    """Materialize the conversation, request and invocation units for a single corpus.

    Conversation setup is taken at the opening cutoff. Each request includes
    history through that user message and only the execution linked to that
    request. Child views carry their own observed actor inputs, even for a
    compacted tool loop. All values come from the sanitized preparation.
    """
    history = HistoryIndex(evidence)
    records = {part.history_id: part for part in evidence.histories}
    inputs = {item.input_id: item for item in evidence.inputs}
    calls = {item.call_id: item for item in evidence.calls}
    groups = {rid: group.lineage_group_id for group in evidence.groups for rid in group.request_ids}
    opened: set[str] = set()
    views: list[EvidenceView] = []
    for request in evidence.requests:
        group = groups[request.request_id]
        item = inputs[request.input_id]
        messages = history.input_messages(item.input_id) if not item.missing else ()
        features = set(_schema_features(item.tools))
        if request.conversation_id not in opened:
            opened.add(request.conversation_id)
            setup = _input(item)
            setup["setup"] = [m for m in messages[:-1] if m.get("role") in ("system", "developer")]
            views.append(
                _unit("conversation", request.conversation_id, request, group, setup, features)
            )
        current: JsonValue = messages[-1] if messages else None
        context: JsonObject = {
            **_input(item),
            "history": list(messages[:-1]),
            "user_request": current,
        }
        children: list[JsonValue] = []
        last: PreparedCall | None = None
        previous = item
        seen: list[JsonValue] = list(messages)
        for call_id in request.call_ids:
            call = calls[call_id]
            visible = inputs[call.input_id]
            features.update(_schema_features(visible.tools))
            for action in call.actions:
                features.update(_action_features(action))
            changes, seen = _input_changes(previous, visible, last, records, seen)
            execution = _call(call)
            step: JsonObject = {**execution, **changes}
            if call_id == request.call_ids[-1] and call.status == "complete":
                del step["output"]
            children.append(step)
            child: JsonObject = {
                **_input(visible),
                "user_request": current,
                "call": execution,
            }
            for unit in _children(request, group, call, visible, child):
                # Share the validated, detached prefix across read-only child views.
                # Revalidating each full transcript would copy every nested message.
                state = {**unit.state, "messages": seen or None}
                views.append(unit.model_copy(update={"state": state}))
            previous, last = visible, call
        context["calls"] = children
        context["status"] = request.status
        context["assistant_response"] = last.output if last and last.status == "complete" else None
        views.append(_unit("request", request.request_id, request, group, context, features))
    return tuple(views)


def request_view(evidence: PreparedEvidence, request_id: str) -> EvidenceView:
    """Resolve one canonical analysis view without changing the replay cutoff."""
    for view in evidence_views(evidence):
        if view.level == "request" and view.unit_id == request_id:
            return view
    raise ValueError("Unknown request ID. Select a request from the verified preparation.")


def _shorten(
    data: JsonValue,
    limit: int,
    path: str,
    omitted: list[str],
    seen: dict[str, str],
    *,
    observation: bool = False,
) -> JsonValue:
    """Elide repeated evidence and long field values without deleting tool definitions."""
    if observation and data is not None:
        key = sha256_json(data)
        if key in seen:
            omitted.append(path)
            return {"same_as": seen[key]}
        seen[key] = path
    if isinstance(data, dict):
        result: JsonObject = {}
        for name, value in data.items():
            if name == "tools":
                result[name] = value
            else:
                result[name] = _shorten(
                    value,
                    limit,
                    f"{path}.{name}",
                    omitted,
                    seen,
                    observation=name == "result"
                    or (name == "content" and data.get("role") == "tool"),
                )
        return result
    if isinstance(data, list):
        if path == "$.calls" and len(data) > 128:
            keep = min(64, max(16, limit // 64))
            middle = data[keep : len(data) - keep]
            tools: set[str] = set()
            actions = failures = 0
            for call in middle:
                if not isinstance(call, dict) or not isinstance(call.get("actions"), list):
                    continue
                for action in call["actions"]:
                    if isinstance(action, dict):
                        actions += 1
                        failures += action.get("failed") is True
                        if isinstance(action.get("name"), str):
                            tools.add(action["name"])
            omitted.append(f"$.calls[{keep}:{len(data) - keep}]")
            before = [
                _shorten(item, limit, f"{path}[{index}]", omitted, seen)
                for index, item in enumerate(data[:keep])
            ]
            after = [
                _shorten(item, limit, f"{path}[{index}]", omitted, seen)
                for index, item in enumerate(data[-keep:], start=len(data) - keep)
            ]
            summary: JsonObject = {
                "omitted_calls": len(middle),
                "observed_actions": actions,
                "failed_actions": failures,
                "observed_tools": sorted(tools),
            }
            return [*before, summary, *after]
        items = data
        if observation and len(data) > max(1, limit // 128):
            omitted.append(path)
            items = data[: max(1, limit // 128)]
        shortened = [_shorten(v, limit, f"{path}[{i}]", omitted, seen) for i, v in enumerate(items)]
        if items is not data:
            shortened.append(
                {"original_length": len(data), "omitted_items": len(data) - len(items)}
            )
        return shortened
    if isinstance(data, str) and len(data) > limit:
        if data.lstrip().startswith(("{", "[")):
            parsed = json_value(data)
            if isinstance(parsed, dict | list):
                omitted.append(path)
                return _shorten(parsed, limit, path, omitted, seen, observation=observation)
        omitted.append(path)
        return data[:limit] + f" [omitted {len(data) - limit} chars]"
    return data


def _omit_duplicate_json(value: JsonValue, path: str, omitted: list[str]) -> JsonValue:
    """Replace ambiguous nested JSON with an explicit, content-free omission marker."""
    if isinstance(value, dict):
        return {
            key: _omit_duplicate_json(item, f"{path}.{key}", omitted) for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _omit_duplicate_json(item, f"{path}[{index}]", omitted)
            for index, item in enumerate(value)
        ]
    if isinstance(value, str) and has_duplicate_recorded_json_keys(value):
        omitted.append(path)
        return {
            "invalid_embedded_json": "duplicate_keys",
            "original_length": len(value),
        }
    return value


def view_variants(view: EvidenceView) -> Iterator[EvidenceView]:
    """Yield the lossless state first, then deterministic reductions for sizing and replay."""
    unsafe: list[str] = []
    state = _omit_duplicate_json(view.state, "$", unsafe)
    if unsafe:
        assert isinstance(state, dict)
        state["omissions"] = list(unsafe)
        safe = view.model_copy(update={"state": state})
    else:
        safe = view
    yield safe
    for limit in (4096, 2048, 1024, 512, 256, 128, 64):
        omitted: list[str] = []
        data = _shorten(safe.state, limit, "$", omitted, {})
        assert isinstance(data, dict)
        data["omissions"] = list(dict.fromkeys([*unsafe, *omitted]))
        yield view.model_copy(update={"state": data})


def compact_view(view: EvidenceView, max_tokens: int) -> EvidenceView:
    """Fit a versioned derived view within a conservative input allowance.

    Args:
        view: Original unit, never modified.
        max_tokens: Remaining allowance after prompt and response reservations.

    Returns:
        The original view if it fits or a bounded copy naming omissions.

    Raises:
        ValueError: Essential structure cannot fit even at the smallest detail limit.
    """
    for candidate in view_variants(view):
        if estimate_tokens(candidate.state) <= max_tokens:
            return candidate
    raise ValueError(
        f"Essential evidence for {view.unit_id} exceeds budget. Choose a larger context model."
    )
