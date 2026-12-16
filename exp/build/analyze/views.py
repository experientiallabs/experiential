"""Resolve sanitized preparation records into evidence for tagging and family review."""

from __future__ import annotations

from collections.abc import Iterator

from pydantic import JsonValue

from exp.build.analyze.base import EvidenceView, Level, Views, estimate_tokens
from exp.build.prepare.evidence_records import (
    HistoryIndex,
    PreparedCall,
    PreparedEvidence,
    PreparedInput,
    PreparedRequest,
    ToolAction,
)
from exp.common.core.artifacts import JsonObject, canonical_json_bytes, sha256_json, stable_id
from exp.common.traces.ingest.trace_extensions import json_value

VIEW_VERSION = 1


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


def _call(call: PreparedCall, item: PreparedInput, parent: PreparedInput) -> JsonObject:
    """Retain call-specific input changes with their exact prepared reference."""
    data: JsonObject = {
        "call_id": call.call_id,
        "input_id": call.input_id,
        "model": call.model_id,
        "status": call.status,
        "output": call.output,
        "actions": [_action(action) for action in call.actions],
    }
    if call.input_id != parent.input_id:
        data["input"] = _input(item)
    return data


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
        focused = {**state, "focus": _action(action)}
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
        for call_id in request.call_ids:
            last = calls[call_id]
            visible = inputs[last.input_id]
            features.update(_schema_features(visible.tools))
            for action in last.actions:
                features.update(_action_features(action))
            execution = _call(last, visible, item)
            seen_messages = history.input_messages(visible.input_id) if not visible.missing else ()
            if last.input_id != request.input_id and seen_messages:
                if messages and seen_messages[: len(messages)] == messages:
                    execution["additional_messages"] = list(seen_messages[len(messages) :])
                else:
                    execution["messages"] = list(seen_messages)
            children.append(execution)
            child: JsonObject = {
                **_input(visible),
                "user_request": current,
                "messages": list(seen_messages) if seen_messages else None,
                "call": execution,
            }
            views.extend(_children(request, group, last, visible, child))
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
    size = len(canonical_json_bytes(view.state))
    if size <= max_tokens:
        return view
    for limit in (4096, 2048, 1024, 512, 256, 128, 64):
        omitted: list[str] = []
        data = _shorten(view.state, limit, "$", omitted, {})
        assert isinstance(data, dict)
        data["omissions"] = list(dict.fromkeys(omitted))
        if estimate_tokens(data) <= max_tokens:
            return view.model_copy(update={"state": data})
    raise ValueError(
        f"Essential evidence for {view.unit_id} exceeds budget. Choose a larger context model."
    )
