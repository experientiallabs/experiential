"""Capture record parsing and storage plans."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from uuid import UUID

import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.capture.segments.records import (
    CaptureRecordError,
    apply_storage_plan,
    organization_uuid,
    parse_capture_record,
)

ORG = UUID("00000000-0000-4000-8000-000000000001")
MARKER = "$experiential_capture_part_0123456789abcdef01234567"


def record(
    request_id: str = "request-1", *, response: bool = True, protocol: str = "chat_completions"
) -> JsonObject:
    """A self-contained schema 1 record as the engine encodes it."""
    body = {
        "id": "chatcmpl_1",
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        "choices": [{"index": 0, "message": {"content": "answer"}}],
    }
    return {
        "schema_version": 1,
        "request": {
            "request_id": request_id,
            "scope": {
                "organization_id": str(ORG),
                "identity_id": "identity",
                "application_id": "gateway",
            },
            "protocol": protocol,
            "model_id": "model",
            "context": {
                "schema_version": 1,
                "request": {
                    "messages": [{"role": "user", "content": "task"}],
                    "tools": [{"name": "search"}],
                },
                "provider_internal": {"thinking_budget": 4096},
                "source_json": "{}",
            },
        },
        "response": {"kind": "json", "status": 200, "body": body} if response else None,
        "deployment_id": "deployment",
        "captured_at": 1.5,
    }


def node(value: JsonObject, *path: str) -> JsonObject:
    """The JSON object at ``path`` inside ``value``."""
    for key in path:
        child = value[key]
        assert isinstance(child, dict)
        value = child
    return value


def raw(value: JsonObject) -> bytes:
    """Encode a record as the engine hands it over."""
    return json.dumps(value).encode()


def split_record(tmp_path: Path, request_id: str = "request-1") -> tuple[object, ...]:
    """A split record as the engine hands it over: skeleton, marker and part files."""
    messages_path = tmp_path / f"{request_id}-messages"
    messages_path.write_text(json.dumps([{"role": "user", "content": "x" * 5000}]), "utf-8")
    frames_path = tmp_path / f"{request_id}-frames"
    lines = [json.dumps({"choices": [{"delta": {"content": "y" * 100}}]}) for _ in range(20)]
    frames_path.write_text("\n".join([*lines, json.dumps("[DONE]")]) + "\n", "utf-8")
    skeleton = record(request_id)
    node(skeleton, "request", "context", "request")["messages"] = {MARKER: 0}
    skeleton["response"] = {"kind": "sse", "status": 200, "frames": {MARKER: 1}}
    return (
        "split",
        raw(skeleton),
        MARKER,
        [
            ("json", str(messages_path), messages_path.stat().st_size),
            ("frames", str(frames_path), frames_path.stat().st_size),
        ],
    )


def test_a_self_contained_record_parses_to_its_identity() -> None:
    """The organization comes from the authority scope, never caller metadata."""
    capture = parse_capture_record(raw(record()))

    assert (capture.request_id, capture.org_id, capture.protocol) == (
        "request-1",
        ORG,
        "chat_completions",
    )
    assert capture.complete
    assert not parse_capture_record(raw(record(response=False))).complete


def test_the_organization_resolver_decides_the_segment_organization() -> None:
    """A deployment maps its own identifiers; a UUID is itself and other names are stable."""
    prefixed = record()
    node(prefixed, "request", "scope")["organization_id"] = f"org-{ORG}"
    capture = parse_capture_record(
        raw(prefixed), organization=lambda name: UUID(name.removeprefix("org-"))
    )
    assert capture.org_id == ORG
    assert organization_uuid("tenant-1") == organization_uuid("tenant-1")
    assert organization_uuid("tenant-1") != organization_uuid("tenant-2")
    assert organization_uuid(str(ORG)) == ORG
    with pytest.raises(CaptureRecordError, match="identity"):
        parse_capture_record(raw(prefixed), organization=lambda _name: None)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda value: value.update(schema_version=2),
        lambda value: node(value, "request").update(protocol="embeddings"),
        lambda value: node(value, "request", "context").update(schema_version=2),
        lambda value: node(value, "request", "context", "request").update(messages="task"),
        lambda value: value.update(response={"kind": "sse", "frames": {}}),
        lambda value: value.update(response={"kind": "json"}),
    ],
)
def test_records_outside_the_contract_are_refused(mutate: Callable[[JsonObject], None]) -> None:
    """A completion reference, an unknown protocol or a malformed part is never stored."""
    value = record()
    mutate(value)
    with pytest.raises(CaptureRecordError):
        parse_capture_record(raw(value))


def test_oversized_or_undecodable_records_are_refused() -> None:
    """The 16 MiB record bound holds, and only JSON is parsed."""
    with pytest.raises(CaptureRecordError, match="bound"):
        parse_capture_record(b" " * (16 * 1024 * 1024 + 1))
    with pytest.raises(CaptureRecordError, match="JSON"):
        parse_capture_record(b"{not json")


def test_a_split_record_parses_with_its_parts(tmp_path: Path) -> None:
    """A skeleton naming disk parts is a complete record with a split."""
    capture = parse_capture_record(split_record(tmp_path))
    assert capture.split is not None
    assert capture.complete
    assert [part.kind for part in capture.split.parts] == ["json", "frames"]


def test_a_split_record_with_a_missing_part_is_refused(tmp_path: Path) -> None:
    """A reference to a part the record does not carry breaks the contract."""
    value = split_record(tmp_path)
    skeleton = json.loads(value[1])  # ty: ignore[invalid-argument-type]
    node(skeleton, "request", "context", "request")["messages"] = {MARKER: 5}
    with pytest.raises(CaptureRecordError):
        parse_capture_record(("split", raw(skeleton), value[2], value[3]))


def test_no_request_plan_leaves_no_prompt_in_source_json_or_provider_context() -> None:
    """A plan that forbids the request leaves the prompt nowhere in the record.

    A prompt with a NUL or lone surrogate makes the engine keep the whole
    document as escaped ``context.source_json``, and replayed reasoning lives in
    ``context.provider_context``. Both sit beside ``context.request`` and must
    not survive the plan that empties ``messages`` and the wire request.
    """
    value = record()
    marker = "PRIVATE-PROMPT-7731"
    context = node(value, "request", "context")
    node(context, "request")["messages"] = [{"role": "user", "content": f"{marker}\x00"}]
    context["source_json"] = json.dumps(
        {"request": {"messages": [{"role": "user", "content": f"{marker}\x00"}]}}
    )
    context["provider_context"] = {"provider_replay": [{"provider_reasoning": [{"text": marker}]}]}
    value["transport"] = {"wire_request": {"messages": marker}, "kind": "http"}
    kept = apply_storage_plan(parse_capture_record(raw(value)), False, True)
    assert marker not in json.dumps(kept.record)
    assert kept.record["transport"] == {"kind": "http"}
    assert kept.record["response"] is not None


def test_no_response_plan_drops_the_response_and_a_full_plan_changes_nothing() -> None:
    """The plan only tightens."""
    capture = parse_capture_record(raw(record()))
    assert apply_storage_plan(capture, True, True) is capture
    assert apply_storage_plan(capture, True, False).record["response"] is None
    assert capture.record["response"] is not None


def test_no_response_plan_clears_every_response_derived_field() -> None:
    """Reasoning, tool calls, metrics, Gemini parts, logprobs and the transport go too.

    The same fields the native collector's span-based plan clears; a field the
    record does not carry is not added.
    """
    value = record()
    value.update(
        provider_reasoning="secret reasoning",
        provider_reasoning_source_json='{"r":1}',
        provider_tool_calls_json='[{"name":"search"}]',
        metrics={"ttft_ms": 12},
        gemini_thought_parts=[{"text": "pondered"}],
        gemini_thought_parts_source_json="[]",
        provider_logprobs={"logprobs_injected": True, "content": []},
        transport={"kind": "http", "wire_request": {"body": "task"}},
    )
    kept = apply_storage_plan(parse_capture_record(raw(value)), True, False).record
    assert kept["response"] is None
    for field in (
        "provider_reasoning",
        "provider_reasoning_source_json",
        "provider_tool_calls_json",
        "metrics",
        "gemini_thought_parts_source_json",
    ):
        assert kept[field] is None
    assert kept["gemini_thought_parts"] == []
    assert "provider_logprobs" not in kept
    assert "transport" not in kept
    for leaked in ("secret reasoning", "search", "pondered", "ttft_ms", "wire_request"):
        assert leaked not in json.dumps(kept["response"])
        assert leaked not in json.dumps({k: v for k, v in kept.items() if k != "request"})
    bare = apply_storage_plan(parse_capture_record(raw(record())), True, False).record
    assert "metrics" not in bare
    assert "gemini_thought_parts" not in bare
    both = apply_storage_plan(parse_capture_record(raw(value)), False, False).record
    assert node(both, "request", "context", "request")["messages"] == []
    assert "transport" not in both


def test_a_split_record_whose_plan_drops_a_part_is_refused(tmp_path: Path) -> None:
    """A spilled record cannot be rewritten cheaply, so it is refused whole."""
    capture = parse_capture_record(split_record(tmp_path))
    with pytest.raises(CaptureRecordError, match="spilled"):
        apply_storage_plan(capture, False, True)
