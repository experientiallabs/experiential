"""Inspect prepared views at each role boundary and check deterministic elisions."""

import json

import pytest

from exp.build.analyze.base import EvidenceView, estimate_tokens
from exp.build.analyze.views import compact_view, evidence_views, request_view
from exp.build.prepare.evidence import prepare_evidence
from exp.build.prepare.evidence_records import EvidenceSource
from exp.build.prepare.evidence_test import _chat, _normalize, _source
from exp.build.prepare.service_test import conversation
from exp.common.core.artifacts import JsonObject, canonical_json_bytes
from exp.common.project.request_budget import validate_recorded_request
from exp.common.traces import INPUT_HISTORY_PREFIX_KEY, INPUT_MESSAGES_KEY


def test_request_views_cover_the_complete_execution_but_no_future_requests() -> None:
    """Do not leak execution into shared context or alter replay cutoffs."""
    data = prepare_evidence([_source("chat", _chat("where?", "over there", "why?"))])
    views = evidence_views(data)
    assert [v.level for v in views] == ["conversation", "call", "request", "request"]
    before, after = data.requests
    assert "where?" not in str(views[0].state)
    assert "why?" not in str(views[2].state)
    assert "over there" in str(views[2].state["assistant_response"])
    assert "over there" not in str(data.request_messages(before.request_id))
    assert views[3].state["calls"] == []
    assert views[3] == request_view(data, after.request_id)
    assert views[3].state["assistant_response"] is None
    with pytest.raises(ValueError, match="Unknown request"):
        request_view(data, "absent")


def test_tool_actions_and_results_are_individually_addressable() -> None:
    """Capture schemas, error evidence and the distinct IDs of repeated operations."""
    trace = _normalize(conversation(secret=True))
    data = prepare_evidence([EvidenceSource(source_id="sales", traces=(trace,))])
    views = evidence_views(data)
    assert len({v.unit_id for v in views}) == len(views)
    assert [v.level for v in views].count("action") == 2
    assert [v.level for v in views].count("observation") == 2
    assert len({v.group_id for v in views}) == 1
    assert "sensitive-value" not in str([v.state for v in views])
    assert "called:lookup" in views[-1].features
    assert "lookup.arguments.query:str" in views[-1].features
    assert "failed lookup" in str(views[-1].state)


def test_request_keeps_each_attempt_once_and_child_inputs_complete() -> None:
    """Remove cumulative transcript copies without merging genuine repeated attempts."""
    source = conversation()
    source["tools"] = [
        {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    ]
    evidence = prepare_evidence([_source("sales", _normalize(source))])
    before = canonical_json_bytes(evidence)
    views = evidence_views(evidence)
    request = views[-1]
    encoded = canonical_json_bytes(request.state)
    assert encoded.count(b"failed lookup") == 2
    assert encoded.count(b"same lookup") == 2
    assert encoded.count(b"Neither attempt") == 1
    assert encoded.count(b'"tools"') == 1
    children = [v for v in views if v.level == "call"]
    for child, call in zip(children, evidence.calls, strict=True):
        assert child.state["messages"] == list(evidence.call_messages(call.call_id))
    first_action = next(v for v in views if v.level == "action")
    assert canonical_json_bytes(first_action.state).count(b"failed lookup") == 1
    assert first_action.state["focus"] == {"span_id": evidence.calls[0].actions[0].span_id}
    assert canonical_json_bytes(evidence) == before


def test_request_keeps_changed_tools_and_unexpected_visible_messages() -> None:
    """Keep a genuine input edit even when its prefix matches the preceding call."""
    trace = _normalize(conversation())
    trace.spans[-1].attributes["gen_ai.tool.definitions"] = [{"name": "contact"}]
    trace.spans[-1].attributes["gen_ai.system_instructions"] = "Escalate missing orders."
    trace.spans[-1].attributes.pop(INPUT_HISTORY_PREFIX_KEY)
    revised = [*trace.message_history[:3], {"role": "assistant", "content": "Revised summary"}]
    trace.spans[-1].attributes[INPUT_MESSAGES_KEY] = json.dumps(revised)
    scoped = trace.model_copy(update={"message_history": trace.message_history[:3]})
    evidence = prepare_evidence([_source("sales", scoped)])
    views = evidence_views(evidence)
    calls = views[-1].state["calls"]
    assert isinstance(calls, list) and isinstance(calls[-1], dict)
    assert calls[-1]["input_changes"] == {
        "tools": [{"name": "contact"}],
        "instructions": "Escalate missing orders.",
    }
    assert calls[-1]["additional_messages"] == revised[3:]
    assert views[-2].state["messages"] == revised


def test_parallel_results_keep_their_visible_order_without_copying_payloads() -> None:
    """Keep the original action order and record an independently ordered response batch."""
    trace = _normalize(
        {
            "id": "parallel",
            "messages": [
                {"role": "user", "content": "Check both orders"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": name,
                            "function": {"name": "lookup", "arguments": json.dumps({"id": name})},
                        }
                        for name in ("a", "b")
                    ],
                },
                {"role": "tool", "tool_call_id": "b", "content": "missing", "tool_is_error": True},
                {"role": "tool", "tool_call_id": "a", "content": "shipped"},
                {"role": "assistant", "content": "One found"},
            ],
        }
    )
    evidence = prepare_evidence([_source("sales", trace)])
    views = evidence_views(evidence)
    calls = views[-1].state["calls"]
    assert isinstance(calls, list) and isinstance(calls[-1], dict)
    assert canonical_json_bytes(calls).count(b"shipped") == 1
    assert calls[-1]["tool_result_order"] == ["b", "a"]
    assert views[-2].state["messages"] == list(evidence.call_messages(evidence.calls[-1].call_id))


def test_fitting_request_uses_original_state_before_any_shortening() -> None:
    """A token budget smaller than the JSON byte size can hold the full evidence."""
    evidence = prepare_evidence([_source("sales", _normalize(conversation()))])
    request = evidence_views(evidence)[-1]
    size = estimate_tokens(request.state)
    assert size < len(canonical_json_bytes(request.state))
    assert compact_view(request, size) is request


def test_duplicate_keys_in_embedded_output_are_explicitly_omitted() -> None:
    """Keep prepared evidence intact while making a malformed JSON string safe to send."""
    bad = '{"answer":"first","answer":"second"}'
    view = EvidenceView(
        level="request",
        unit_id="request",
        request_id="request",
        conversation_id="conversation",
        group_id="group",
        state={"calls": [{"output": [{"role": "assistant", "content": bad}]}]},
    )
    original = canonical_json_bytes(view.state)
    rendered = compact_view(view, 4096)
    assert rendered is not view
    assert rendered.state["omissions"] == ["$.calls[0].output[0].content"]
    encoded = canonical_json_bytes(rendered.state)
    assert b'"invalid_embedded_json":"duplicate_keys"' in encoded
    assert f'"original_length":{len(bad)}'.encode() in encoded
    assert b"first" not in encoded
    validate_recorded_request(rendered.state)
    assert canonical_json_bytes(view.state) == original


def test_large_structured_duplicate_observation_preserves_schema_and_counts() -> None:
    """Trimming is loss-aware and unable to silently discard required definitions."""
    result = json.dumps([{"name": "order", "body": "x" * 10000} for _ in range(10)])
    tools: JsonObject = {"name": "fetch", "properties": {"query": {"type": "string"}}}
    view = EvidenceView(
        level="request",
        unit_id="r",
        request_id="r",
        conversation_id="c",
        group_id="g",
        state={"tools": tools, "calls": [{"result": result}, {"result": result}]},
    )
    assert compact_view(view, 1000000) is view
    reduced = compact_view(view, 2048)
    assert reduced == compact_view(view, 2048)
    assert "same_as" in str(reduced.state)
    assert "original_length" in str(reduced.state)
    assert reduced.state["omissions"] and reduced.state["tools"] == tools
    assert estimate_tokens(reduced.state) <= 2048
    assert "omissions" not in view.state
    with pytest.raises(ValueError, match="larger context"):
        compact_view(view, 20)


def test_long_request_records_one_explicit_call_range_omission() -> None:
    """A very long attempt keeps tool schemas and sampled transitions within context."""
    calls: list[JsonObject] = [
        {
            "call_id": f"call-{index}",
            "actions": [
                {
                    "name": "lookup",
                    "failed": index % 2 == 0,
                    "result": "package status " * 180,
                }
            ],
        }
        for index in range(491)
    ]
    view = EvidenceView(
        level="request",
        unit_id="long",
        request_id="long",
        conversation_id="long",
        group_id="long",
        state={"tools": [{"name": "lookup"}], "calls": calls},
    )
    reduced = compact_view(view, 10000)
    selected = reduced.state["calls"]
    assert isinstance(selected, list) and len(selected) < len(calls)
    paths = reduced.state["omissions"]
    assert isinstance(paths, list)
    assert any(
        isinstance(path, str) and path.startswith("$.calls[") and ":" in path for path in paths
    )
    assert reduced.state["tools"] == view.state["tools"]
    assert estimate_tokens(reduced.state) <= 10000
    assert view.state["calls"] == calls


def test_request_includes_inline_changed_policy_and_compaction() -> None:
    """Retain independent model history even when earlier tool outputs were summarized."""
    trace = _normalize(conversation())
    attrs = trace.spans[-1].attributes
    attrs.pop(INPUT_HISTORY_PREFIX_KEY)
    replacement = [
        {"role": "system", "content": "New rules"},
        {"role": "user", "content": trace.task},
        {"role": "assistant", "content": "Summary."},
    ]
    attrs[INPUT_MESSAGES_KEY] = json.dumps(replacement)
    # Only the earlier invocations still reference the shared prefix.
    scoped = trace.model_copy(update={"message_history": trace.message_history[:3]})
    evidence = prepare_evidence([_source("support", scoped)])
    views = evidence_views(evidence)
    view = views[-1]
    calls = view.state["calls"]
    assert isinstance(calls, list) and isinstance(calls[-1], dict)
    assert calls[-1]["messages"] == replacement
    assert views[-2].state["messages"] == replacement
    assert "New rules" not in str(view.state["history"])
