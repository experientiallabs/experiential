"""Inspect prepared views at each role boundary and check deterministic elisions."""

import json

import pytest

from exp.build.analyze.base import EvidenceView, estimate_tokens
from exp.build.analyze.views import compact_view, evidence_views, request_view
from exp.build.prepare.evidence import prepare_evidence
from exp.build.prepare.evidence_records import EvidenceSource
from exp.build.prepare.evidence_test import _chat, _normalize, _source
from exp.build.prepare.service_test import conversation
from exp.common.core.artifacts import JsonObject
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
    view = request_view(evidence, evidence.requests[0].request_id)
    calls = view.state["calls"]
    assert isinstance(calls, list) and isinstance(calls[-1], dict)
    assert calls[-1]["messages"] == replacement
    assert "New rules" not in str(view.state["history"])
