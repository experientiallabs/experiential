"""Exact declared-record cleanup and normalized trace identity coverage."""

import json
from pathlib import Path

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.traces.ingest.preparation import PreparationInventory
from exp.common.traces.ingest.streaming import normalization_workspace


def test_conflicting_chat_ids_preserve_both_records_and_exact_duplicates(tmp_path: Path) -> None:
    """A reused chat ID cannot cause duplicate history exclusions or merge different replies."""
    path = tmp_path / "replies.jsonl"
    original_id = "sk-" + "x" * 42
    records = [
        {
            field: original_id,
            "messages": [
                {"role": "user", "content": "Status?"},
                {"role": "assistant", "content": answer},
            ],
        }
        for field, answer in (("id", "A"), ("trace_id", "B"), ("trace_id", "B"))
    ]
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    with normalization_workspace("chat-json") as normalized:
        inventory = PreparationInventory(normalized)
        normalized.file(path, record_transform=inventory.record, record_observer=inventory.observe)
        inventory.sanitize()
        assert not normalized.issues
        traces = tuple(normalized.traces())
        assert len(traces) == 2
        assert len({trace.trace_id for trace in traces}) == 2
        assert {t.spans[0].attributes["gen_ai.completion"] for t in traces} == {"A", "B"}
        assert all(original_id not in t.model_dump_json() for t in traces)
        first, second, duplicate = inventory.record_mapping()
        assert [r["mapping_status"] for r in (first, second, duplicate)] == [
            "accepted",
            "accepted",
            "duplicate",
        ]
        assert duplicate["duplicate_of"] == 2
        assert first["declared_identity_sha256"] == second["declared_identity_sha256"]
        assert first["source_trace_id_sha256"] != second["source_trace_id_sha256"]
        assert second["source_trace_id_sha256"] == duplicate["source_trace_id_sha256"]


def test_different_declared_span_ids_and_results_are_preserved() -> None:
    """Only equal records carrying the same declared source identity may be removed."""
    with normalization_workspace("otel-genai") as normalized:
        inventory = PreparationInventory(normalized)
        first: JsonObject = {"trace_id": "trace", "span_id": "one", "result": "same"}
        second: JsonObject = {**first, "span_id": "two"}
        changed: JsonObject = {**first, "result": "different"}
        assert inventory.record(first, 1) == first
        assert inventory.record(first, 2) is None
        assert inventory.record(second, 3) == second
        assert inventory.record(changed, 4) == changed
        assert inventory.duplicates == 1
        assert tuple(inventory.record_mapping())[1]["duplicate_of"] == 1


@pytest.mark.parametrize("source", ["otlp", "otel-genai", "phoenix"])
def test_otlp_envelopes_deduplicate_only_equal_declared_spans(source: str) -> None:
    """Adapters receiving OTLP envelopes recognize their nested transport identity."""
    span: JsonObject = {"traceId": "trace", "spanId": "span", "name": "first result"}
    payload: JsonObject = {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}
    changed: JsonObject = {
        "resourceSpans": [{"scopeSpans": [{"spans": [{**span, "name": "changed result"}]}]}]
    }
    with normalization_workspace(source) as normalized:
        inventory = PreparationInventory(normalized)
        assert inventory.record(payload, 1) == payload
        assert inventory.record(payload, 2) is None
        assert inventory.record(changed, 3) == changed
        assert inventory.duplicates == 1


def test_native_phoenix_context_identity_preserves_distinct_actions() -> None:
    """Nested Phoenix identities collapse one export repeat while keeping a separate span."""
    payload: JsonObject = {"context": {"trace_id": "trace", "span_id": "span-1"}, "output": "same"}
    distinct: JsonObject = {**payload, "context": {"trace_id": "trace", "span_id": "span-2"}}
    with normalization_workspace("phoenix") as normalized:
        inventory = PreparationInventory(normalized)
        assert inventory.record(payload, 1) == payload
        assert inventory.record(payload, 2) is None
        assert inventory.record(distinct, 3) == distinct
        assert inventory.duplicates == 1
