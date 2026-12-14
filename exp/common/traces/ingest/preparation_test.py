"""Exact declared-record cleanup and normalized trace identity coverage."""

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.traces.ingest.preparation import PreparationInventory
from exp.common.traces.ingest.streaming import normalization_workspace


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
