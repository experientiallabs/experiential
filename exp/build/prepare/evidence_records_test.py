"""Verify the integrity of source, input and request links in saved evidence."""

import pytest

from exp.build.prepare.evidence import EvidenceSource, PreparedEvidence, prepare_evidence
from exp.common.core.artifacts import SourceIdentity
from exp.common.traces.ingest import CHAT_JSON_SOURCE


def _source() -> EvidenceSource:
    """Normalize two independent actor inputs in one source."""
    observed = CHAT_JSON_SOURCE.normalize(
        [
            {
                "trace_id": key,
                "messages": [
                    {"role": "user", "content": key},
                    {"role": "assistant", "content": "response"},
                ],
            }
            for key in ("one", "two")
        ],
        source=SourceIdentity(kind="manual", source_id="test"),
    )
    assert not observed.issues
    return EvidenceSource(source_id="first", traces=observed.traces)


@pytest.mark.parametrize(
    "collection", ["traces", "requests", "calls", "inputs", "histories", "groups"]
)
def test_partial_graph_is_unreadable(collection: str) -> None:
    """All linked evidence is mandatory for restoring a completed handoff."""
    prepared = prepare_evidence([_source()])
    raw = prepared.model_dump(mode="json")
    raw[collection] = raw[collection][1:]
    with pytest.raises(ValueError, match="evidence"):
        PreparedEvidence.model_validate(raw)


def test_inconsistent_status_is_unreadable() -> None:
    """A parent that claims no response cannot bind a completed invocation."""
    raw = prepare_evidence([_source()]).model_dump(mode="json")
    raw["requests"][0]["status"] = "unanswered"
    with pytest.raises(ValueError, match="outcome"):
        PreparedEvidence.model_validate(raw)


def test_restored_evidence_verifies_its_exact_source_import() -> None:
    """The same labels cannot stand in for the wrong trace or input history."""
    source = _source()
    prepared = prepare_evidence([source])
    restored = PreparedEvidence.model_validate_json(prepared.model_dump_json())
    restored.verify_sources([source])
    changed = source.traces[0].model_copy(update={"task": "modified"})
    with pytest.raises(ValueError, match="trace imports"):
        restored.verify_sources([source.model_copy(update={"traces": (changed, source.traces[1])})])
    with pytest.raises(ValueError, match="unknown request"):
        restored.request_messages("unknown")
    with pytest.raises(ValueError, match="unknown call"):
        restored.call_messages("unknown")
    first = restored.calls[0]
    before = restored.model_dump_json()
    restored.call_messages(first.call_id)[0].clear()
    assert restored.model_dump_json() == before


def test_repeated_source_identifier_is_ambiguous() -> None:
    """Ingestion requires distinct source labels, even for byte-identical sources."""
    source = _source()
    with pytest.raises(ValueError, match="unique source_id"):
        prepare_evidence([source, source])
