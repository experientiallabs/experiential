"""Check tool-set sharing and validation across the private evidence wire format."""

import json

import pytest

from exp.build.prepare.evidence import EvidenceSource, prepare_evidence
from exp.build.prepare.evidence_io import decode_evidence, encode_evidence
from exp.build.prepare.evidence_records_test import _source


def test_round_trip_shared_and_missing_tools() -> None:
    """Exact schemas stay ordered and type-sensitive, including null and empty declarations."""
    source = _source()
    values = [None, [], [{"type": True}], [{"type": 1}], [{"type": True}]]
    sources = []
    for i, value in enumerate(values):
        trace = source.traces[0].model_copy(deep=True)
        if value is not None:
            trace.spans[0].attributes["gen_ai.tool.definitions"] = value
        sources.append(EvidenceSource(source_id=f"s{i}", traces=(trace,)))
    evidence = prepare_evidence(sources)
    payload = encode_evidence(evidence)
    assert json.loads(payload)["tool_sets"] == values[1:4]
    restored = decode_evidence(payload)
    assert restored == evidence
    assert encode_evidence(restored) == payload


@pytest.mark.parametrize("ref", [b"-1", b"1", b"true", b"null", b'"0"'])
def test_invalid_reference_rejected(ref: bytes) -> None:
    """Reject invalid indices and tool sets left without any owner."""
    source = _source()
    source.traces[0].spans[0].attributes["gen_ai.tool.definitions"] = []
    payload = encode_evidence(prepare_evidence([source]))
    assert b'"tool_set":0' in payload
    with pytest.raises(ValueError, match="evidence"):
        decode_evidence(payload.replace(b'"tool_set":0', b'"tool_set":' + ref))
