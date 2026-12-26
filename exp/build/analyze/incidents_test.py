"""Distinguish uncertain observations from confirmed schema violations."""

from exp.build.analyze.incidents import local_checks
from exp.build.analyze.inventory import Corpus
from exp.build.prepare.evidence import prepare_evidence
from exp.build.prepare.evidence_test import _normalize, _source
from exp.build.prepare.service_test import conversation
from exp.common.core.artifacts import JsonObject


def _fixture(schema: JsonObject, *, masked: bool = False) -> Corpus:
    """Create repeated failing lookups under an explicit contract."""
    trace = _normalize(
        {**conversation(secret=masked), "tools": [{"name": "lookup", "input_schema": schema}]}
    )
    return Corpus(prepare_evidence([_source("orders", trace)]))


def test_failures_retries_and_recovery_do_not_imply_blame() -> None:
    """A repeated outage and an eventual successful retry are observable signals."""
    corpus = _fixture({"type": "object"})
    request = corpus.evidence.requests[0]
    signals, incidents = local_checks(corpus, request)
    assert [s.kind for s in signals] == [
        "failed_tool",
        "failed_tool",
        "repeated_arguments",
        "failure_streak",
    ]
    assert not incidents
    second = corpus.calls[request.call_ids[1]]
    action = second.actions[0].model_copy(update={"failed": False})
    corpus.calls[second.call_id] = second.model_copy(update={"actions": (action,)})
    signals, incidents = local_checks(corpus, request)
    assert not incidents and signals[-1].kind == "successful_retry"
    assert signals[-1].related_action_id == signals[0].action_id


def test_invalid_arguments_require_an_unambiguous_schema_and_arguments() -> None:
    """Masked data, invalid schemas and unresolved references cannot establish a mistake."""
    schema: JsonObject = {"type": "object", "required": ["order_id"]}
    corpus = _fixture(schema)
    signals, incidents = local_checks(corpus, corpus.evidence.requests[0])
    assert len(incidents) == 2 and len({i.incident_id for i in incidents}) == 2
    assert all(i.kind == "invalid_arguments" and i.origin == "local" for i in incidents)
    assert [s.action_id for s in signals if s.kind == "invalid_arguments"] == [
        i.action_ids[0] for i in incidents
    ]
    for unknown in (
        _fixture(schema, masked=True),
        _fixture({"type": "invalid"}),
        _fixture({"$ref": "https://invalid.example/schema"}),
    ):
        signals, incidents = local_checks(unknown, unknown.evidence.requests[0])
        assert not incidents and "unchecked_schema" in {s.kind for s in signals}
