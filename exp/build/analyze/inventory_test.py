"""Check explicit scopes and canonical inventory discovery from real prepared traces."""

from exp.build.analyze.inventory import Corpus
from exp.build.analyze.tests.support import tool
from exp.build.prepare.evidence import prepare_evidence
from exp.build.prepare.evidence_test import _normalize, _source
from exp.build.prepare.service_test import conversation


def test_union_includes_later_uninvoked_tools_and_reuses_exact_definitions() -> None:
    """Called tools cannot substitute for declarations or grant earlier permissions."""
    trace = _normalize({**conversation(), "tools": [tool(), tool("unused")]})
    trace.spans[-1].attributes["gen_ai.tool.definitions"] = [tool("added"), tool()]
    data = prepare_evidence([_source("orders", trace)])
    corpus = Corpus(data)
    row = corpus.inventory[data.requests[0].request_id]
    assert row.status is None and row.observations == 2
    assert len(row.definitions) == len(corpus.available()) == 3
    assert {t.name for t in corpus.tools.values()} == {"lookup", "unused", "added"}
    assert "added" not in corpus.action_tools(data.calls[0])


def test_distinguish_unknown_empty_invalid_and_conflicting_declarations() -> None:
    """An attempted operation without its declaration never creates a capability."""
    missing = _normalize(conversation("missing"))
    empty = _normalize({**conversation("empty"), "tools": []})
    invalid = _normalize({**conversation("bad"), "tools": [tool("invalid.name")]})
    conflict = _normalize({**conversation("conflict"), "tools": [tool()]})
    conflict.spans[-1].attributes["gen_ai.tool.definitions"] = [
        {"name": "lookup", "input_schema": {"type": "string"}}
    ]
    data = prepare_evidence([_source("orders", missing, empty, invalid, conflict)])
    corpus = Corpus(data)
    assert {i.status for i in corpus.inventory.values()} == {
        "missing_tools",
        "empty_tools",
        "invalid_tools",
        "conflicting_tools",
    }
    assert not corpus.available()
