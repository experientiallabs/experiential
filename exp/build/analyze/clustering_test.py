"""Test stable tool neighborhoods, request set similarity and independent support."""

import math

import pytest

from exp.build.analyze.clusterers.interfaces import ClusteringMethod
from exp.build.analyze.clustering import cluster_embeddings, group_requests, vocabulary
from exp.build.analyze.contracts import AnalysisPolicy
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.state.encoding import decision
from exp.build.analyze.state.vocabulary import vocabulary as state_vocabulary
from exp.build.analyze.tests.support import tool
from exp.build.prepare.evidence import prepare_evidence
from exp.build.prepare.evidence_test import _normalize, _source
from exp.common.models import Embedding
from exp.common.tasks import ToolSchema


def test_density_medoid_noise_and_order_invariance() -> None:
    """Connect density-reachable aliases, retaining each isolated operation."""
    vectors = {
        k: Embedding(values=(math.cos(t), math.sin(t)))
        for k, t in zip("abcd", (0, 0.3, 0.6, 2), strict=True)
    }
    expected = [("b", ("a", "b", "c")), ("d", ("d",))]
    assert cluster_embeddings(vectors, 0.95, method="dbscan", min_neighbors=3) == expected
    assert (
        cluster_embeddings(dict(reversed(vectors.items())), 0.95, method="dbscan", min_neighbors=3)
        == expected
    )
    with pytest.raises(ValueError, match="dimensions"):
        cluster_embeddings({**vectors, "e": Embedding(values=(1.0,))}, 0.95, method="dbscan")


def test_tool_neighborhoods_use_only_embedding_similarity() -> None:
    """Group change-log aliases even when their names or parameter schemas differ."""
    tools = {
        key: ToolSchema(
            name=key, description="Fetch a change log.", input_schema={"type": "object"}
        )
        for key in ("get_change_log", "fetch_change_log", "retrieve_change_log", "other")
    }
    tools["retrieve_change_log"] = tools["retrieve_change_log"].model_copy(
        update={"input_schema": {"type": "object", "required": ["id"]}}
    )
    vectors = {k: Embedding(values=(0.0, 1.0) if k == "other" else (1.0, 0.0)) for k in tools}
    caps = vocabulary(tools, vectors, AnalysisPolicy())
    assert {c.members for c in caps} == {
        ("fetch_change_log", "get_change_log", "retrieve_change_log"),
        ("other",),
    }


def test_binary_alias_collapse_and_complete_link_membership() -> None:
    """A shared middle inventory cannot connect incompatible endpoint requests."""
    names = [["lookup"], ["alias", "lookup"], ["alias", "list"], ["list"]]
    traces = [
        _normalize(
            {
                "id": str(n),
                "messages": [{"role": "user", "content": f"Order {n}"}],
                "tools": [tool(k) for k in keys],
            }
        )
        for n, keys in enumerate(names)
    ]
    corpus = Corpus(prepare_evidence([_source("support", *traces)]))
    options = AnalysisPolicy(
        state_enabled=False, min_family_size=1, min_observations=0, family_similarity=0.5
    )
    vectors = {
        k: Embedding(values=(1.0, 0.0) if t.name == "list" else (0.0, 1.0))
        for k, t in corpus.tools.items()
    }
    caps = vocabulary(corpus.tools, vectors, options)
    rows, families = group_requests(corpus, caps, options)
    assert len(caps) == 2 and len(families) == 2
    assert sorted(len(f.members) for f in families) == [1, 3]
    assert sorted(len(r.capabilities) for r in rows) == [1, 1, 1, 2]
    assert {key for f in families for key in f.members} == set(corpus.requests)
    assert not group_requests(corpus, caps, AnalysisPolicy(state_enabled=False))[1]

    density = options.model_copy(update={"family_clustering": "dbscan"})
    _, (joined,) = group_requests(corpus, caps, density)
    assert set(joined.members) == set(corpus.requests)
    sparse = density.model_copy(update={"family_min_neighbors": 5})
    _, isolated = group_requests(corpus, caps, sparse)
    assert sorted(len(f.members) for f in isolated) == [1, 1, 2]


def test_family_retains_schema_fields_of_every_alias() -> None:
    """A common representative preserves the fields of all original member tools."""
    traces = [
        _normalize(
            {
                "id": name,
                "messages": [{"role": "user", "content": f"Find order by {arg}"}],
                "tools": [
                    {
                        "name": name,
                        "input_schema": {
                            "type": "object",
                            "properties": {arg: {"type": "string"}},
                        },
                    }
                ],
            }
        )
        for name, arg in (("lookup", "order_id"), ("find", "order_number"))
    ]
    corpus = Corpus(prepare_evidence([_source("orders", *traces)]))
    options = AnalysisPolicy(state_enabled=False, min_family_size=1, min_observations=0)
    vectors = {k: Embedding(values=(1.0,)) for k in corpus.tools}
    caps = vocabulary(corpus.tools, vectors, options)
    rows, (family,) = group_requests(corpus, caps, options)
    assert len(caps) == 1
    assert {r.capabilities for r in rows} == {(caps[0].capability_id,)}
    assert family.description.aliases == {caps[0].capability_id: ("find", "lookup")}
    assert family.description.state == ("order_id", "order_number")
    assert {key for r in rows for key in r.definitions} == set(corpus.tools)


def test_tool_strategy_switches_between_chain_and_pairwise_membership() -> None:
    """Changing only the tool method can split a transitive path of aliases."""
    vectors = {
        k: Embedding(values=(math.cos(t), math.sin(t)))
        for k, t in zip("abc", (0, 0.3, 0.6), strict=True)
    }
    tools = {
        key: ToolSchema(name=key, description="Read a record.", input_schema={}) for key in vectors
    }
    density = AnalysisPolicy(tool_similarity=0.95)
    pairwise = AnalysisPolicy(tool_similarity=0.95, tool_clustering="complete_link")
    assert [c.members for c in vocabulary(tools, vectors, density)] == [("a", "b", "c")]
    assert [c.members for c in vocabulary(tools, vectors, pairwise)] == [("a", "b"), ("c",)]


@pytest.mark.parametrize("method", ["dbscan", "complete_link"])
def test_equal_masks_preserve_conflicting_original_names(method: ClusteringMethod) -> None:
    """Two identical bitsets can require different contracts for the same local name."""
    traces = [
        _normalize(
            {
                "id": str(i),
                "messages": [{"role": "user", "content": f"Order {i}"}],
                "tools": [
                    {"name": "shared", "description": action, "input_schema": {}},
                    tool(other),
                ],
            }
        )
        for i, (action, other) in enumerate((("Read", "write"), ("Write", "read")))
    ]
    corpus = Corpus(prepare_evidence([_source("orders", *traces)]))
    vectors = {
        key: Embedding(
            values=(1.0, 0.0) if t.description == "Read" or t.name == "read" else (0.0, 1.0)
        )
        for key, t in corpus.tools.items()
    }
    policy = AnalysisPolicy(
        state_enabled=False, family_clustering=method, min_family_size=1, min_observations=0
    )
    caps = vocabulary(corpus.tools, vectors, policy)
    rows, families = group_requests(corpus, caps, policy)
    assert len(caps) == 2 and rows[0].capabilities == rows[1].capabilities
    assert len(families) == 2 and rows[0].family_id != rows[1].family_id


@pytest.mark.parametrize("method", ["dbscan", "complete_link"])
def test_exact_state_is_an_independent_constraint(method: ClusteringMethod) -> None:
    """Preserve tool similarity inside strict partitions and never merge missing masks."""
    traces = [
        _normalize(
            {
                "id": str(i),
                "messages": [{"role": "user", "content": f"Task {i}"}],
                "tools": [tool(name)],
            }
        )
        for i, name in enumerate(["lookup", "lookup", "lookup", "write", "write", "lookup"])
    ]
    corpus = Corpus(prepare_evidence([_source("state", *traces)]))
    strict = AnalysisPolicy(
        state_enabled=True,
        decision_model="clef",
        strict_state=True,
        family_clustering=method,
        family_similarity=0.3,
        min_family_size=1,
        min_observations=0,
    )
    caps = vocabulary(
        corpus.tools,
        {
            key: Embedding(values=(1.0, 0.0) if item.name == "lookup" else (0.0, 1.0))
            for key, item in corpus.tools.items()
        },
        strict,
    )
    states = {
        rid: decision(
            state_vocabulary(depth=1),
            "f" * 64,
            {k: float(k == tag) for k in state_vocabulary(depth=1).questions},
            0.5,
        )
        for rid, tag in zip(
            corpus.requests, ["CONTENT", "CONTENT", "TIME", "CONTENT", None], strict=False
        )
    }
    rows, families = group_requests(
        corpus, caps, strict, states=states, bank=state_vocabulary(depth=1)
    )
    assert len(families) == 3
    assert rows[0].family_id == rows[1].family_id
    assert rows[0].family_id != rows[2].family_id
    assert rows[0].family_id != rows[3].family_id
    assert [row.disposition for row in rows[4:]] == ["insufficient_state"] * 2
    exact_only = strict.model_copy(
        update={"strict_state": False, "state_weight": 1.0, "family_similarity": 1.0}
    )
    rows, families = group_requests(
        corpus, caps, exact_only, states=states, bank=state_vocabulary(depth=1)
    )
    assert len(families) == 2 and rows[0].family_id == rows[3].family_id
    raw = strict.model_copy(update={"strict_state": False})
    rows, _ = group_requests(corpus, caps, raw, states=states, bank=state_vocabulary(depth=1))
    assert rows[0].family_id == rows[2].family_id
