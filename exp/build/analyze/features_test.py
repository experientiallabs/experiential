"""Test signed inventory features through the family grouping interface."""

import pytest

from exp.build.analyze.clusterers.interfaces import ClusteringMethod
from exp.build.analyze.clustering import group_requests, vocabulary
from exp.build.analyze.contracts import AnalysisPolicy, StateDecision
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.state.encoding import decision
from exp.build.analyze.state.pipeline import assess
from exp.build.analyze.state.vocabulary import vocabulary as state_vocabulary
from exp.build.analyze.tests.support import tool
from exp.build.prepare.evidence import prepare_evidence
from exp.build.prepare.evidence_test import _normalize, _source
from exp.common.core.artifacts import JsonObject, sha256_json
from exp.common.models import Embedding


@pytest.mark.parametrize("method", ["dbscan", "complete_link"])
def test_signed_profiles_preserve_conflicts_through_unknowns(method: ClusteringMethod) -> None:
    """The same tool and positive masks can still differ in explicitly negative evidence."""
    traces = [
        _normalize(
            {
                "id": str(i),
                "messages": [{"role": "user", "content": f"Task {i}"}],
                "tools": [tool()],
            }
        )
        for i in range(4)
    ]
    corpus = Corpus(prepare_evidence([_source("state", *traces)]))
    band = (0.4, 0.6)
    policy = AnalysisPolicy(
        state_enabled=True,
        decision_model="clef",
        state_ambiguity=band,
        state_weight=0,
        max_state_contradictions=1,
        family_clustering=method,
        min_family_size=1,
        min_observations=0,
    )
    caps = vocabulary(corpus.tools, {key: Embedding(values=(1.0,)) for key in corpus.tools}, policy)
    states = {
        rid: decision(
            state_vocabulary(depth=1),
            "f" * 64,
            {
                **dict.fromkeys(state_vocabulary(depth=1).questions, 0.5),
                "CONTENT": 1.0,
                "TIME": score,
                "LINK": score,
            },
            0.5,
            ambiguity=band,
        )
        for rid, score in zip(corpus.requests, [0.5, 0.5, 0.1, 0.9], strict=True)
    }
    rows, families = group_requests(
        corpus, caps, policy, states=states, bank=state_vocabulary(depth=1)
    )
    assert len(families) == 2
    assert rows[0].family_id == rows[1].family_id
    assert rows[2].family_id != rows[3].family_id

    relaxed = policy.model_copy(update={"max_state_contradictions": 2})
    _, joined = group_requests(corpus, caps, relaxed, states=states, bank=state_vocabulary(depth=1))
    assert len(joined) == 1
    assert set(joined[0].members) == set(corpus.requests)


@pytest.mark.parametrize("method", ["dbscan", "complete_link"])
def test_mechanics_never_split_families_or_consume_contradictions(method: ClusteringMethod) -> None:
    """Separate opposing components while ignoring opposing mechanics and unasked questions."""
    traces = [
        _normalize(
            {
                "id": str(i),
                "messages": [{"role": "user", "content": f"Task {i}"}],
                "tools": [tool()],
            }
        )
        for i in range(3)
    ]
    corpus = Corpus(prepare_evidence([_source("state", *traces)]))
    policy = AnalysisPolicy(
        state_enabled=True,
        family_clustering=method,
        family_similarity=1,
        min_family_size=1,
        min_observations=0,
    )
    caps = vocabulary(corpus.tools, {key: Embedding(values=(1.0,)) for key in corpus.tools}, policy)
    bank = state_vocabulary(route_threshold=0.8)

    def profile(
        options: AnalysisPolicy, field: float, row: float, atomicity: float
    ) -> StateDecision:
        """Route through one level of decisions for each actual parent."""
        values = {"FIELD": field, "ITEM": row, "RETURN": atomicity}

        def resolve(
            key: str, data: JsonObject, questions: dict[str, str], pending: bool
        ) -> dict[str, float]:
            """Leave other components confidently absent."""
            return {k: values.get(k, 0.0) for k in questions}

        state = assess(bank, options, sha256_json(values), {}, resolve)
        assert state
        return state

    for selected in (
        policy,
        policy.model_copy(update={"strict_state": True}),
        policy.model_copy(update={"state_weight": 1.0}),
        policy.model_copy(
            update={"state_ambiguity": (0.4, 0.6), "state_weight": 0, "max_state_contradictions": 0}
        ),
    ):
        a, b, c = corpus.requests
        states = {
            a: profile(selected, 1, 1, 1),
            b: profile(selected, 1, 1, 0),
            c: profile(selected, 1, 0, 0),
        }
        rows, groups = group_requests(corpus, caps, selected, states=states, bank=bank)
        assert len(groups) == 2 and rows[0].family_id == rows[1].family_id != rows[2].family_id
        if not selected.strict_state:
            states[c] = profile(selected, 0.7, 0, 0)
            assert "ITEM" not in states[c].probabilities
            _, compatible = group_requests(corpus, caps, selected, states=states, bank=bank)
            assert len(compatible) == 1
