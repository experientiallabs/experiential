"""Exercise scope-specific scoring and the public probability model seam."""

from threading import Barrier

import pytest

from exp.build.analyze.base import EvidenceView, Views
from exp.build.analyze.tagging.contracts import Question
from exp.build.analyze.tagging.scoring import (
    aligned_vectors,
    question_batches,
    request_scores,
    score_views,
)
from exp.build.analyze.tagging.service_test import GoldModels, request_views
from exp.common.core.artifacts import JsonObject, sha256_json


def _units() -> Views:
    """Use two requests in one conversation, with two calls attached to the first."""
    req = EvidenceView(
        level="request",
        unit_id="r",
        request_id="r",
        conversation_id="c",
        group_id="g",
        state={"p": 0.3},
    )
    return (
        req.model_copy(update={"level": "conversation", "unit_id": "c", "state": {"p": 0.1}}),
        req,
        req.model_copy(update={"level": "call", "unit_id": "c1", "state": {"p": 0.4}}),
        req.model_copy(update={"level": "call", "unit_id": "c2", "state": {"p": 0.8}}),
        req.model_copy(update={"unit_id": "r2", "request_id": "r2", "state": {"p": 0.9}}),
    )


class _ProbabilityModels(GoldModels):
    """Score questions by their test evidence and reverse response key order."""

    def decide(self, role: str, state: JsonObject, questions: dict[str, str]) -> dict[str, float]:
        """Arbitrary response order cannot affect column order."""
        self.calls[role] += 1
        p = state["p"]
        assert isinstance(p, float)
        return {q: p if q != "other" else 0.88 for q in reversed(questions)}


def test_level_scoring_and_request_maximum() -> None:
    """Shared setups score once and child calls cannot alter environment width."""
    views = _units()
    model = _ProbabilityModels()
    questions = (
        Question(id="a", purpose="environment", text="Can we read?", level="request"),
        Question(id="b", purpose="environment", text="Can we book?", level="conversation"),
        Question(id="other", purpose="environment", text="Can we cancel?", level="request"),
        Question(id="err", purpose="error", text="Was this invalid?", level="call"),
    )
    rows = score_views(views, questions, model, role="study")
    assert model.calls["study"] == 5
    vectors = aligned_vectors(views, rows, environment=True)
    assert vectors["r"] == (0.1, 0.3, 0.88) and vectors["r2"] == (0.1, 0.9, 0.88)
    assert vectors["c1"] == (0.4,) and vectors["c2"] == (0.8,)
    projected = request_scores(views, rows)
    assert projected["err"] == {"r": 0.8}
    assert projected["b"] == {"r": 0.1, "r2": 0.1}
    assert request_scores(views, rows[::-1]) == projected
    assert rows[0].evidence_sha256 == sha256_json(views[0].state)
    with pytest.raises(ValueError, match="complete embedding"):
        aligned_vectors(views, rows[:-1], environment=True)


def test_compaction_and_batch_bounds() -> None:
    """Large evidence receives an explicit derived digest and never overwrites its source."""
    model = GoldModels(context=4096)
    question = Question(
        id="a", purpose="environment", text="Can it modify billing?", level="request"
    )
    (view,) = request_views(1)
    content = "Line item unavailable. " * 2000
    large = view.model_copy(update={"state": {"content": content}})
    (row,) = score_views((large,), [question], model, role="tagging.environment")
    sent = model.decisions[0][1]
    assert sent["omissions"] and row.evidence_sha256 == sha256_json(sent)
    assert large.state["content"] == content
    with pytest.raises(ValueError, match="too large"):
        question_batches([question], 550)
    with pytest.raises(ValueError, match="Duplicate"):
        score_views((view,), [question, question], model, role="tagging.environment")


def test_large_decision_batch_keeps_provider_context_headroom() -> None:
    """Split proposed questions before a large state reaches the provider's input limit."""
    questions = [
        Question(id=f"q-{i}", purpose="environment", level="request", text=f"Can it read {i}?")
        for i in range(32)
    ]
    batches, room = question_batches(questions, 131072)
    assert [len(batch) for batch in batches] == [16, 16]
    assert room < 105000


def test_scoring_preserves_a_large_but_token_efficient_state() -> None:
    """Send the exact evidence when it fits after reserving the question and framing."""
    model = GoldModels(context=4096)
    question = Question(id="a", purpose="environment", text="Can it ship?", level="request")
    (view,) = request_views(1)
    state: JsonObject = {"content": "x" * 9000}
    (row,) = score_views(
        (view.model_copy(update={"state": state}),), [question], model, role="tagging.environment"
    )
    assert model.decisions[0][1] == state
    assert row.evidence_sha256 == sha256_json(state)


def test_independent_scoring_calls_overlap_without_reordering_rows() -> None:
    """Every state can be scored concurrently while output follows the input order."""
    barrier = Barrier(4)

    class ConcurrentDecisions(GoldModels):
        """Require four independent decisions to start together."""

        def decide(
            self, role: str, state: JsonObject, questions: dict[str, str]
        ) -> dict[str, float]:
            """Wait for every worker, then return a state-specific score."""
            barrier.wait(timeout=5)
            value = state["p"]
            assert isinstance(value, float)
            return {key: value for key in questions}

    views = tuple(
        _units()[1].model_copy(
            update={"unit_id": f"r{i}", "request_id": f"r{i}", "state": {"p": i / 10.0}}
        )
        for i in range(4)
    )
    question = Question(id="parallel", purpose="environment", level="request", text="Can it ship?")
    rows = score_views(views, (question,), ConcurrentDecisions(), role="tagging.environment")
    assert [row.request_id for row in rows] == [f"r{i}" for i in range(4)]
    assert [row.values for row in rows] == [(i / 10.0,) for i in range(4)]


class _Missing(GoldModels):
    """Simulate the directly detectable missing-column failure."""

    def decide(self, role: str, state: JsonObject, questions: dict[str, str]) -> dict[str, float]:
        """Omit a column to reproduce an invalid result."""
        return {}


def test_no_substitute_for_a_missing_answer() -> None:
    """An abstention or failed call never becomes a negative decision."""
    question = Question(id="a", purpose="environment", text="Can it read?", level="request")
    with pytest.raises(ValueError, match="request-0"):
        score_views(request_views(1), [question], _Missing(), role="tagging.environment")
