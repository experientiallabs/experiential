"""Exercise validated proposals and review of semantic duplicates across error scopes."""

from __future__ import annotations

from threading import Barrier

import pytest

from exp.build.analyze.tagging.authoring import (
    AuthorBatch,
    EquivalentGroups,
    Proposals,
    author_batches,
    propose_questions,
    select_errors,
)
from exp.build.analyze.tagging.contracts import (
    Candidate,
    CandidateScore,
    Question,
    Ratings,
)
from exp.build.analyze.tagging.service_test import GoldModels, request_views
from exp.common.core.artifacts import ContractModel, JsonObject


def test_author_pass_keeps_every_request_and_respects_output_cap() -> None:
    """Partition by both budgets and deterministically collapse repeated proposals."""
    model = GoldModels(context=8192, output=1024)
    views = request_views(60)
    batches = author_batches(views, "environment", None, (), 17, model)
    assert len(batches) > 1
    seen = []
    total = 0
    for batch in batches:
        examples = batch.payload["examples"]
        assert isinstance(examples, list)
        for example in examples:
            assert isinstance(example, dict)
            seen.append(example["request_id"])
        limit = batch.payload["limit"]
        assert isinstance(limit, int)
        total += limit
    assert total <= 17
    assert tuple(seen) == tuple(v.unit_id for v in views)
    generated = propose_questions(model, batches, purpose="environment", family_id=None)
    assert len(generated) == 1
    assert generated[0].question.level == "request"
    assert not generated[0].ratings
    assert len(model.prompts) == len(batches)


def test_authoring_batches_run_concurrently_in_stable_order() -> None:
    """Start independent author requests together while retaining proposal order."""
    barrier = Barrier(4)

    class ConcurrentAuthor(GoldModels):
        """Return one distinct response from each concurrently started batch."""

        def chat[T: ContractModel](
            self,
            role: str,
            instructions: str,
            payload: JsonObject,
            response: type[T],
            *,
            max_tokens: int = 4096,
        ) -> T:
            """Wait for the other batch calls before returning its proposal."""
            assert role == "discovery.author"
            barrier.wait(timeout=5)
            index = payload["index"]
            assert isinstance(index, int)
            return response.model_validate(
                {
                    "questions": [
                        {"text": f"Can this environment serve task {index}?", "level": "request"}
                    ]
                },
                context=payload,
            )

    batches = tuple(
        AuthorBatch(
            instructions="Author an environment feature.",
            payload={
                "purpose": "environment",
                "family_id": None,
                "existing_questions": [],
                "limit": 1,
                "index": i,
            },
            max_tokens=256,
        )
        for i in range(4)
    )
    results = propose_questions(ConcurrentAuthor(), batches, purpose="environment", family_id=None)
    assert [item.question.text for item in results] == [
        f"Can this environment serve task {i}?" for i in range(4)
    ]


def test_author_shortfall_and_oversized_essential_evidence() -> None:
    """A large tool contract cannot be lost to make an author example fit."""
    (small,) = request_views(1)
    with pytest.raises(ValueError, match="author context"):
        author_batches((small,), "error", None, (), 1, GoldModels(context=300))
    view = small.model_copy(update={"state": {"tools": ["Lookup an order. " * 2000]}})
    with pytest.raises(ValueError, match="context"):
        author_batches((view,), "environment", None, (), 1, GoldModels(context=4096))


def test_response_validation_is_scoped_to_the_submitted_request() -> None:
    """Flag count overruns, malformed propositions and unknown IDs to the repair caller."""
    q = {"text": "Can I return an order?", "level": "request"}
    with pytest.raises(ValueError, match="limit"):
        Proposals.model_validate(
            {"questions": [q, q]}, context={"limit": 1, "purpose": "environment"}
        )
    with pytest.raises(ValueError, match="ratings"):
        Proposals.model_validate({"questions": [q]}, context={"limit": 2, "purpose": "error"})
    with pytest.raises(ValueError, match="question mark"):
        Proposals.model_validate({"questions": [{**q, "text": "Maybe"}]})
    with pytest.raises(ValueError, match="authoring allowance"):
        Proposals.model_validate({"questions": [{**q, "text": "é" * 256 + "?"}]})
    with pytest.raises(ValueError, match="IDs"):
        EquivalentGroups.model_validate(
            {"groups": [["a", "b"]]}, context={"candidates": [{"id": "a"}], "retained": []}
        )
    for groups in [[["a", "b"], ["b", "c"]], [["k"]], [["z", "z"]]]:
        with pytest.raises(ValueError, match="distinct"):
            EquivalentGroups.model_validate({"groups": groups})


class _ErrorReviewer(GoldModels):
    """An error reviewer that recognizes two paraphrases in different comparison scopes."""

    def chat[T: ContractModel](
        self,
        role: str,
        instructions: str,
        payload: JsonObject,
        response: type[T],
        *,
        max_tokens: int = 4096,
    ) -> T:
        """Offer the lower-ranking duplicate first to exercise caller-controlled selection."""
        assert "family-specific" in instructions and "equivalence" in instructions
        return response.model_validate(
            {"groups": [["duplicate", "double"], ["same", "shared"]]}, context=payload
        )


def test_semantic_dedup_keeps_specific_cases_and_higher_ranked_questions() -> None:
    """No pilot hits are required to distinguish errors on semantically unrelated actions."""
    shared = Question(
        id="shared",
        purpose="error",
        level="request",
        text="Did the actor change an incorrect record?",
    )

    def candidate(key: str, text: str, rating: float) -> CandidateScore:
        """Present a possible mistake to the reviewer without an observed positive."""
        question = Question(id=key, text=text, purpose="error", level="request", family_id="family")
        return CandidateScore(
            candidate=Candidate(
                question=question,
                ratings=Ratings(severity=rating, plausibility=rating, training_value=rating),
            ),
            random=None,
            diversity=None,
            pilot_evidence=0,
            llm_assessment=rating,
            score=0.5 * rating,
            reason="kept",
        )

    candidates = [
        candidate("duplicate", "Did it issue a duplicate refund?", 0.6),
        candidate("double", "Did it refund the same purchase twice?", 0.95),
        candidate("same", "Did the actor modify the wrong record?", 0.8),
        candidate("specific", "Did the actor refund the wrong account?", 0.9),
        candidate("unverified", "Did it skip identity checks?", 0.3),
    ]
    selected = select_errors(candidates, _ErrorReviewer(), cap=2, retained=[shared])
    assert [s.reason for s in selected] == ["equivalent", "kept", "equivalent", "kept", "limit"]
    assert selected[0].redundant_with == "double"
    assert selected[2].redundant_with == "shared"
