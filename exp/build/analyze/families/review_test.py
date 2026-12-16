"""Review seeded cluster proposals and verify bounded membership revisions."""

from __future__ import annotations

from collections import Counter
from typing import Literal

import pytest
from pydantic import JsonValue

from exp.build.analyze.base import EvidenceView, Views, estimate_tokens
from exp.build.analyze.families.clustering import cluster_features
from exp.build.analyze.families.contracts import (
    BernoulliSpec,
    ClusteringResult,
    FamilyReview,
    FeatureMatrix,
    FeatureRow,
    ReviewConfig,
)
from exp.build.analyze.families.review import estimate_review, review_families, verify_review_views
from exp.common.core.artifacts import ContractModel, JsonObject, canonical_json_bytes


def _description(state: str) -> JsonObject:
    """Produce one tool and state description for the scripted reviewer."""
    return {
        "description": "Look up and change orders.",
        "tools": ["lookup", "save"],
        "state": [state],
    }


def _example(count: int, *, groups: int = 1, size: int = 20) -> tuple[Views, ClusteringResult]:
    """Compute real cluster assignments from request-level observations."""
    views = tuple(
        EvidenceView(
            level="request",
            request_id=f"r{i}",
            unit_id=f"r{i}",
            group_id=f"g{i}",
            conversation_id=f"c{i}",
            state={
                "content": "x" * size,
                "tools": [{"name": "lookup"}],
                "calls": [{"result": {"quantity": i}}],
            },
            features=(f"key-{i % 3}",),
        )
        for i in range(count)
    )
    matrix = FeatureMatrix(
        level="request",
        columns=tuple(f"question-{i}" for i in range(16)),
        rows=tuple(
            FeatureRow(
                unit_id=v.unit_id,
                group_id=v.group_id,
                values=tuple(0.95 if j % groups == i % groups else 0.05 for j in range(16)),
            )
            for i, v in enumerate(views)
        ),
    )
    result = cluster_features(matrix, BernoulliSpec(max_clusters=groups, seeds=2))
    assert result.count == groups
    return views, result


class _Reviewer:
    """Check the prompt budgets and validate all scripted outputs using live payloads."""

    def __init__(
        self,
        operation: Literal[
            "accept", "merge", "split", "reject", "missing", "reject-all"
        ] = "accept",
        *,
        context: int = 60000,
        exclusions: bool = False,
    ) -> None:
        """Configure one deterministic family review."""
        self.operation = operation
        self.exclusions = exclusions
        self.context = context
        self.payloads: list[JsonObject] = []
        self.operations: Counter[str] = Counter()

    def context_tokens(self, role: str) -> int:
        """Return the controlled context capacity."""
        assert role == "review"
        return self.context

    def output_tokens(self, role: str) -> int:
        """Use a standard output budget."""
        assert role == "review"
        return 4096

    def decide(self, role: str, state: JsonObject, questions: dict[str, str]) -> dict[str, float]:
        """Family review must never invoke a decision model."""
        raise AssertionError("unexpected decision call")

    def chat[T: ContractModel](
        self,
        role: str,
        instructions: str,
        payload: JsonObject,
        response: type[T],
        *,
        max_tokens: int = 4096,
    ) -> T:
        """Answer only the submitted requests and enforce the context budget."""
        assert role == "review"
        assert estimate_tokens(instructions) + estimate_tokens(payload) + max_tokens <= self.context
        self.payloads.append(payload)
        operation = str(payload["operation"])
        self.operations[operation] += 1
        if operation in ("draft", "combine"):
            assert "clusters" not in payload
            if operation == "combine":
                assert isinstance(payload["partials"], list) and len(payload["partials"]) >= 2
            result = _description("purchases")
        elif operation == "reconcile":
            result = self._changes(payload)
        else:
            assert operation in ("review", "recheck")
            records = payload["requests"]
            assert isinstance(records, list)
            verdicts: list[JsonValue] = []
            for record in records:
                assert isinstance(record, dict)
                state = record["state"]
                assert isinstance(state, dict) and state["tools"] == [{"name": "lookup"}]
                rid = str(record["request_id"])
                verdict = "accept"
                if self.operation == "reject-all":
                    verdict = "reject"
                elif self.exclusions and operation == "review" and rid in ("r1", "r2"):
                    verdict = "reject" if rid == "r1" else "uncertain"
                decision: JsonObject = {
                    "request_id": rid,
                    "verdict": verdict,
                    "reason": "Order state.",
                }
                if self.operation == "split" and operation == "recheck":
                    decision["proposal_index"] = int(rid[1:]) % 2
                verdicts.append(decision)
            if self.operation == "missing":
                verdicts.pop()
            result = {"verdicts": verdicts}
        return response.model_validate(result, context=payload)

    def _changes(self, payload: JsonObject) -> JsonObject:
        """Produce a single bounded transformation using only known cluster identities."""
        clusters = payload["clusters"]
        assert isinstance(clusters, list)
        ids = [c["cluster_id"] for c in clusters if isinstance(c, dict)]
        assert len(ids) == len(clusters)
        if self.operation not in ("split", "merge", "reject"):
            return {"changes": []}
        proposals: list[JsonValue] = []
        if self.operation == "merge":
            proposals.append(_description("customer information"))
        elif self.operation == "split":
            proposals.extend([_description("shipments"), _description("returns")])
        return {
            "changes": [
                {
                    "cluster_ids": ids if self.operation == "merge" else ids[:1],
                    "reason": "Updated tool and state evidence.",
                    "kind": self.operation,
                    "proposals": proposals,
                }
            ]
        }


def test_every_member_including_sample_receives_a_verdict() -> None:
    """Review 33 rows in bounded batches and retain each reason and exclusion."""
    views, result = _example(33)
    model = _Reviewer(exclusions=True)
    config = ReviewConfig()
    report = review_families(views, result, model, config, seed=6)
    assert [len(b.views) for b in report.batches] == [16, 16, 1]
    assert len(report.drafts[0].sample) == 32
    assert len(report.decisions) == 33 and len(report.families[0].members) == 31
    assert model.operations == {"draft": 1, "review": 3, "reconcile": 1}
    assert {v.verdict for v in report.unassigned} == {"reject", "uncertain"}
    assert set(report.families[0].members) == set(result.assignments) - {"r1", "r2"}
    assert not report.families[0].singleton
    assert report == FamilyReview.model_validate_json(canonical_json_bytes(report))
    assert report == review_families(
        tuple(reversed(views)), result, _Reviewer(exclusions=True), config, seed=6
    )
    assert estimate_review(views, config, max_clusters=1)["review"] >= len(model.payloads)


def test_split_rechecks_only_accepted_requests_and_preserves_predictions() -> None:
    """Each accepted request resolves to one target and no recursive split can occur."""
    views, result = _example(8)
    model = _Reviewer("split", exclusions=True)
    report = review_families(views, result, model, ReviewConfig())
    assert len(report.drafts[0].sample) == 8
    assert len(report.families) == 2 and len(report.decisions) == 8
    assert model.operations["reconcile"] == model.operations["recheck"] == 1
    assert {r.request_id for b in report.rechecks for r in b.views} == set(result.assignments) - {
        "r1",
        "r2",
    }
    assert {v.request_id for v in report.unassigned} == {"r1", "r2"}
    assert len(set(result.assignments.values())) == 1
    assert all(len(f.members) == 3 for f in report.families)
    raw = report.model_dump()
    raw["rechecks"] = []
    with pytest.raises(ValueError, match="recheck"):
        FamilyReview.model_validate(raw)


def test_merge_rechecks_affected_accepted_members() -> None:
    """Merging two clusters rechecks all acceptances against the single revised proposal."""
    views, result = _example(16, groups=2)
    model = _Reviewer("merge", exclusions=True)
    report = review_families(views, result, model, ReviewConfig())
    assert report.families[0].members == tuple(sorted(set(result.assignments) - {"r1", "r2"}))
    assert len(report.families[0].cluster_ids) == 2
    assert model.operations["recheck"] == 1
    assert {c for b in report.rechecks for c in b.cluster_ids} == set(result.assignments.values())


def test_cluster_rejection_moves_members_out_of_grounding() -> None:
    """Reject a whole cluster while preserving the rest without new memberships."""
    views, result = _example(18, groups=3)
    model = _Reviewer("reject")
    report = review_families(views, result, model, ReviewConfig())
    assert len(report.families) == 2
    assert len(report.unassigned) == 6
    assert not report.rechecks


def test_repeated_evidence_and_unsupported_reports_fail_closed() -> None:
    """Never certify an incomplete review or a result with no approved families."""
    views, result = _example(2)
    config = ReviewConfig()
    with pytest.raises(ValueError, match="verdict"):
        review_families(views, result, _Reviewer("missing"), config)
    with pytest.raises(ValueError, match="No approved"):
        review_families(views, result, _Reviewer("reject-all"), config)
    model = _Reviewer()
    for invalid in (views[:1], views + views[:1]):
        with pytest.raises(ValueError, match="request"):
            review_families(invalid, result, model, config)
    assert not model.payloads


def test_immutable_evidence_and_singleton_flag_are_checked() -> None:
    """A singleton has explicit support and keeps its source identity after transfer."""
    views, result = _example(1)
    report = review_families(views, result, _Reviewer(), ReviewConfig())
    assert report.families[0].singleton
    raw = report.model_dump()
    raw["families"][0]["singleton"] = False
    with pytest.raises(ValueError, match="singleton"):
        FamilyReview.model_validate(raw)
    raw = report.model_dump()
    raw["families"][0]["revision"] = "a" * 64
    with pytest.raises(ValueError, match="membership"):
        FamilyReview.model_validate(raw)
    varied = (views[0].model_copy(update={"state": {"content": "other"}}),)
    with pytest.raises(ValueError, match="source evidence"):
        report.verify(varied, result)


def test_context_bound_batches_reconcile_all_drafts_and_preserve_source() -> None:
    """Large views are batched, a single oversized one is compacted and hashes are retained."""
    views, result = _example(12, size=2400)
    large = views[0].model_copy(update={"state": {**views[0].state, "content": "z" * 15000}})
    mixed = (large, *views[1:])
    model = _Reviewer(context=8192)
    config = ReviewConfig()
    report = review_families(mixed, result, model, config)
    assert model.operations["combine"] >= 1 and len(report.batches) > 1
    assert len(report.drafts[0].sample) == 12
    rendered = {}
    for payload in model.payloads:
        if payload["operation"] != "review":
            continue
        requests = payload["requests"]
        assert isinstance(requests, list)
        for entry in requests:
            assert isinstance(entry, dict)
            rendered[str(entry["request_id"])] = entry["state"]
    assert len(rendered) == 12
    for batch in report.batches:
        for ref in batch.views:
            assert ref.state_bytes == len(canonical_json_bytes(rendered[ref.request_id]))
    omitted = [v for b in report.batches for v in b.views if v.omissions]
    assert len(omitted) == 1 and omitted[0].request_id == "r0"
    verify_review_views(report, mixed)
    altered = report.model_dump()
    altered["batches"][0]["views"][0]["omissions"] = []
    with pytest.raises(ValueError, match="omissions"):
        verify_review_views(FamilyReview.model_validate(altered), mixed)
    assert len(str(mixed[0].state["content"])) == 15000
    assert estimate_review(mixed, config, max_clusters=1)["review"] >= len(model.payloads)


def test_essential_structure_must_fit_before_any_call() -> None:
    """Do not drop tool contracts for a model with a smaller input budget."""
    views, result = _example(1)
    unsupported = views[0].model_copy(update={"state": {"tools": [{"description": "q" * 20000}]}})
    model = _Reviewer(context=8192)
    with pytest.raises(ValueError, match="larger context"):
        review_families((unsupported,), result, model, ReviewConfig())
    assert not model.payloads
