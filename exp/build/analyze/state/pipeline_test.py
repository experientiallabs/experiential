"""Exercise conditional state dispatch, estimates and saved batch identities."""

from collections.abc import Mapping
from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analysis, load_analyzed_corpus
from exp.build.analyze.bundle import restore_analyze_bundle, write_analyze_bundle
from exp.build.analyze.contracts import AnalysisPolicy, StateDecision
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.regroup import SavedFeatures
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.state.encoding import summarize
from exp.build.analyze.state.pipeline import assess, coverage, receipts
from exp.build.analyze.state.vocabulary import vocabulary
from exp.build.analyze.tests.support import KEY_ENV, FixtureGateway, prepared_project, state_input
from exp.build.analyze.verify import verify_analysis
from exp.build.prepare.service import load_prepared_evidence
from exp.common.core.artifacts import JsonObject, sha256_json
from exp.common.project import ProjectStore
from exp.runtime.transport.contracts import JsonHttpResponse


def test_branch_routing_is_inclusive_and_distinct_from_grouping() -> None:
    """Either parent can open a question once, including an uncertain parent at the cutoff."""
    bank = vocabulary(route_threshold=0.5)
    policy = AnalysisPolicy(state_enabled=True, state_ambiguity=(0.4, 0.6))

    def run(values: dict[str, float]) -> StateDecision:
        """Answer only questions on the path activated by the supplied scores."""
        data: JsonObject = {"task": "Edit a note.", "case": sha256_json(values)}
        key = sha256_json([sha256_json(bank.level_questions(1)), data])
        calls = []

        def resolve(
            digest: str, packet: JsonObject, questions: dict[str, str], pending: bool
        ) -> dict[str, float]:
            """Check the precise packet and question identity on every level."""
            assert not pending and packet == data
            assert digest == sha256_json([sha256_json(questions), packet])
            calls.append((digest, set(questions)))
            return {k: values.get(k, 0.1) for k in questions}

        state = assess(bank, policy, key, data, resolve)
        assert state and len(calls) == len(state.followups) + 1
        assert {digest: set(scores) for digest, scores in receipts(state)} == dict(calls)
        return state

    absent = run({"CONTENT": 0.49})
    assert not absent.followups and "NOTE" not in absent.probabilities
    for parents in ({"CONTENT": 0.5}, {"LINK": 0.8}, {"CONTENT": 0.7, "LINK": 0.9}):
        child = run(parents)
        assert len(child.followups) == 1
        assert child.followups[0].component_ids.count("NOTE") == 1
    deep = run({"CONTENT": 0.5, "NOTE": 0.5, "EDIT_NOTE": 0.9})
    assert deep.tags == ("EDIT_NOTE",) and len(deep.followups) == 2
    rows = summarize(bank, [absent, child, deep, None])
    assert rows.scored == 3 and rows.requests == 4
    by_id = {r.component_id: r for r in rows.components}
    work = by_id["NOTE"]
    assert (work.positive, work.negative, work.unknown, work.skipped) == (0, 1, 1, 1)
    assert work.mean_probability == pytest.approx(0.3)
    assert by_id["ITEM"].mean_probability is None and by_id["ITEM"].skipped == 3
    seen = coverage(bank, [absent, deep, deep])
    assert [(r.requests, r.batches) for r in seen] == [(3, 2), (2, 1), (2, 1)]


def test_preview_limits_pending_descendants_to_reachable_questions() -> None:
    """A cached broad score constrains both the next batch and its speculative children."""
    bank = vocabulary()
    calls = []

    def price(
        digest: str, packet: JsonObject, questions: dict[str, str], pending: bool
    ) -> dict[str, float] | None:
        """Only the first batch has a receipt."""
        calls.append((tuple(questions), pending))
        if "TIME" in questions:
            return {key: float(key == "TIME") for key in questions}
        return None

    assert assess(bank, AnalysisPolicy(state_enabled=True), "f" * 64, {}, price) is None
    assert calls == [
        (tuple(bank.level_questions(1)), False),
        (("DUE",), False),
        (("LATE",), True),
    ]


class _Gateway(FixtureGateway):
    """Route both orders into records and only the first into write semantics."""

    def post(
        self, url: str, *, headers: Mapping[str, str], payload: JsonObject, timeout_seconds: float
    ) -> JsonHttpResponse:
        """Check the conditional wire batches using one decision alias."""
        if not url.endswith("/systemone"):
            return super().post(
                url, headers=headers, payload=payload, timeout_seconds=timeout_seconds
            )
        packet = payload["state"]
        questions = payload["questions"]
        assert isinstance(packet, dict) and isinstance(questions, dict)
        assert payload["model"] == "clef"
        if "FIELD" in questions:
            assert len(questions) == 5
            self.history.append("broad")
        elif "ITEM" in questions:
            assert set(questions) == {"ITEM", "CATALOG", "MEMBER"}
            self.history.append("record")
        else:
            assert set(questions) == {"CHECKOUT", "RETURN", "AVAILABILITY"}
            self.history.append("mechanics")
        positive = {"FIELD"} if "previous_user_context" in packet else {"FIELD", "ITEM", "RETURN"}
        answers: JsonObject = {
            key: {"type": "noul", "noul": 0.9 if key in positive else 0.1} for key in questions
        }
        return JsonHttpResponse(
            status_code=200,
            body={
                "model": "clef",
                "answers": answers,
                "usage": {"input_tokens": 100, "output_tokens": 2},
            },
        )


def test_depth_reuses_only_reached_batches_and_preserves_them_on_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deepen an analysis incrementally, then rescore a restored artifact offline."""
    store, upstream = prepared_project(tmp_path)
    gateway = _Gateway()
    full = state_input().model_copy(update={"state_depth": 3, "family_similarity": 0.6})
    preview = plan_analyze(store, upstream, full)
    assert {r.role: r.calls for r in preview.estimates} == {"tools.embed": 2, "state.decide": 6}
    assert (preview.state_depth, preview.state_route_threshold) == (3, 0.5)
    monkeypatch.setenv(KEY_ENV, "fixture")
    for depth, expected in ((1, 2), (2, 2), (3, 1)):
        config = full.model_copy(update={"state_depth": depth})
        plan = plan_analyze(store, upstream, config)
        assert sum(r.calls for r in plan.estimates if r.role == "state.decide") == expected
        saved = execute_analyze(store, upstream, config, plan, transport=gateway)
        out = load_analyzed_corpus(store, saved)
        assert out.report.calls["state.decide"] == expected
        assert 0 < out.report.spent_usd <= plan.upper_bound_usd
    assert gateway.history == ["embed", "embed", "broad", "broad", "record", "record", "mechanics"]
    assert out.report.reused == {"tools.embed": 2, "state.decide": 4}
    assert out.report.state_dimensions == 11
    assert [(r.requests, r.questions, r.batches) for r in out.report.state_levels] == [
        (2, 10, 2),
        (2, 6, 2),
        (1, 3, 1),
    ]
    first, second = out.result.requests
    assert first.state and second.state and first.state.tags == ("FIELD", "ITEM", "RETURN")
    assert second.state.tags == ("FIELD",) and "RETURN" not in second.state.probabilities
    corpus = Corpus(load_prepared_evidence(store, upstream))
    component, mechanic = first.state.followups
    forged = mechanic.model_copy(update={"evidence_sha256": "0" * 64})
    invalid = first.state.model_copy(update={"followups": (component, forged)})
    changed = first.model_copy(update={"state": invalid})
    result = out.result.model_copy(update={"requests": (changed, second)})
    with pytest.raises(ValueError, match="decision evidence"):
        verify_analysis(out.model_copy(update={"result": result}), corpus)
    monkeypatch.delenv(KEY_ENV)
    closed = full.model_copy(update={"state_route_threshold": 0.95})
    preview = plan_analyze(store, upstream, closed)
    assert not preview.estimates
    shallow = load_analyzed_corpus(store, execute_analyze(store, upstream, closed, preview))
    assert [r.batches for r in shallow.report.state_levels] == [2, 0, 0]
    assert shallow.report.reused == {"tools.embed": 2, "state.decide": 2}
    bundle = tmp_path / "portable.json"
    write_analyze_bundle(store, saved, bundle)
    other = ProjectStore(tmp_path / "fresh", "offline")
    restore_analyze_bundle(other, bundle)
    features = SavedFeatures(other, saved)
    updated, report = features.publish(features.policy.model_copy(update={"state_threshold": 0.95}))
    assert report.reused == {"tools.embed": 2, "state.decide": 5}
    assert (
        not report.calls and not report.spent_usd and report.state_levels == out.report.state_levels
    )
    reader = load_analysis(other, updated)
    assert reader.state_vocabulary == vocabulary()
    (family,) = reader.approved_families
    rerun = reader.family_evidence(family.family_id).requests[0].profile.state
    assert rerun and not rerun.tags and rerun.probabilities == first.state.probabilities
    assert rerun.followups == first.state.followups
    summary = reader.family_state(family.family_id)
    assert (
        summary and next(c for c in summary.components if c.component_id == "RETURN").skipped == 1
    )
