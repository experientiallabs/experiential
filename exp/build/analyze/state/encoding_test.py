"""Check decision cutoffs and private state coverage through Analyze."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from exp.build.analyze.artifacts import load_analysis, load_analyzed_corpus
from exp.build.analyze.bundle import inspect_analyze_bundle, write_analyze_bundle
from exp.build.analyze.contracts import AnalyzeInput
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.state.encoding import decision, summarize
from exp.build.analyze.state.vocabulary import vocabulary as state_vocabulary
from exp.build.analyze.tests.support import (
    KEY_ENV,
    StateGateway,
    prepared_project,
    state_input,
)
from exp.build.analyze.verify import verify_analysis
from exp.build.prepare.service import load_prepared_evidence


def test_state_calls_are_pinned_reusable_and_verifiable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare strict and weighted grouping without changing the tool reader or paying twice."""
    store, ref = prepared_project(tmp_path)
    config = state_input().model_copy(update={"family_similarity": 0.6})
    gateway = StateGateway()
    monkeypatch.delenv(KEY_ENV, raising=False)
    preview = plan_analyze(store, ref, config)
    assert {row.role: row.calls for row in preview.estimates} == {
        "tools.embed": 2,
        "state.decide": 2,
    }
    assert not store.paths.runtime_directory.exists()
    monkeypatch.setenv(KEY_ENV, "fixture")
    saved = execute_analyze(store, ref, config, preview, transport=gateway)
    assert gateway.history.count("state") == 2
    result = load_analyzed_corpus(store, saved)
    assert result.report.spent_usd <= preview.upper_bound_usd
    assert result.report.calls == {"tools.embed": 2, "state.decide": 2}
    assert len(result.result.families) == 1
    view = load_analysis(store, saved)
    family = view.family_evidence(view.approved_families[0].family_id)
    assert {v.environment_vector for v in family.requests} == {(1, 1)}
    for member in family.requests:
        assert member.profile.state
        member.profile.state.probabilities.clear()
    again = view.family_evidence(family.family.family_id)
    assert all(
        member.profile.state and member.profile.state.probabilities["FIELD"] == 1
        for member in again.requests
    )
    first, second = result.result.requests
    assert first.state and first.state.tags == ("FIELD",)
    assert second.state and second.state.tags == ("CONTENT", "FIELD")
    assert second.state.probabilities["CONTENT"] == 0.5
    assert second.state.ternary is None
    assert view.state_vocabulary == state_vocabulary(depth=1)
    summary = view.family_state(family.family.family_id, revision=family.family.revision)
    assert summary and summary == family.family.state_summary
    assert summary.requests == summary.scored == 2
    body = next(r for r in summary.components if r.component_id == "CONTENT")
    assert (body.positive, body.negative, body.unknown) == (1, 1, 0)
    assert body.mean_probability == pytest.approx(0.35)
    excluded = frozenset({family.requests[0].leakage_group_id})
    empty = view.family_state(family.family.family_id, exclude_groups=excluded)
    assert empty and empty.requests == empty.scored == 0
    assert all(c.mean_probability is None for c in empty.components)
    with pytest.raises(ValueError, match="revision"):
        view.family_state(family.family.family_id, revision="0" * 64)
    monkeypatch.delenv(KEY_ENV)
    for params, expected in [
        ({"strict_state": True}, 2),
        ({"strict_state": True, "state_threshold": 0.6}, 1),
        ({"state_weight": 0.5}, 1),
        ({"state_weight": 1.0}, 2),
        ({"state_ambiguity": (0.4, 0.6), "state_weight": 0.5, "max_state_contradictions": 0}, 1),
        ({"state_ambiguity": (0.3, 0.4), "state_weight": 0.0, "max_state_contradictions": 0}, 2),
        ({"state_ambiguity": (0.3, 0.4), "state_weight": 0.0, "max_state_contradictions": 1}, 1),
    ]:
        other = config.model_copy(update=params)
        plan = plan_analyze(store, ref, other)
        assert not plan.estimates
        updated = execute_analyze(store, ref, other, plan)
        replayed = load_analyzed_corpus(store, updated)
        report = replayed.report
        assert report.spent_usd == 0 and report.reused == result.report.calls
        assert len(report.families) == expected
        if "state_ambiguity" in params:
            first_state, second_state = (p.state for p in replayed.result.requests)
            assert first_state and first_state.ternary and first_state.ternary["CONTENT"] == -1
            assert second_state and second_state.ternary
            assert second_state.ternary["CONTENT"] == (
                0 if params["state_ambiguity"] == (0.4, 0.6) else 1
            )
            assert second_state.probabilities == second.state.probabilities
            assert second_state.evidence_sha256 == second.state.evidence_sha256
    bundle = tmp_path / "state.json"
    write_analyze_bundle(store, saved, bundle)
    assert inspect_analyze_bundle(bundle) == (saved, result.report)
    signed = tmp_path / "ternary.json"
    write_analyze_bundle(store, updated, signed)
    assert inspect_analyze_bundle(signed) == (updated, report)
    wrong = first.state.model_copy(update={"tags": ("LINK",)})
    changed = result.result.model_copy(
        update={"requests": (first.model_copy(update={"state": wrong}), second)}
    )
    with pytest.raises(ValueError, match="differs"):
        verify_analysis(
            result.model_copy(update={"result": changed}),
            Corpus(load_prepared_evidence(store, ref)),
        )


def test_state_policy_and_score_validation() -> None:
    """Reject missing models, conflicting controls, absent questions and invalid probabilities."""
    assert len(state_vocabulary(depth=1).questions) == 5
    with pytest.raises(ValidationError):
        AnalyzeInput(state_enabled=False, state_weight=0.5)
    with pytest.raises(ValidationError):
        AnalyzeInput(state_enabled=True, decision_model="clef", state_weight=0.5, strict_state=True)
    with pytest.raises(ValueError, match="question bank"):
        decision(state_vocabulary(depth=1), "a" * 64, {"CONTENT": 1.0}, 0.5)
    for value in (float("nan"), 1.1, -0.1, True):
        with pytest.raises(ValidationError):
            decision(
                state_vocabulary(depth=1),
                "a" * 64,
                dict.fromkeys(state_vocabulary(depth=1).questions, value),
                0.5,
            )


def test_ambiguity_endpoints_and_invalid_combinations() -> None:
    """Both boundaries count as unknown and unused controls fail closed."""
    scores = dict.fromkeys(state_vocabulary(depth=1).questions, 0.5)
    scores.update(CONTENT=0.4, FIELD=0.6, ACCESS=0.39, TIME=0.61)
    signed = decision(state_vocabulary(depth=1), "a" * 64, scores, 0.5, ambiguity=(0.4, 0.6))
    assert signed.tags == ("TIME",) and signed.negative_tags == ("ACCESS",)
    partial = summarize(state_vocabulary(depth=1), [None, signed])
    assert partial.requests == 2 and partial.scored == 1
    by_name = {r.component_id: r for r in partial.components}
    assert by_name["CONTENT"].unknown == 1
    assert by_name["ACCESS"].negative == 1
    assert by_name["TIME"].positive == 1
    assert by_name["LINK"].mean_probability == 0.5
    assert signed.ternary == {
        **dict.fromkeys(state_vocabulary(depth=1).questions, 0),
        "ACCESS": -1,
        "TIME": 1,
    }
    assert AnalyzeInput(max_state_contradictions=0).state_ambiguity == (0.25, 0.75)
    for changes in (
        {"state_ambiguity": [0.7, 0.3]},
        {"state_ambiguity": [0.4, 1.1]},
        {"state_ambiguity": [0.4, 0.6], "strict_state": True},
        {"state_ambiguity": [0.4, 0.6], "state_threshold": 0.7},
        {"state_ambiguity": [0.4, 0.6], "max_state_contradictions": -1},
        {"max_state_contradictions": 0, "state_threshold": 0.5},
    ):
        with pytest.raises(ValidationError):
            AnalyzeInput.model_validate(
                {"state_enabled": True, "decision_model": "clef", **changes}
            )
