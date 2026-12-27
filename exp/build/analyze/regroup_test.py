"""Exercise offline grouping using a restored checkpoint without model receipts."""

from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analysis, load_analyzed_corpus
from exp.build.analyze.bundle import restore_analyze_bundle, write_analyze_bundle
from exp.build.analyze.regroup import SavedFeatures
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import KEY_ENV, StateGateway, prepared_project, state_input
from exp.common.project import ProjectStore


def test_offline_regroup_after_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-encode and publish independently of model credentials and current bank defaults."""
    source, upstream = prepared_project(tmp_path)
    config = state_input().model_copy(update={"family_similarity": 0.6})
    monkeypatch.setenv(KEY_ENV, "fixture")
    ref = execute_analyze(
        source, upstream, config, plan_analyze(source, upstream, config), transport=StateGateway()
    )
    portable = tmp_path / "source.json"
    write_analyze_bundle(source, ref, portable)
    monkeypatch.delenv(KEY_ENV)
    monkeypatch.setattr("exp.build.analyze.state.vocabulary.EXAMPLE", tmp_path / "missing.toml")
    store = ProjectStore(tmp_path / "restored", "offline")
    restore_analyze_bundle(store, portable)
    before = store.artifacts.list_ids()
    features = SavedFeatures(store, ref)
    local = features.regroup(features.policy)
    disabled = features.regroup(features.policy.model_copy(update={"errors": "off"}))
    assert disabled.report.families == local.report.families
    assert disabled.report.reused == local.report.reused
    assert disabled.report.assessments == {"disabled": 2}
    assert not disabled.report.signals and not disabled.report.incidents
    assert all(f.statistics is None for f in disabled.result.families)
    assert [r.state for r in disabled.result.requests] == [r.state for r in local.result.requests]
    strict = features.policy.model_copy(update={"strict_state": True})
    split = features.regroup(strict)
    assert len(split.result.families) == 2
    assert split.binding.reused_from == ref and split.binding.upstream == upstream
    assert split.binding.state_vocabulary and len(split.binding.state_vocabulary.components) == 5
    assert split.report.reused == {"tools.embed": 2, "state.decide": 2}
    assert split.report.calls == {} and split.report.spent_usd == 0
    assert split.report.state_requests == 2 and split.report.state_dimensions == 5
    assert not store.paths.runtime_directory.exists()
    assert store.artifacts.list_ids() == before
    state = split.result.requests[0].state
    assert state
    state.probabilities.clear()
    split.result.definitions.clear()
    split.result.embeddings.clear()
    policy = features.policy.model_copy(
        update={"state_ambiguity": (0.4, 0.6), "state_weight": 0.25}
    )
    joined = features.regroup(policy)
    assert len(joined.result.families) == 1 and len(joined.result.embeddings) == 2
    assert (
        joined.result.requests[0].state
        and joined.result.requests[0].state.probabilities["FIELD"] == 1
    )
    cp, report = features.publish(policy)
    assert report == joined.report
    assert features.publish(policy) == (cp, report)
    assert load_analyzed_corpus(store, cp).result == joined.result
    assert load_analysis(store, cp).state_vocabulary == split.binding.state_vocabulary
    derived = tmp_path / "derived.json"
    write_analyze_bundle(store, cp, derived)
    fresh = ProjectStore(tmp_path / "fresh", "new")
    restore_analyze_bundle(fresh, derived)
    assert load_analyzed_corpus(fresh, cp).report == report
    for params in (
        {"decision_model": "different"},
        {"state_enabled": False},
        {"errors": "decision"},
        {"errors": "all"},
        {"errors": "flagged"},
    ):
        with pytest.raises(ValueError):
            features.regroup(features.policy.model_copy(update=params))
