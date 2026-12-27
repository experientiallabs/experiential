"""Exercise the analysis reader from an exact checkpoint without caller-side evidence joins."""

from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analysis
from exp.build.analyze.bundle import restore_analyze_bundle, write_analyze_bundle
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import (
    KEY_ENV,
    FixtureGateway,
    StateGateway,
    analyzed_project,
    fixed_input,
    state_input,
    tool,
)
from exp.build.prepare.service_test import conversation, execute, source_file
from exp.common.project import ProjectStore


def test_approved_requests_include_exact_cutoffs_and_binary_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read approved members in stable order without provider access or original exports."""
    store, checkpoint = analyzed_project(tmp_path)
    (tmp_path / "orders.json").unlink()
    monkeypatch.delenv(KEY_ENV, raising=False)
    analysis = load_analysis(store, checkpoint)
    assert analysis.checkpoint == checkpoint
    (family,) = analysis.approved_families
    evidence = analysis.family_evidence(family.family_id, revision=family.revision)
    assert evidence.checkpoint == checkpoint
    assert evidence.family == family
    assert analysis.state_vocabulary is None
    assert analysis.family_state(family.family_id) is None
    assert tuple(r.request_id for r in evidence.requests) == family.members
    first, draft = sorted(evidence.requests, key=lambda r: r.ordinal)
    assert first.leakage_group_id == draft.leakage_group_id
    assert first.conversation_id == draft.conversation_id
    assert first.input.messages == ({"role": "user", "content": "Refund my order."},)
    assert first.input.exact and first.calls[0].input == first.input
    assert "Provide the number." in str(first.calls[0].output)
    assert draft.status == "unanswered" and not draft.calls
    assert draft.input.messages[-1]["content"] == "Order 42."
    assert draft.input.messages[1]["content"] == "Provide the number."
    assert draft.environment_vector == first.environment_vector == (1, 1)
    assert set(draft.profile.capabilities) == {c.capability_id for c in evidence.capabilities}
    assert not draft.profile.incidents and not first.profile.signals
    assert first.traces[0].trace_ref == first.calls[0].trace_ref
    assert "Refund my order." not in repr(evidence)
    # Nested JSON may be edited by the caller. Later resolutions remain authoritative.
    draft.input.messages[0].clear()
    evidence.family.description.aliases.clear()
    family.description.aliases.clear()
    again = analysis.family_evidence(family.family_id)
    assert len(again.family.description.aliases) == 2
    assert all(r.input.messages[0]["content"] == "Refund my order." for r in again.requests)
    with pytest.raises(ValueError, match="approved family"):
        analysis.family_evidence("unknown")
    with pytest.raises(ValueError, match="revision"):
        analysis.family_evidence(family.family_id, revision="0" * 64)
    with pytest.raises(ValueError, match="digest"):
        load_analysis(store, checkpoint.model_copy(update={"sha256": "0" * 64}))


def test_filtering_leakage_groups_updates_counts_and_means(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An excluded conversation must change the entire denominator and leave the source intact."""
    store, ref = execute(
        tmp_path / "root",
        source_file(
            tmp_path,
            [
                {
                    "id": "first",
                    "tools": [tool()],
                    "messages": [
                        {"role": "user", "content": "Can you retrieve this record?"},
                        {"role": "assistant", "content": "Which record?"},
                        {"role": "user", "content": "The first one."},
                    ],
                },
                {
                    "id": "second",
                    "tools": [tool()],
                    "messages": [{"role": "user", "content": "List the last three records."}],
                },
            ],
        ),
    )
    inputs = state_input().model_copy(update={"state_ambiguity": (0.4, 0.6)})
    monkeypatch.setenv(KEY_ENV, "fixture")
    checkpoint = execute_analyze(
        store, ref, inputs, plan_analyze(store, ref, inputs), transport=StateGateway()
    )
    reader = load_analysis(store, checkpoint)
    (family,) = reader.approved_families
    assert family.groups == 2 and family.state_summary
    full = family.state_summary
    assert full.requests == 3
    body = next(x for x in full.components if x.component_id == "CONTENT")
    assert (body.negative, body.unknown) == (2, 1)
    assert body.mean_probability == pytest.approx(0.3)
    members = reader.family_evidence(family.family_id).requests
    excluded = next(r.leakage_group_id for r in members if r.ordinal == 2)
    remaining = reader.family_state(
        family.family_id, revision=family.revision, exclude_groups=frozenset({excluded})
    )
    assert remaining and remaining.scored == remaining.requests == 1
    body = next(x for x in remaining.components if x.component_id == "CONTENT")
    assert (body.negative, body.unknown, body.mean_probability) == (1, 0, 0.2)
    assert reader.family_state(family.family_id) == full


def test_restored_tool_evidence_links_each_failed_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A portable snapshot can resolve repeated actions and independent call histories."""
    source = source_file(tmp_path, [{**conversation(secret=True), "tools": [tool()]}])
    store, upstream = execute(tmp_path / "origin", source)
    source.path.unlink()
    options = fixed_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    checkpoint = execute_analyze(
        store, upstream, options, plan_analyze(store, upstream, options), transport=FixtureGateway()
    )
    bundle = tmp_path / "analysis.json"
    write_analyze_bundle(store, checkpoint, bundle)
    monkeypatch.delenv(KEY_ENV)
    store.paths.root.rename(tmp_path / "offline")
    fresh = ProjectStore(tmp_path / "fresh", "recovered")
    assert restore_analyze_bundle(fresh, bundle) == checkpoint
    reader = load_analysis(fresh, checkpoint)
    fresh.paths.root.rename(tmp_path / "closed")
    (family,) = reader.approved_families
    evidence = reader.family_evidence(family.family_id)
    (request,) = evidence.requests
    assert "sensitive-value" not in evidence.model_dump_json()
    assert [len(call.input.messages) for call in request.calls] == [1, 3, 5]
    actions = [action for call in request.calls for action in call.actions]
    assert [a.tool_call_id for a in actions] == ["call-0", "call-1"]
    assert all(a.failed and "failed lookup" in str(a.result) for a in actions)
    assert len({a.action_id for a in actions}) == len({a.observation_id for a in actions}) == 2
    assert [s.action_id for s in request.profile.signals if s.kind == "failed_tool"] == [
        a.action_id for a in actions
    ]
    assert not request.profile.incidents
