"""Exercise interactive family construction when a recorder omitted tool definitions."""

from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analysis, load_analyzed_corpus
from exp.build.analyze.bundle import restore_analyze_bundle, write_analyze_bundle
from exp.build.analyze.contracts import AnalyzeInput
from exp.build.analyze.regroup import SavedFeatures
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import (
    KEY_ENV,
    FixtureGateway,
    StateGateway,
    fixed_input,
    state_input,
    tool,
)
from exp.build.prepare.service_test import conversation, execute, source_file
from exp.common.core.artifacts import JsonObject
from exp.common.project import ProjectStore


def _chat(identity: str, text: str, answer: str = "Available") -> JsonObject:
    """Produce a standalone grounded request with an optional answer."""
    messages: list[JsonObject] = [{"role": "user", "content": text}]
    if answer:
        messages.append({"role": "assistant", "content": answer})
    return {"id": identity, "messages": list(messages)}


def _local(**overrides: int) -> AnalyzeInput:
    """Run deterministic grouping without any gateway aliases."""
    return AnalyzeInput.model_validate(
        {"state_enabled": False, "errors": "local", "min_family_size": 1, **overrides}
    )


@pytest.mark.parametrize("method", ["dbscan", "complete_link"])
def test_context_families_and_exact_offline_transfer(tmp_path: Path, method: str) -> None:
    """Vary identifiers and replies, keeping different contexts and permissions separate."""
    rows = [
        _chat("a", "Inspect reservation 123", "Cancelled"),
        _chat("b", "Inspect reservation 456"),
        _chat("c", "Translate an article"),
        {**_chat("d", "Inspect reservation 789"), "tools": []},
        _chat("e", "Unanswered", ""),
    ]
    store, ref = execute(tmp_path / "root", source_file(tmp_path, rows))
    config = _local().model_copy(update={"family_clustering": method})
    preview = plan_analyze(store, ref, config)
    assert preview.eligible == 5 and not preview.estimates and not preview.tools
    saved = execute_analyze(store, ref, config, preview)
    result = load_analyzed_corpus(store, saved)
    assert result.report.assigned == 4
    assert result.report.exclusions == {"too_few_observations": 1}
    assert sorted(result.report.families.values()) == [1, 1, 2]
    assert not result.binding.models and not result.report.calls
    assert not result.result.capabilities and not result.result.embeddings
    assert all(
        not f.description.tools and not f.description.aliases for f in result.result.families
    )
    assert sorted(f.observations for f in result.result.families) == [1, 1, 2]
    bundle = tmp_path / "archive.json"
    write_analyze_bundle(store, saved, bundle)
    target = ProjectStore(tmp_path / "restored", "copy")
    restore_analyze_bundle(target, bundle, expected=saved)
    reader = load_analysis(target, saved)
    members = [
        member
        for family in reader.approved_families
        for member in reader.family_evidence(family.family_id).requests
    ]
    assert sum(m.input.tools is None for m in members) == 3
    assert sum(m.input.tools == [] for m in members) == 1
    assert all(m.environment_vector == () for m in members)
    offline = SavedFeatures(target, saved)
    assert offline.regroup(offline.policy).result == result.result
    filtered = offline.regroup(offline.policy.model_copy(update={"min_family_size": 2}))
    assert filtered.report.assigned == 2 and filtered.report.exclusions == {"too_few_groups": 3}


def test_mixed_inventories_keep_original_permissions_and_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An action without its schema stays available as evidence only."""
    rows = [
        conversation("observed"),
        {**conversation("declared"), "tools": [tool()]},
        _chat("plain", "Find the order twice"),
        {**_chat("invalid", "Malformed"), "tools": [tool("invalid.name")]},
    ]
    store, ref = execute(tmp_path / "root", source_file(tmp_path, rows))
    inputs = fixed_input()
    http = FixtureGateway()
    monkeypatch.setenv(KEY_ENV, "fixture")
    plan = plan_analyze(store, ref, inputs)
    assert plan.eligible == 3 and plan.tools == 1
    saved = execute_analyze(store, ref, inputs, plan, transport=http)
    result = load_analyzed_corpus(store, saved)
    assert result.report.assigned == 3 and result.report.exclusions == {"invalid_tools": 1}
    assert len(result.report.families) == 3 and http.history == ["embed"]
    reader = load_analysis(store, saved)
    members = [
        m for f in reader.approved_families for m in reader.family_evidence(f.family_id).requests
    ]
    (observed,) = [m for m in members if m.input.tools is None and m.profile.trajectory]
    assert observed.environment_vector == (0,) and observed.profile.trajectory == (None, None)
    assert not observed.profile.definitions and not observed.profile.capabilities
    assert all(c.input.tools is None for c in observed.calls)
    action = observed.calls[0].actions[0]
    assert action.name == "lookup" and action.result == "failed lookup" and action.observation_id
    assert "unavailable_tool" not in {s.kind for s in observed.profile.signals}
    (declared,) = [m for m in members if m.profile.definitions]
    assert declared.environment_vector == (1,)


def test_state_decisions_without_embedding_deployment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Score every eligible context with only a decision alias and retain follow-up state."""
    row = conversation()
    messages = row["messages"]
    assert isinstance(messages, list)
    messages.extend(
        [
            {"role": "user", "content": "Can I retry?"},
            {"role": "assistant", "content": "Yes."},
        ]
    )
    store, ref = execute(tmp_path / "root", source_file(tmp_path, [row]))
    inputs = state_input()
    del inputs.gateway.models[inputs.embedding_model]
    monkeypatch.setenv(KEY_ENV, "fixture")
    gateway = StateGateway()
    plan = plan_analyze(store, ref, inputs)
    assert {x.role: x.calls for x in plan.estimates} == {"state.decide": 2}
    saved = execute_analyze(store, ref, inputs, plan, transport=gateway)
    result = load_analyzed_corpus(store, saved)
    assert result.report.state_requests == result.report.assigned == 2
    assert result.report.calls == {"state.decide": 2}
    assert result.report.dimensions == 0 and not result.report.exclusions
    assert gateway.history == ["state", "state"]
    assert all(f.state_summary and f.state_summary.scored for f in result.result.families)


def test_followup_retains_action_context_without_borrowing_a_tool(tmp_path: Path) -> None:
    """A complete prefix can support its follow-up without conferring access or a new action."""
    row = conversation()
    messages = row["messages"]
    assert isinstance(messages, list)
    messages.extend(
        [
            {"role": "user", "content": "Can I try again tomorrow?"},
            {"role": "assistant", "content": "Yes."},
        ]
    )
    store, ref = execute(tmp_path / "root", source_file(tmp_path, [row]))
    config = _local()
    saved = execute_analyze(store, ref, config, plan_analyze(store, ref, config))
    reader = load_analysis(store, saved)
    (family,) = reader.approved_families
    assert family.groups == 1 and family.observations == 3
    members = sorted(reader.family_evidence(family.family_id).requests, key=lambda m: m.ordinal)
    assert [m.profile.trajectory for m in members] == [(None, None), ()]
    assert all(m.input.tools is None and not m.profile.capabilities for m in members)


def test_state_splits_a_shared_operating_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Apply strict state agreement even when all inputs use the same system prompt."""
    row = _chat("one", "Inspect reservation 123")
    messages = row["messages"]
    assert isinstance(messages, list)
    messages.insert(0, {"role": "system", "content": "Manage bookings."})
    messages.extend(
        [
            {"role": "user", "content": "Move it to Friday."},
            {"role": "assistant", "content": "Moved."},
        ]
    )
    store, ref = execute(tmp_path / "root", source_file(tmp_path, [row]))
    monkeypatch.setenv(KEY_ENV, "fixture")
    inputs = state_input().model_copy(update={"state_weight": 0.0})
    saved = execute_analyze(
        store, ref, inputs, plan_analyze(store, ref, inputs), transport=StateGateway()
    )
    features = SavedFeatures(store, saved)
    grouped = features.regroup(features.policy)
    assert list(grouped.report.families.values()) == [2]
    strict = features.policy.model_copy(update={"state_weight": None, "strict_state": True})
    split = features.regroup(strict)
    assert len(split.result.families) == 2 and split.report.assigned == 2
    assert not split.report.calls and split.report.reused == {"state.decide": 2}


def test_short_followups_use_the_previous_goal_without_reading_answers(tmp_path: Path) -> None:
    """Identical replies and follow-up wording do not erase unrelated starting goals."""
    rows = []
    for label in ("Buy tickets", "Check inventory"):
        row = _chat(str(len(rows)), label)
        messages = row["messages"]
        assert isinstance(messages, list)
        messages.extend(
            [
                {"role": "user", "content": "And tomorrow?"},
                {"role": "assistant", "content": "Yes."},
            ]
        )
        rows.append(row)
    store, ref = execute(tmp_path / "root", source_file(tmp_path, rows))
    plan = plan_analyze(store, ref, _local())
    ref = execute_analyze(store, ref, _local(), plan)
    out = load_analyzed_corpus(store, ref)
    assert out.report.assigned == 4
    assert len(out.result.families) == 2
    assert all(f.groups == 1 for f in out.result.families)
    assert "tickets" not in out.result.model_dump_json()


def test_known_empty_does_not_grant_an_attempted_operation(tmp_path: Path) -> None:
    """Distinguish unknown visibility from an explicit empty list at the action cutoff."""
    rows = [conversation("unknown"), {**conversation("empty"), "tools": []}]
    store, ref = execute(tmp_path / "root", source_file(tmp_path, rows))
    config = _local()
    saved = execute_analyze(store, ref, config, plan_analyze(store, ref, config))
    result = load_analyzed_corpus(store, saved)
    assert result.report.assigned == 2 and len(result.result.families) == 2
    assert result.report.signals["unavailable_tool"] == 2
    assert all(not row.capabilities for row in result.result.requests)
    assert not result.report.incidents


def test_declared_tools_still_require_a_deployment(tmp_path: Path) -> None:
    """A pending stage can defer the embedding check only until it sees real definitions."""
    row = {**conversation(), "tools": [tool()]}
    store, ref = execute(tmp_path / "root", source_file(tmp_path, [row]))
    with pytest.raises(ValueError, match="gateway|alias"):
        plan_analyze(store, ref, _local())
    assert not store.paths.runtime_directory.exists()


def test_text_support_counts_independent_goals_and_complete_replies(tmp_path: Path) -> None:
    """The default support gates can admit a text family without any linked tool results."""
    rows = [_chat(str(n), f"Check balance {n}", f"Balance {n * 100}") for n in range(6)]
    rows.append({**rows[0], "id": "copy"})
    rows.append(
        {
            "id": "human",
            "messages": [
                {"role": "human", "content": "Check balance 7"},
                {"role": "assistant", "content": "Available"},
            ],
        }
    )
    store, ref = execute(tmp_path / "root", source_file(tmp_path, rows))
    inputs = AnalyzeInput(state_enabled=False, errors="off")
    plan = plan_analyze(store, ref, inputs)
    checkpoint = execute_analyze(store, ref, inputs, plan)
    out = load_analyzed_corpus(store, checkpoint)
    (family,) = out.result.families
    assert family.groups == 7 and family.observations == 8
    assert out.report.assigned == 8 and not out.report.exclusions
    offline = SavedFeatures(store, checkpoint)
    for field, value, reason in (
        ("min_family_size", 8, "too_few_groups"),
        ("min_observations", 9, "too_few_observations"),
    ):
        rejected = offline.regroup(offline.policy.model_copy(update={field: value}))
        assert rejected.report.assigned == 0 and rejected.report.exclusions == {reason: 8}
