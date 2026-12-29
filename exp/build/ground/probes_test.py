"""Verify leakage isolation and complete multi-batch coverage on real prepared inputs."""

from pathlib import Path

import pytest

from exp.build.analyze.artifacts import load_analysis
from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import KEY_ENV, FixtureGateway, fixed_input, tool
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.ground.construction import Candidate, construct_family
from exp.build.ground.contracts import (
    FamilyRef,
    GroundBinding,
    Replay,
    ReplayFailure,
    ReviewObservation,
)
from exp.build.ground.review import decide_family, plan_replays
from exp.build.prepare.service_test import execute, source_file
from exp.common.core.artifacts import JsonObject
from exp.common.project.records import ProjectRecords


def _fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, groups: int
) -> tuple[Candidate, GroundBinding]:
    """Record more operations than a single method call can reasonably replay."""
    rows: list[JsonObject] = []
    names = [f"operation_{i}" for i in range(20)]
    for n in range(groups):
        messages: list[JsonObject] = [{"role": "user", "content": f"Collect records in group {n}"}]
        for name in names:
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": name,
                                "type": "function",
                                "function": {"name": name, "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": name, "content": '{"label":"private-data"}'},
                ]
            )
        messages.append({"role": "assistant", "content": "private-answer"})
        rows.append({"id": str(n), "tools": [tool(k) for k in names], "messages": messages})
    store, ref = execute(tmp_path / "root", source_file(tmp_path, rows))
    config = fixed_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    upstream = execute_analyze(
        store, ref, config, plan_analyze(store, ref, config), transport=FixtureGateway()
    )
    analysis = load_analysis(store, upstream)
    (family,) = analysis.approved_families
    evidence = analysis.family_evidence(family.family_id)
    binding = GroundBinding(
        families=(FamilyRef(family_id=family.family_id, revision=family.revision),),
        simulator_model=DEFAULT_CHAT_MODEL,
        model_revision="chat-rev",
        seed=0,
        review_mode="blocking",
        gateway_sha256=config.gateway.fingerprint,
    )
    return construct_family(evidence, binding), binding


def test_review_never_teaches_and_tests_on_the_only_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unseen behavior is inconclusive even when there are many observations."""
    candidate, binding = _fixture(tmp_path, monkeypatch, groups=1)
    assert not candidate.probes
    assert len(candidate.uncovered) == 20
    decision = decide_family(binding, candidate, ())
    assert decision.status == "excluded" and decision.review.status == "inconclusive"


def test_review_capacity_is_independent_of_the_number_of_operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover every operation across batches without exposing held-out responses."""
    candidate, binding = _fixture(tmp_path, monkeypatch, groups=2)
    world = candidate.world
    assert world and world.coverage.observed == 20
    assert len(candidate.probes) == 20 and not candidate.uncovered
    training = {p.example.group_id for op in world.operations for p in op.patterns}
    assert training and not training.intersection(p.group_id for p in candidate.probes)
    assert "private-data" not in world.model_dump_json()
    assert "private-answer" not in world.model_dump_json()
    attempts = plan_replays(
        ProjectRecords(tmp_path / "root", "support", "checks"),
        binding,
        candidate,
        "version",
        fixed_input().gateway.models[binding.simulator_model],
    )
    assert len(attempts) == 8 and len({a.key for a in attempts}) == 8
    assert tuple(p for a in attempts[::2] for p in a.batch) == candidate.probes
    assert all("private-data" not in str(p.action) for p in candidate.probes)
    replay = Replay(observations=(ReviewObservation(failed=False, result={"label": "new"}),) * 20)
    assert decide_family(binding, candidate, (replay, replay)).review.status == "pass"
    batches = tuple(Replay(observations=replay.observations[: len(a.batch)]) for a in attempts)
    assert decide_family(binding, candidate, batches).review.status == "pass"
    with pytest.raises(ValueError, match="Incomplete"):
        decide_family(binding, candidate, batches[:-1])
    mismatch = Replay(observations=(ReviewObservation(failed=False, result={"other": "new"}),) * 20)
    assert decide_family(binding, candidate, (mismatch, mismatch)).review.status == "fail"


def test_reasoning_headroom_preserves_batching_and_validates_partial_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A settled failure never excuses a missing or malformed pair elsewhere."""
    candidate, binding = _fixture(tmp_path, monkeypatch, groups=2)
    model = (
        fixed_input()
        .gateway.models[binding.simulator_model]
        .model_copy(update={"context_tokens": 1048576, "max_output_tokens": 393216})
    )
    records = ProjectRecords(tmp_path / "root", "support", "checks")
    attempts = plan_replays(records, binding, candidate, "version", model)
    assert [len(a.batch) for a in attempts[::2]] == [6, 6, 6, 2]
    assert [a.limit for a in attempts[::2]] == [32768, 32768, 32768, 30720]
    smaller = model.model_copy(update={"context_tokens": 24576, "max_output_tokens": 12288})
    bounded = plan_replays(records, binding, candidate, "version", smaller)
    assert [a.batch for a in bounded] == [a.batch for a in attempts]
    assert all(a.limit == smaller.context_tokens // 3 for a in bounded)
    assert not {a.key for a in attempts}.intersection(a.key for a in bounded)
    obs = ReviewObservation(failed=False, result={"label": "new"})
    replies = tuple(Replay(observations=(obs,) * len(a.batch)) for a in attempts)
    failed = ReplayFailure(failure="completion_limit", count=6)
    mixed = (failed, *replies[1:])
    outcome = decide_family(binding, candidate, mixed)
    assert outcome.status == "excluded" and outcome.reason == "replay_completion_limit"
    with pytest.raises(ValueError, match="Incomplete"):
        decide_family(binding, candidate, mixed[:-2])
    with pytest.raises(ValueError, match="Incomplete"):
        decide_family(binding, candidate, (*mixed[:-1], failed))
    with pytest.raises(ValueError, match="Incomplete"):
        decide_family(binding, candidate, (failed.model_copy(update={"count": 5}), *replies[1:]))
