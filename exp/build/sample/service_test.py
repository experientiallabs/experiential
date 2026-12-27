"""Exercise candidate publication, replay and transfer with verified Ground inputs."""

from pathlib import Path

import pytest

from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import KEY_ENV, FixtureGateway, analyzed_project, fixed_input
from exp.build.base.checkpoints import load_checkpoint
from exp.build.base.contracts import BuildStage
from exp.build.base.errors import StageUnavailableError
from exp.build.bundle import read_build_bundle, write_build_bundle
from exp.build.ground.contracts import GroundInput
from exp.build.ground.service import execute_ground, load_grounding, plan_ground
from exp.build.prepare.service_test import conversation, execute, source_file
from exp.build.sample.authoring.batch_test import project, response
from exp.build.sample.authoring.contracts_test import proposal
from exp.build.sample.contracts import SampleInput, ScoreFilter
from exp.build.sample.engine import actor_input
from exp.build.sample.service import (
    SampleStage,
    execute_sample,
    load_candidates,
    load_suite,
    plan_sample,
)
from exp.common.core.artifacts import ArtifactInput, JsonObject
from exp.common.project import ProjectStore
from exp.runtime.transport.scripted import ScriptedJsonTransport


def candidate_project(tmp_path: Path) -> tuple[ProjectStore, ArtifactInput]:
    """Publish two distinct conversation cutoffs from a verified checkpoint."""
    store, analysis = analyzed_project(tmp_path)
    ground = GroundInput(compiler_model=None)
    upstream = execute_ground(store, analysis, ground, plan_ground(store, analysis, ground))
    inputs = SampleInput(authoring=None, limit=2)
    preview = plan_sample(store, upstream, inputs)
    return store, execute_sample(store, upstream, inputs, preview)


def test_candidate_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Bind candidate IDs, split and settings without copying any task contents."""
    store, ref = candidate_project(tmp_path)
    (tmp_path / "orders.json").unlink()
    selection = load_candidates(store, ref)
    assert selection.report.selected == 2 and selection.report.spent_usd == 0
    a, b = selection.candidates
    assert a.conversation_id == b.conversation_id and a.input_id != b.input_id
    assert a.partition == b.partition and a.leakage_group_id == b.leakage_group_id
    assert {a.ordinal, b.ordinal} == {1, 2}
    marker = load_checkpoint(store.artifacts, ref, stage=BuildStage.SAMPLE)
    assert marker.upstream == selection.ground_checkpoint
    raw = store.artifacts.read_bytes(marker.output.artifact_id, "result.json")
    for value in (
        b"Refund my order.",
        b"Provide the number.",
        b"Order 42.",
        b"initial_state",
        b"rubric",
        b"tasks",
    ):
        assert value not in raw
    before = store.artifacts.list_ids()
    plan = plan_sample(store, selection.ground_checkpoint, selection.settings)
    assert plan.checkpoint == ref and not plan.blockers
    assert execute_sample(store, selection.ground_checkpoint, selection.settings, plan) == ref
    with pytest.raises(ValueError, match="preview changed"):
        execute_sample(
            store, selection.ground_checkpoint, SampleInput(authoring=None, seed=55), plan
        )
    with pytest.raises(ValueError, match="digest"):
        load_candidates(store, ref.model_copy(update={"sha256": "0" * 64}))
    with pytest.raises(StageUnavailableError, match="authored tasks"):
        load_suite(store, ref)
    assert store.artifacts.list_ids() == before


def test_sample_transfer_preserves_candidate_order(tmp_path: Path) -> None:
    """Restore a candidate selection without a transition database or actor definitions."""
    store, ref = candidate_project(tmp_path)
    expected = load_candidates(store, ref)
    path = tmp_path / "sample.json"
    write_build_bundle(store, BuildStage.SAMPLE, ref, path)
    store.paths.root.rename(tmp_path / "offline")
    assert b"transitions.db" not in path.read_bytes()
    fresh = ProjectStore(tmp_path / "fresh", "copy")
    assert read_build_bundle(path, BuildStage.SAMPLE, destination=fresh, expected=ref) == ref
    assert load_candidates(fresh, ref) == expected


def test_missing_skills_and_shortfalls_block_publication(tmp_path: Path) -> None:
    """Preview counts and advice without publishing an empty or undersized result."""
    store, sample = candidate_project(tmp_path)
    ref = load_candidates(store, sample).ground_checkpoint
    before = store.artifacts.list_ids()
    for inputs in (
        SampleInput(authoring=None, required_count=3),
        SampleInput(authoring=None, strategy="skill"),
        SampleInput(authoring=None, strategy="state"),
    ):
        stage = SampleStage(inputs)
        assert stage.plan(store).blockers
        assert not stage.plan(store, predecessor_scheduled=True).blockers
        plan = stage.plan(store, input_checkpoint=ref)
        assert plan.blockers and plan.estimated_cost_usd == 0
        with pytest.raises(StageUnavailableError, match="usable candidates"):
            stage.execute(store, plan)
    assert store.artifacts.list_ids() == before


def test_local_incidents_filter_recordings_before_deduplication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve local incident IDs without giving tool failures automatic fault labels."""
    rows = [conversation(str(i)) for i in range(2)]
    for row in rows:
        row["tools"] = [
            {"name": "lookup", "input_schema": {"type": "object", "required": ["missing"]}}
        ]
    store, prep = execute(tmp_path / "root", source_file(tmp_path, rows))
    monkeypatch.setenv(KEY_ENV, "fixture")
    config = fixed_input()
    gateway = FixtureGateway()
    source = execute_analyze(
        store, prep, config, plan_analyze(store, prep, config), transport=gateway
    )
    monkeypatch.delenv(KEY_ENV)
    ground = GroundInput(compiler_model=None)
    ref = execute_ground(store, source, ground, plan_ground(store, source, ground))
    inputs = SampleInput(
        authoring=None,
        strategy="error",
        focus=("invalid_arguments",),
        filters=(
            ScoreFilter(kind="signal", key="failed_tool", minimum=1),
            ScoreFilter(kind="incident", key="invalid_arguments", maximum=0.5, minimum=0.5),
        ),
    )
    result = execute_sample(store, ref, inputs, plan_sample(store, ref, inputs))
    selection = load_candidates(store, result)
    assert selection.report.coverage == {"invalid_arguments": 1}
    (candidate,) = selection.candidates
    assert len(candidate.other_recordings) == 1 and "failed_tool" in candidate.signals
    assert gateway.history == ["embed"]


def sampled_project(tmp_path: Path) -> tuple[ProjectStore, ArtifactInput]:
    """Supply the Harbor tests with a metered two-task selection and private objectives."""
    store, ground, inputs = project(tmp_path)
    inputs = inputs.model_copy(update={"limit": 2})
    plan = plan_sample(store, ground, inputs)
    with pytest.MonkeyPatch.context() as env:
        env.setenv(KEY_ENV, "fixture")
        sample = execute_sample(
            store,
            ground,
            inputs,
            plan,
            transport=ScriptedJsonTransport([response(proposal()), response(proposal())]),
        )
    return store, sample


def test_sample_preserves_per_request_declarations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two versions of a function may have no unambiguous family default."""
    rows: list[JsonObject] = []
    for kind in ("integer", "string"):
        rows.append(
            {
                "id": kind,
                "messages": [{"role": "user", "content": f"Fetch a {kind} record"}],
                "tools": [
                    {
                        "name": "lookup",
                        "description": "Read a record",
                        "input_schema": {"type": "object", "properties": {"id": {"type": kind}}},
                    }
                ],
            }
        )
    store, prepared = execute(tmp_path / "root", source_file(tmp_path, rows))
    inputs = fixed_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    analysis = execute_analyze(
        store, prepared, inputs, plan_analyze(store, prepared, inputs), transport=FixtureGateway()
    )
    options = GroundInput(compiler_model=None)
    upstream = execute_ground(store, analysis, options, plan_ground(store, analysis, options))
    ground = load_grounding(store, upstream)
    (ref,) = ground.usable_environments
    world = ground.environment(ref)
    assert not world.tools
    requests = ground.sampling_evidence(ref).requests
    assert len(requests) == 2
    for request in requests:
        actor = actor_input(request.input, world)
        assert actor is not None
        (declared,) = actor.tools
        assert "lookup" in str(declared) and actor.request.split()[2] in str(declared)
