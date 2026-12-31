"""Build command selection, checkpoint inputs and public preflight results."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from exp.build.analyze.tests.support import fixed_input, prepared_project
from exp.build.base.checkpoints_test import checkpoint
from exp.build.base.contracts import BuildStage
from exp.build.base.errors import StageUnavailableError
from exp.build.ground.contracts import GroundInput
from exp.build.prepare.contracts import PrepareInput
from exp.build.sample.contracts import SampleInput
from exp.build.service import execute_build, plan_build


def test_full_build_rejects_selection_only_before_spend(tmp_path: Path) -> None:
    """Never authorize a stage when the scheduled Sample cannot supply Export."""
    store, checkpoint = prepared_project(tmp_path)
    before = store.artifacts.list_ids()
    authorize = Mock()
    for entry in (plan_build, execute_build):
        with pytest.raises(ValueError, match="authored tasks"):
            entry(
                "demo",
                root=store.paths.root,
                input_checkpoint=checkpoint,
                analyze_input=fixed_input(),
                ground_input=GroundInput(compiler_model=None),
                sample_input=SampleInput(authoring=None),
                **({"before_stage": authorize} if entry is execute_build else {}),
            )
    authorize.assert_not_called()
    assert store.artifacts.list_ids() == before


def test_plan_lists_every_stage_in_order_without_creating_project(tmp_path: Path) -> None:
    """Show missing configuration and pending prerequisites before preparing any data."""
    root = tmp_path / "root"
    plan = plan_build("support", root=root)
    assert tuple(item.stage for item in plan.stages) == tuple(BuildStage)
    assert plan.stages[0].estimated_cost_usd == 0.0
    assert "requires --traces" in plan.stages[0].blockers[0]
    assert plan.stages[1].estimated_cost_usd is None
    assert "Analysis gateway unavailable" in plan.stages[1].blockers[0]
    assert "Grounding gateway unavailable" in plan.stages[2].blockers[0]
    assert plan.stages[3].blockers
    assert all(item.estimated_cost_usd is None for item in plan.stages[2:4])
    assert not plan.stages[4].blockers and plan.stages[4].estimated_cost_usd == 0
    assert [item.input_pending for item in plan.stages] == [False, True, True, True, True]
    assert not root.exists()


@pytest.mark.parametrize("alias", ["missing", "text-embedding-3-small"])
def test_invalid_ground_binding_blocks_an_eligible_paid_analysis(
    tmp_path: Path, alias: str
) -> None:
    """Reject unknown and embedding-only aliases before the first paid stage starts."""
    store, checkpoint = prepared_project(tmp_path)
    analysis = fixed_input()
    ground = GroundInput(review_mode="blocking", simulator_model=alias, gateway=analysis.gateway)
    before = store.artifacts.list_ids()
    preview = plan_build(
        "demo",
        root=store.paths.root,
        input_checkpoint=checkpoint,
        analyze_input=analysis,
        ground_input=ground,
    )
    first, pending = preview.stages[:2]
    assert first.estimated_cost_usd and not first.blockers
    assert pending.input_pending and "pinned gateway chat" in " ".join(pending.blockers)
    authorize = Mock()
    with pytest.raises(StageUnavailableError, match="pinned gateway chat"):
        execute_build(
            "demo",
            root=store.paths.root,
            input_checkpoint=checkpoint,
            analyze_input=analysis,
            ground_input=ground,
            before_stage=authorize,
        )
    authorize.assert_not_called()
    assert store.artifacts.list_ids() == before
    assert not store.paths.runtime_directory.exists()


def test_pending_ground_checks_local_configuration_before_prepare(tmp_path: Path) -> None:
    """A missing local review binding blocks publication even when analysis is configured."""
    source = tmp_path / "orders.json"
    source.write_text('{"messages":[{"role":"user","content":"Order status?"}]}')
    root = tmp_path / "absent"
    with pytest.raises(StageUnavailableError, match="Grounding gateway unavailable"):
        execute_build(
            "demo",
            root=root,
            prepare_input=PrepareInput(path=source, source="chat-json"),
            analyze_input=fixed_input(),
            ground_input=GroundInput(review_mode="advisory"),
            before_stage=Mock(side_effect=AssertionError("unexpected execution")),
        )
    assert not root.exists()


@pytest.mark.parametrize("stage", tuple(BuildStage))
def test_single_stage_has_explicit_input_dependency(tmp_path: Path, stage: BuildStage) -> None:
    """Selecting a stage does not implicitly run its predecessor."""
    plan = plan_build("support", root=tmp_path, stage=stage)
    assert len(plan.stages) == 1
    item = plan.stages[0]
    assert item.stage == stage
    previous = (
        None
        if stage == BuildStage.PREPARE
        else tuple(BuildStage)[tuple(BuildStage).index(stage) - 1]
    )
    assert item.prerequisite == previous
    if previous is not None:
        assert f"requires --input {previous.value.upper()}_CHECKPOINT" in item.blockers[0]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stage", (None, *BuildStage))
def test_execution_never_claims_completed_outputs(tmp_path: Path, stage: BuildStage | None) -> None:
    """A missing required input never creates a project or completion marker."""
    message = "requires --traces" if stage in (None, BuildStage.PREPARE) else "requires --input"
    with pytest.raises(StageUnavailableError, match=message):
        execute_build("support", root=tmp_path, stage=stage)
    assert not list(tmp_path.iterdir())


def test_analysis_rejects_wrong_domain_payload_before_dispatch(tmp_path: Path) -> None:
    """A generic checkpoint with no verified preparation cannot authorize embeddings."""
    store, reference = checkpoint(tmp_path)
    before = store.artifacts.list_ids()
    with pytest.raises(ValueError, match="not a prepared corpus"):
        plan_build(
            "support",
            root=tmp_path,
            stage=BuildStage.ANALYZE,
            input_checkpoint=reference,
            analyze_input=fixed_input(),
        )
    assert store.artifacts.list_ids() == before


def test_trace_sources_and_resume_are_mutually_exclusive(tmp_path: Path) -> None:
    """Whole-run continuation requires valid evidence and cannot also read new traces."""
    _, reference = checkpoint(tmp_path)
    with pytest.raises(ValueError, match="only a downstream stage"):
        plan_build("support", root=tmp_path, stage=BuildStage.PREPARE, input_checkpoint=reference)
    with pytest.raises(ValueError, match="not a prepared corpus"):
        plan_build(
            "support", root=tmp_path, input_checkpoint=reference, analyze_input=fixed_input()
        )
    with pytest.raises(ValueError, match="either a checkpoint"):
        plan_build(
            "support",
            root=tmp_path,
            input_checkpoint=reference,
            prepare_input=PrepareInput(path=tmp_path / "in.json", source="chat-json"),
        )
