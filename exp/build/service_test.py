"""Build command selection, checkpoint inputs and public preflight results."""

from pathlib import Path

import pytest

from exp.build.base.checkpoints_test import checkpoint
from exp.build.base.contracts import BuildStage
from exp.build.base.errors import StageUnavailableError
from exp.build.service import execute_build, plan_build


def test_plan_lists_every_stage_in_order_without_creating_project(tmp_path: Path) -> None:
    """A whole-build estimate exposes all unavailable stages and spends nothing."""
    root = tmp_path / "root"
    plan = plan_build("support", root=root)
    assert tuple(item.stage for item in plan.stages) == tuple(BuildStage)
    assert plan.stages[0].estimated_cost_usd == 0.0
    assert plan.stages[1].estimated_cost_usd is None and not plan.stages[1].blockers
    assert all(item.estimated_cost_usd is None and item.blockers for item in plan.stages[2:])
    assert [item.input_pending for item in plan.stages] == [False, True, True, True, True]
    assert all(
        item.blockers == (f"{item.stage.value}: not implemented",) for item in plan.stages[2:]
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
        assert f"requires a completed {previous.value} checkpoint" in item.blockers
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stage", (None, *BuildStage))
def test_execution_never_claims_completed_outputs(tmp_path: Path, stage: BuildStage | None) -> None:
    """Unavailable stages cannot produce a successful empty checkpoint sequence."""
    message = {BuildStage.PREPARE: "requires --traces", BuildStage.ANALYZE: "requires --input"}.get(
        stage, "not implemented"
    )
    with pytest.raises(StageUnavailableError, match=message):
        execute_build("support", root=tmp_path, stage=stage)
    assert not list(tmp_path.iterdir())


def test_analysis_rejects_wrong_domain_payload_before_dispatch(tmp_path: Path) -> None:
    """A generic checkpoint with no verified preparation cannot authorize tagging."""
    store, reference = checkpoint(tmp_path)
    before = store.artifacts.list_ids()
    with pytest.raises(ValueError, match="not a prepared corpus"):
        plan_build("support", root=tmp_path, stage=BuildStage.ANALYZE, input_checkpoint=reference)
    assert store.artifacts.list_ids() == before


@pytest.mark.parametrize("stage", [None, BuildStage.PREPARE])
def test_trace_entry_points_do_not_accept_downstream_checkpoints(
    tmp_path: Path, stage: BuildStage | None
) -> None:
    """Whole-build and preparation entry points cannot bypass their trace-input boundary."""
    _, reference = checkpoint(tmp_path)
    with pytest.raises(ValueError, match="single downstream stage"):
        plan_build("support", root=tmp_path, stage=stage, input_checkpoint=reference)
