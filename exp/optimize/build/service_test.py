"""Provider-free planning, input verification, and all-stage preflight regressions."""

from pathlib import Path

import pytest

from exp.common.core.artifacts import ArtifactInput
from exp.optimize.build import service
from exp.optimize.build.contracts import BuildStage, StagePlan
from exp.optimize.build.service import execute_build, plan_build
from exp.optimize.build.stages import STAGES, Stage, StageUnavailableError


def test_plan_lists_every_stage_in_order_without_creating_project(tmp_path: Path) -> None:
    """A whole-build estimate exposes all unavailable stages and spends nothing."""
    root = tmp_path / "root"
    plan = plan_build("support", root=root)
    assert tuple(item.stage for item in plan.stages) == tuple(BuildStage)
    assert all(item.estimated_cost_usd is None and item.blockers for item in plan.stages)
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


def test_run_preflights_later_stages_before_executing_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A runnable first stage cannot start while any later stage remains unavailable."""
    calls: list[str] = []

    def ready(self: Stage, input_checkpoint: ArtifactInput | None = None) -> StagePlan:
        """Make just prepare ready to prove that the later preflight blocks its execution."""
        calls.append(self.name.value)
        return StagePlan(stage=self.name, purpose=self.purpose, prerequisite=None)

    class PreparedStage(Stage):
        """A stage whose execution is forbidden by the incomplete whole-pipeline plan."""

        def plan(self, input_checkpoint: ArtifactInput | None = None) -> StagePlan:
            """Report the first stage as available."""
            return ready(self, input_checkpoint)

        def execute(self, plan: StagePlan) -> ArtifactInput:
            """Any execution before all stages are checked is a regression."""
            pytest.fail("prepare executed before downstream availability was checked")

    first = PreparedStage(BuildStage.PREPARE, "Prepare fixture evidence", None)
    monkeypatch.setattr(service, "STAGES", (first, *STAGES[1:]))
    with pytest.raises(StageUnavailableError, match="analyze: not implemented"):
        execute_build("support", root=tmp_path)
    assert calls == ["prepare"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stage", (None, *BuildStage))
def test_execution_never_claims_completed_outputs(tmp_path: Path, stage: BuildStage | None) -> None:
    """Unavailable stages cannot produce a successful empty checkpoint sequence."""
    with pytest.raises(StageUnavailableError, match="not implemented"):
        execute_build("support", root=tmp_path, stage=stage)
    assert not list(tmp_path.iterdir())
