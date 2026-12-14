"""Provider-free planning, input verification, and all-stage preflight regressions."""

from pathlib import Path

import pytest

from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectConfig, ProjectStore
from exp.optimize.build import service
from exp.optimize.build.checkpoints import load_checkpoint
from exp.optimize.build.checkpoints_test import save_stage_checkpoint
from exp.optimize.build.contracts import BuildStage, StagePlan
from exp.optimize.build.service import execute_build, plan_build
from exp.optimize.build.stages import STAGES, Stage, StageUnavailableError


def test_plan_lists_every_stage_in_order_without_creating_project(tmp_path: Path) -> None:
    """A whole-build estimate exposes all unavailable stages and spends nothing."""
    root = tmp_path / "root"
    plan = plan_build("support", root=root)
    assert tuple(item.stage for item in plan.stages) == tuple(BuildStage)
    assert plan.stages[0].estimated_cost_usd == 0.0
    assert all(item.estimated_cost_usd is None and item.blockers for item in plan.stages[1:])
    assert [item.input_pending for item in plan.stages] == [False, True, True, True, True]
    assert all(
        item.blockers == (f"{item.stage.value}: not implemented",) for item in plan.stages[1:]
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


def test_run_preflights_later_stages_before_executing_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A runnable first stage cannot start while any later stage remains unavailable."""
    calls: list[str] = []

    class PreparedStage(Stage):
        """A stage whose execution is forbidden by the incomplete whole-pipeline plan."""

        def plan(
            self,
            store: ProjectStore,
            *,
            input_checkpoint: ArtifactInput | None = None,
            predecessor_scheduled: bool = False,
        ) -> StagePlan:
            """Report the first stage as available."""
            calls.append(self.name.value)
            return StagePlan(stage=self.name, purpose=self.purpose, prerequisite=None)

        def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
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
    message = "requires --traces" if stage == BuildStage.PREPARE else "not implemented"
    with pytest.raises(StageUnavailableError, match=message):
        execute_build("support", root=tmp_path, stage=stage)
    assert not list(tmp_path.iterdir())


class FixtureStage(Stage):
    """Runnable local evidence writer for exercising the shared pipeline's handoffs."""

    def plan(
        self,
        store: ProjectStore,
        *,
        input_checkpoint: ArtifactInput | None = None,
        predecessor_scheduled: bool = False,
    ) -> StagePlan:
        """Keep dependency checks while allowing this deterministic test implementation."""
        plan = super().plan(
            store,
            input_checkpoint=input_checkpoint,
            predecessor_scheduled=predecessor_scheduled,
        )
        return plan.model_copy(
            update={
                "blockers": tuple(
                    reason for reason in plan.blockers if "not implemented" not in reason
                ),
                "estimated_cost_usd": None if plan.input_pending else 0.0,
            }
        )

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Require an actual predecessor before publishing the next saved checkpoint."""
        assert not plan.input_pending
        if not store.exists():
            store.initialize(ProjectConfig(project_id=store.paths.project_id))
        if self.prerequisite is not None:
            assert plan.input_checkpoint is not None
            load_checkpoint(store.artifacts, plan.input_checkpoint, stage=self.prerequisite)
        return save_stage_checkpoint(store, self.name, plan.input_checkpoint)


def test_pipeline_executes_with_verified_predecessor_handoffs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A complete pipeline plans pending inputs, then binds each actual predecessor in order."""
    monkeypatch.setattr(
        service,
        "STAGES",
        tuple(FixtureStage(item.name, item.purpose, item.prerequisite) for item in STAGES),
    )
    preview = plan_build("support", root=tmp_path)
    assert all(not item.blockers for item in preview.stages)
    assert not list(tmp_path.iterdir()), "whole-run planning never creates state"
    completed = execute_build("support", root=tmp_path)
    assert len(completed) == len(BuildStage)
    store = ProjectStore(tmp_path, "support")
    previous = None
    for stage, reference in zip(BuildStage, completed, strict=True):
        assert load_checkpoint(store.artifacts, reference, stage=stage).upstream == previous
        previous = reference


def test_exact_input_replan_can_stop_without_discarding_completed_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A downstream refusal discovered from saved inputs preserves its completed predecessor."""

    class RefusingStage(FixtureStage):
        """A stage whose exact input requires work its preview could not approve."""

        def plan(
            self,
            store: ProjectStore,
            *,
            input_checkpoint: ArtifactInput | None = None,
            predecessor_scheduled: bool = False,
        ) -> StagePlan:
            """Permit scheduling, then refuse the actual input before execution."""
            plan = super().plan(
                store,
                input_checkpoint=input_checkpoint,
                predecessor_scheduled=predecessor_scheduled,
            )
            return (
                plan
                if input_checkpoint is None
                else plan.model_copy(
                    update={
                        "blockers": ("input requires additional authorization",),
                    }
                )
            )

    monkeypatch.setattr(
        service,
        "STAGES",
        (
            FixtureStage(BuildStage.PREPARE, "prepare", None),
            RefusingStage(BuildStage.ANALYZE, "analyze", BuildStage.PREPARE),
        ),
    )
    with pytest.raises(StageUnavailableError, match="Completed checkpoints remain available"):
        execute_build("support", root=tmp_path)
    assert ProjectStore(tmp_path, "support").artifacts.list_ids() == (
        "checkpoint-prepare-prepare-evidence",
        "prepare-evidence",
    )
