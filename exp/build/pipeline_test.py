"""Pipeline regressions with independent handlers and real checkpoint handoffs."""

from dataclasses import dataclass
from pathlib import Path

import pytest

from exp.build.base.checkpoints import load_checkpoint
from exp.build.base.checkpoints_test import save_stage_checkpoint
from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.base.errors import StageUnavailableError
from exp.build.base.interfaces import Stage
from exp.build.pipeline import execute_stages, plan_stages
from exp.build.unavailable import UnavailableStage
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectConfig, ProjectStore


@dataclass(frozen=True)
class FixtureStage:
    """Publish local test evidence without inheriting production stage behavior.

    Attributes:
        name: Stage to plan and execute.
    """

    name: BuildStage

    def plan(
        self,
        store: ProjectStore,
        *,
        input_checkpoint: ArtifactInput | None = None,
        predecessor_scheduled: bool = False,
    ) -> StagePlan:
        """Leave a scheduled dependency pending until its immutable handoff exists."""
        pending = predecessor_scheduled and input_checkpoint is None
        return StagePlan(
            stage=self.name,
            purpose="Create fixture evidence",
            prerequisite=self.name.prerequisite,
            input_checkpoint=input_checkpoint,
            input_pending=pending,
            estimated_cost_usd=None if pending else 0.0,
        )

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Require an actual predecessor before publishing the next saved checkpoint."""
        assert not plan.input_pending
        if not store.exists():
            store.initialize(ProjectConfig(project_id=store.paths.project_id))
        if self.name.prerequisite is not None:
            assert plan.input_checkpoint is not None
            load_checkpoint(store.artifacts, plan.input_checkpoint, stage=self.name.prerequisite)
        return save_stage_checkpoint(store, self.name, plan.input_checkpoint)


def test_run_preflights_later_stages_before_executing_anything(tmp_path: Path) -> None:
    """A runnable first stage cannot start while any later stage remains unavailable."""
    calls: list[str] = []

    class PreparedStage(FixtureStage):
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
            return super().plan(
                store,
                input_checkpoint=input_checkpoint,
                predecessor_scheduled=predecessor_scheduled,
            )

        def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
            """Any execution before all stages are checked is a regression."""
            pytest.fail("prepare executed before downstream availability was checked")

    first = PreparedStage(BuildStage.PREPARE)
    blocked = UnavailableStage(BuildStage.ANALYZE, "Analyze fixture evidence")
    with pytest.raises(StageUnavailableError, match="analyze: not implemented"):
        execute_stages(ProjectStore(tmp_path, "support"), (first, blocked))
    assert calls == ["prepare"]
    assert not list(tmp_path.iterdir())


def test_pipeline_executes_with_verified_predecessor_handoffs(tmp_path: Path) -> None:
    """A complete pipeline plans pending inputs, then binds each actual predecessor in order."""
    stages: tuple[Stage, ...] = tuple(FixtureStage(name) for name in BuildStage)
    store = ProjectStore(tmp_path, "support")
    preview = plan_stages(store, stages)
    assert all(not item.blockers for item in preview)
    assert [item.input_pending for item in preview] == [False, True, True, True, True]
    assert not list(tmp_path.iterdir()), "whole-run planning never creates state"
    completed = execute_stages(store, stages)
    assert len(completed) == len(BuildStage)
    previous = None
    for stage, reference in zip(BuildStage, completed, strict=True):
        assert load_checkpoint(store.artifacts, reference, stage=stage).upstream == previous
        previous = reference


def test_exact_input_replan_can_stop_without_discarding_completed_stages(tmp_path: Path) -> None:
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
            if input_checkpoint is None:
                return plan
            return plan.model_copy(
                update={"blockers": ("input requires additional authorization",)}
            )

    stages = (FixtureStage(BuildStage.PREPARE), RefusingStage(BuildStage.ANALYZE))
    store = ProjectStore(tmp_path, "support")
    with pytest.raises(StageUnavailableError, match="Completed checkpoints remain available"):
        execute_stages(store, stages)
    assert store.artifacts.list_ids() == (
        "checkpoint-prepare-prepare-evidence",
        "prepare-evidence",
    )


def test_invalid_stage_order_is_refused_before_execution(tmp_path: Path) -> None:
    """The runner cannot skip the immediate predecessor of a pending stage."""
    store = ProjectStore(tmp_path, "support")
    stages = (FixtureStage(BuildStage.PREPARE), FixtureStage(BuildStage.GROUND))
    with pytest.raises(ValueError, match="checkpoint order"):
        execute_stages(store, stages)
    assert not list(tmp_path.iterdir())


def test_unexpected_output_never_reaches_the_next_stage(tmp_path: Path) -> None:
    """Reject a valid checkpoint if its output differs from the one approved at preflight."""

    class PinnedPlan(StagePlan):
        """Predict one specific output independently of any concrete stage package."""

        @property
        def planned_output_id(self) -> str:
            """Return an identity that differs from the fixture writer's actual output."""
            return "expected-evidence"

    class MismatchedStage(FixtureStage):
        """Publish a well-formed checkpoint for a different artifact."""

        def plan(
            self,
            store: ProjectStore,
            *,
            input_checkpoint: ArtifactInput | None = None,
            predecessor_scheduled: bool = False,
        ) -> PinnedPlan:
            """Pin the first stage's expected output in both planning passes."""
            return PinnedPlan(stage=self.name, purpose="Pin fixture evidence", prerequisite=None)

    store = ProjectStore(tmp_path, "support")
    stages = (MismatchedStage(BuildStage.PREPARE), FixtureStage(BuildStage.ANALYZE))
    with pytest.raises(ValueError, match="stage output differs from its planned identity"):
        execute_stages(store, stages)
    assert not store.artifacts.exists("analyze-evidence")


def test_permissive_stage_cannot_run_without_its_predecessor(tmp_path: Path) -> None:
    """Fail before execution even when a downstream handler forgets to report a blocker."""
    store = ProjectStore(tmp_path, "support")
    with pytest.raises(ValueError, match="requires a completed prepare checkpoint"):
        execute_stages(store, (FixtureStage(BuildStage.ANALYZE),))
    assert not store.exists()


@pytest.mark.parametrize("substitution", [1, 2])
def test_exact_predecessor_cannot_be_substituted_in_either_plan(
    tmp_path: Path, substitution: int
) -> None:
    """Reject an altered input from the initial or exact plan before running the handler."""
    store = ProjectStore(tmp_path, "support")
    store.initialize(ProjectConfig(project_id="support"))
    first = save_stage_checkpoint(store, BuildStage.PREPARE, None)
    second = save_stage_checkpoint(store, BuildStage.PREPARE, None, output_id="alternative")
    calls = 0

    class SubstitutingStage(FixtureStage):
        """Plan against another valid checkpoint during the selected planning call."""

        def plan(
            self,
            store: ProjectStore,
            *,
            input_checkpoint: ArtifactInput | None = None,
            predecessor_scheduled: bool = False,
        ) -> StagePlan:
            """Replace the chosen checkpoint on exactly one call."""
            nonlocal calls
            calls += 1
            assert input_checkpoint == first
            return super().plan(
                store, input_checkpoint=second if calls == substitution else input_checkpoint
            )

        def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
            """A substituted input must stop the runner before dispatch."""
            pytest.fail("stage ran with a different input from the requested predecessor")

    with pytest.raises(ValueError, match="exact completed input checkpoint"):
        execute_stages(store, (SubstitutingStage(BuildStage.ANALYZE),), input_checkpoint=first)
    assert calls == substitution
