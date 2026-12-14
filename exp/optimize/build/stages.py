"""Explicit stage registry and unavailable implementations for the build command."""

from dataclasses import dataclass

from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore
from exp.optimize.build.contracts import BuildStage, StagePlan
from exp.optimize.build.prepare import execute_prepare, plan_prepare
from exp.optimize.build.prepare_contracts import PrepareInput


class StageUnavailableError(ValueError):
    """The selected build stage has no executable implementation."""


@dataclass(frozen=True)
class Stage:
    """One stage's preview and execution boundary.

    Attributes:
        name: Stable stage command name.
        purpose: Output the stage is responsible for constructing.
        prerequisite: Required predecessor, or None for prepare.
    """

    name: BuildStage
    purpose: str
    prerequisite: BuildStage | None

    def plan(
        self,
        store: ProjectStore,
        *,
        input_checkpoint: ArtifactInput | None = None,
        predecessor_scheduled: bool = False,
    ) -> StagePlan:
        """Describe stage readiness without estimating unavailable work or writing state.

        Args:
            store: Project whose saved evidence a stage can inspect.
            input_checkpoint: Exact saved predecessor, if already available.
            predecessor_scheduled: Whether the full run will produce the predecessor first.
        """
        blockers = [f"{self.name.value}: not implemented"]
        pending = (
            self.prerequisite is not None and predecessor_scheduled and input_checkpoint is None
        )
        if self.prerequisite is not None and input_checkpoint is None and not pending:
            blockers.append(f"requires a completed {self.prerequisite.value} checkpoint")
        return StagePlan(
            stage=self.name,
            purpose=self.purpose,
            prerequisite=self.prerequisite,
            input_checkpoint=input_checkpoint,
            input_pending=pending,
            blockers=tuple(blockers),
        )

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Refuse execution without making provider calls or publishing completed output."""
        raise StageUnavailableError(
            f"Build stage {self.name.value} is not implemented. "
            "No work was started. Use `exp build --help` to inspect the stage commands."
        )


@dataclass(frozen=True)
class PrepareStage(Stage):
    """Executable provider-free preparation stage with explicit file selection.

    Attributes:
        prepare_input: Explicit source file and format; absence is an actionable blocker.
    """

    prepare_input: PrepareInput | None = None

    def plan(
        self,
        store: ProjectStore,
        *,
        input_checkpoint: ArtifactInput | None = None,
        predecessor_scheduled: bool = False,
    ) -> StagePlan:
        """Parse locally and report preparation counts, exclusions, cost and verified reuse."""
        if self.prepare_input is None:
            return StagePlan(
                stage=self.name,
                purpose=self.purpose,
                prerequisite=None,
                estimated_cost_usd=0.0,
                blockers=(
                    "prepare requires --traces FILE and --source FORMAT; "
                    "use exp build prepare --help",
                ),
            )
        preview = plan_prepare(store, self.prepare_input)
        return StagePlan(
            stage=self.name,
            purpose=self.purpose,
            prerequisite=None,
            estimated_cost_usd=0.0,
            prepare=preview,
            blockers=()
            if preview.report.accepted_traces
            else ("prepare has no accepted traces; fix the reported exclusions and export again",),
        )

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Publish only the exact locally previewed and sanitized evidence."""
        if self.prepare_input is None or plan.prepare is None:
            raise ValueError(
                "prepare requires explicit parsed source inputs; preview the source first"
            )
        return execute_prepare(store, self.prepare_input, plan.prepare)


STAGES = (
    PrepareStage(BuildStage.PREPARE, "Clean and normalize traces", None),
    Stage(BuildStage.ANALYZE, "Tag traces and describe shared environments", BuildStage.PREPARE),
    Stage(
        BuildStage.GROUND,
        "Build grounded environment rules, memory and context",
        BuildStage.ANALYZE,
    ),
    Stage(BuildStage.SAMPLE, "Construct and validate tasks and rubrics", BuildStage.GROUND),
    Stage(BuildStage.EXPORT, "Export runnable Harbor task packages", BuildStage.SAMPLE),
)
