"""Explicit stage registry and unavailable implementations for the build command."""

from dataclasses import dataclass

from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore
from exp.optimize.build.contracts import BuildStage, StagePlan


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


STAGES = (
    Stage(BuildStage.PREPARE, "Clean and normalize traces", None),
    Stage(BuildStage.ANALYZE, "Tag traces and describe shared environments", BuildStage.PREPARE),
    Stage(
        BuildStage.GROUND,
        "Build grounded environment rules, memory and context",
        BuildStage.ANALYZE,
    ),
    Stage(BuildStage.SAMPLE, "Construct and validate tasks and rubrics", BuildStage.GROUND),
    Stage(BuildStage.EXPORT, "Export runnable Harbor task packages", BuildStage.SAMPLE),
)
