"""Explicit stage registry and unavailable implementations for the build command."""

from dataclasses import dataclass

from exp.common.core.artifacts import ArtifactInput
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

    def plan(self, input_checkpoint: ArtifactInput | None = None) -> StagePlan:
        """Describe unavailable work without estimating costs or writing checkpoints."""
        blockers = [f"{self.name.value}: not implemented"]
        if self.prerequisite is not None and input_checkpoint is None:
            blockers.append(f"requires a completed {self.prerequisite.value} checkpoint")
        return StagePlan(
            stage=self.name,
            purpose=self.purpose,
            prerequisite=self.prerequisite,
            input_checkpoint=input_checkpoint,
            blockers=tuple(blockers),
        )

    def execute(self, plan: StagePlan) -> ArtifactInput:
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
