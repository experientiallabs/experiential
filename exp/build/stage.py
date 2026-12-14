"""Build stage planning and the default unavailable behavior."""

from dataclasses import dataclass

from exp.build.contracts import BuildStage, StagePlan
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore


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
