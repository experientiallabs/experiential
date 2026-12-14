"""Stage implementation for commands without an executable handler."""

from dataclasses import dataclass

from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.base.errors import StageUnavailableError
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore


@dataclass(frozen=True)
class UnavailableStage:
    """A stage that reports pending prerequisites and always refuses execution.

    Attributes:
        name: Stable stage command name.
        purpose: Output the stage is responsible for constructing.
    """

    name: BuildStage
    purpose: str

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
        previous = self.name.prerequisite
        pending = previous is not None and predecessor_scheduled and input_checkpoint is None
        if previous is not None and input_checkpoint is None and not pending:
            blockers.append(f"requires a completed {previous.value} checkpoint")
        return StagePlan(
            stage=self.name,
            purpose=self.purpose,
            prerequisite=previous,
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
