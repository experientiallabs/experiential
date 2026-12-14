"""Contract for a build stage with its caller inputs already bound."""

from typing import Protocol

from exp.build.base.contracts import BuildStage, StagePlan
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore


class Stage(Protocol):
    """Plan and publish one stage through the shared checkpoint boundary."""

    @property
    def name(self) -> BuildStage:
        """Return the registered stage identity."""
        ...

    def plan(
        self,
        store: ProjectStore,
        *,
        input_checkpoint: ArtifactInput | None = None,
        predecessor_scheduled: bool = False,
    ) -> StagePlan:
        """Preview readiness and cost without dispatching requests or writing durable state.

        Args:
            store: Project whose saved evidence the stage may inspect.
            input_checkpoint: Verified predecessor reference when available.
            predecessor_scheduled: Whether an earlier stage will produce the missing reference.

        Returns:
            The stage's typed plan, including any blockers or pending input.
        """
        ...

    def execute(self, store: ProjectStore, plan: StagePlan) -> ArtifactInput:
        """Publish the output and return its exact completed checkpoint reference.

        Args:
            store: Project that owns the result.
            plan: This stage's executable plan bound to its verified input.

        Raises:
            ValueError: The plan cannot be executed or its inputs have changed.
        """
        ...
