"""Shared provider-free build planning and fail-closed execution for CLI and Python callers."""

from pathlib import Path

from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore
from exp.common.project.paths import ProjectPaths
from exp.optimize.build.checkpoints import load_checkpoint
from exp.optimize.build.contracts import BuildPlan, BuildStage
from exp.optimize.build.stages import STAGES, StageUnavailableError


def plan_build(
    project: str,
    *,
    root: Path,
    stage: BuildStage | None = None,
    input_checkpoint: ArtifactInput | None = None,
) -> BuildPlan:
    """Preview one stage or the complete pipeline without authorizing or performing work.

    Args:
        project: Local project identifier, validated even when no project exists.
        root: Artifact root, never initialized by planning.
        stage: Selected stage, or None for the entire pipeline.
        input_checkpoint: Optional exact predecessor for a single downstream stage.

    Returns:
        Ordered stage previews with explicit blockers and unavailable cost estimates.

    Raises:
        ValueError: The project or supplied checkpoint is invalid.
    """
    ProjectPaths(root, project)
    selected = tuple(item for item in STAGES if stage is None or item.name == stage)
    if not selected:
        raise ValueError("unknown build stage; use `exp build --help` to select a stage")
    if input_checkpoint is not None:
        prerequisite = selected[0].prerequisite
        if stage is None or prerequisite is None:
            raise ValueError("only a single downstream stage accepts an input checkpoint")
        load_checkpoint(ProjectStore(root, project).artifacts, input_checkpoint, stage=prerequisite)
    return BuildPlan(
        project=project,
        stages=tuple(item.plan(input_checkpoint) for item in selected),
    )


def execute_build(
    project: str,
    *,
    root: Path,
    stage: BuildStage | None = None,
    input_checkpoint: ArtifactInput | None = None,
) -> tuple[ArtifactInput, ...]:
    """Preflight every selected stage before allowing any stage execution.

    Args:
        project: Local project identifier.
        root: Artifact root.
        stage: Selected stage, or None to run the complete pipeline.
        input_checkpoint: Optional exact predecessor for a single downstream stage.

    Returns:
        Completed checkpoint references in stage order when execution is available.

    Raises:
        StageUnavailableError: Any selected stage is blocked. Nothing executes or saves.
        ValueError: A supplied project or checkpoint is invalid.
    """
    plan = plan_build(project, root=root, stage=stage, input_checkpoint=input_checkpoint)
    blockers = tuple(reason for item in plan.stages for reason in item.blockers)
    if blockers:
        raise StageUnavailableError(
            "Build cannot start: " + "; ".join(blockers) + ". "
            "No work was started. Use `exp build --help` to inspect the stage commands."
        )
    selected = {item.name: item for item in STAGES}
    return tuple(selected[item.stage].execute(item) for item in plan.stages)
