"""Shared provider-free build planning and fail-closed execution for CLI and Python callers."""

from dataclasses import replace
from pathlib import Path

from exp.build.checkpoints import load_checkpoint
from exp.build.contracts import BuildPlan, BuildStage
from exp.build.prepare.contracts import PrepareInput
from exp.build.prepare.service import PrepareStage
from exp.build.stage import Stage, StageUnavailableError
from exp.build.stages import STAGES
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore


def plan_build(
    project: str,
    *,
    root: Path,
    stage: BuildStage | None = None,
    input_checkpoint: ArtifactInput | None = None,
    prepare_input: PrepareInput | None = None,
) -> BuildPlan:
    """Preview one stage or the complete pipeline without authorizing or performing work.

    Args:
        project: Local project identifier, validated even when no project exists.
        root: Artifact root, never initialized by planning.
        stage: Selected stage, or None for the entire pipeline.
        input_checkpoint: Optional exact predecessor for a single downstream stage.
        prepare_input: Explicit local file and source format for prepare or the full run.

    Returns:
        Ordered stage previews with explicit blockers and unavailable cost estimates.

    Raises:
        ValueError: The project or supplied checkpoint is invalid.
    """
    store = ProjectStore(root, project)
    selected = _selected_stages(stage, prepare_input)
    if not selected:
        raise ValueError("unknown build stage; use `exp build --help` to select a stage")
    if input_checkpoint is not None:
        prerequisite = selected[0].prerequisite
        if stage is None or prerequisite is None:
            raise ValueError("only a single downstream stage accepts an input checkpoint")
        load_checkpoint(store.artifacts, input_checkpoint, stage=prerequisite)
    return BuildPlan(
        project=project,
        stages=tuple(
            item.plan(
                store,
                input_checkpoint=input_checkpoint,
                predecessor_scheduled=stage is None and index > 0,
            )
            for index, item in enumerate(selected)
        ),
    )


def execute_build(
    project: str,
    *,
    root: Path,
    stage: BuildStage | None = None,
    input_checkpoint: ArtifactInput | None = None,
    prepare_input: PrepareInput | None = None,
) -> tuple[ArtifactInput, ...]:
    """Preflight every selected stage before allowing any stage execution.

    Args:
        project: Local project identifier.
        root: Artifact root.
        stage: Selected stage, or None to run the complete pipeline.
        input_checkpoint: Optional exact predecessor for a single downstream stage.
        prepare_input: Explicit local file and source format for prepare or the full run.

    Returns:
        Completed checkpoint references in stage order when execution is available.

    Raises:
        StageUnavailableError: Initial preflight blocks all execution, or a stage's exact-input
            preview blocks further work after earlier checkpoints have completed.
        ValueError: A supplied project or checkpoint is invalid.
    """
    plan = plan_build(
        project,
        root=root,
        stage=stage,
        input_checkpoint=input_checkpoint,
        prepare_input=prepare_input,
    )
    blockers = tuple(reason for item in plan.stages for reason in item.blockers)
    if blockers:
        raise StageUnavailableError(
            "Build cannot start: " + "; ".join(blockers) + ". "
            "No work was started. Use `exp build --help` to inspect the stage commands."
        )
    selected = {item.name: item for item in _selected_stages(stage, prepare_input)}
    store = ProjectStore(root, project)
    previous = input_checkpoint
    completed: list[ArtifactInput] = []
    for item in plan.stages:
        handler = selected[item.stage]
        # Downstream cost and readiness can only become exact once its input is saved.
        current = handler.plan(store, input_checkpoint=previous)
        if item.prepare is not None and (
            current.prepare is None or current.prepare.output_id != item.prepare.output_id
        ):
            raise ValueError(
                "prepare source or policy changed during preflight; inspect a new dry run and retry"
            )
        if current.blockers:
            raise StageUnavailableError(
                f"Build stopped before {item.stage.value}: "
                + "; ".join(current.blockers)
                + ". Completed checkpoints remain available for reuse."
            )
        if current.input_pending or current.input_checkpoint != previous:
            raise ValueError("stage execution requires its exact completed input checkpoint")
        reference = handler.execute(store, current)
        checkpoint = load_checkpoint(store.artifacts, reference, stage=item.stage)
        if checkpoint.upstream != previous:
            raise ValueError("stage output names a different upstream checkpoint")
        completed.append(reference)
        previous = reference
    return tuple(completed)


def _selected_stages(
    stage: BuildStage | None, prepare_input: PrepareInput | None
) -> tuple[Stage, ...]:
    """Bind explicit preparation input without changing registry instances or downstream stages."""
    if prepare_input is not None and stage not in (None, BuildStage.PREPARE):
        raise ValueError(
            "source files are accepted only by prepare or run; select a saved checkpoint"
        )
    return tuple(
        replace(item, prepare_input=prepare_input) if isinstance(item, PrepareStage) else item
        for item in STAGES
        if stage is None or item.name == stage
    )
