"""Public build entry points binding project and command inputs to the shared pipeline."""

from collections.abc import Callable
from pathlib import Path

from exp.build.analyze.contracts import AnalyzeInput, AnalyzePreview
from exp.build.base.checkpoints import CHECKPOINT_PATH
from exp.build.base.contracts import BuildStage, StageCheckpoint, StagePlan
from exp.build.export.contracts import ExportInput
from exp.build.ground.contracts import GroundInput
from exp.build.ground.session import grounding_session
from exp.build.pipeline import execute_stages, plan_stages
from exp.build.prepare.contracts import PreparationInput
from exp.build.prepare.service import preparation_session
from exp.build.registry import BuildPlan, select_stages
from exp.build.sample.contracts import SampleInput
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore


def _resume_after(
    store: ProjectStore,
    stage: BuildStage | None,
    checkpoint: ArtifactInput | None,
    sources: PreparationInput | None,
) -> BuildStage | None:
    """Determine the suffix to plan, leaving exact digest verification to the pipeline."""
    if stage is not None or checkpoint is None:
        return None
    if sources is not None:
        raise ValueError("Choose either a checkpoint or a preparation source to run a build.")
    return StageCheckpoint.model_validate_json(
        store.artifacts.read_bytes(checkpoint.artifact_id, CHECKPOINT_PATH)
    ).stage


def plan_build(
    project: str,
    *,
    root: Path,
    stage: BuildStage | None = None,
    input_checkpoint: ArtifactInput | None = None,
    prepare_input: PreparationInput | None = None,
    ground_input: GroundInput | None = None,
    sample_input: SampleInput | None = None,
    export_input: ExportInput | None = None,
    analyze_input: AnalyzeInput | None = None,
) -> BuildPlan:
    """Preview one stage or the complete pipeline without authorizing or performing work.

    Args:
        project: Local project identifier, validated even when no project exists.
        root: Artifact root, never initialized by planning.
        stage: Selected stage, or None for the entire pipeline.
        input_checkpoint: Exact predecessor for one stage or the rest of a build.
        prepare_input: Local exports, scoped capture or project import to prepare.
        ground_input: Explicit ground settings.
        sample_input: Explicit sample settings.
        export_input: Explicit export settings.
        analyze_input: Typed gateway and discovery options for analyze or a whole run.

    Returns:
        Ordered stage previews with explicit blockers and unavailable cost estimates.

    Raises:
        ValueError: The project or supplied checkpoint is invalid.
    """
    store = ProjectStore(root, project)
    stages = select_stages(
        stage,
        prepare_input=prepare_input,
        resume_after=_resume_after(store, stage, input_checkpoint, prepare_input),
        ground_input=ground_input,
        sample_input=sample_input,
        export_input=export_input,
        analyze_input=analyze_input,
    )
    return BuildPlan(
        project=project,
        stages=plan_stages(store, stages, input_checkpoint=input_checkpoint),
    )


def execute_build(
    project: str,
    *,
    root: Path,
    stage: BuildStage | None = None,
    input_checkpoint: ArtifactInput | None = None,
    prepare_input: PreparationInput | None = None,
    ground_input: GroundInput | None = None,
    sample_input: SampleInput | None = None,
    export_input: ExportInput | None = None,
    analyze_input: AnalyzeInput | None = None,
    before_stage: Callable[[StagePlan], None] | None = None,
    after_stage: Callable[[BuildStage, ArtifactInput], None] | None = None,
    approved_analysis: AnalyzePreview | None = None,
) -> tuple[ArtifactInput, ...]:
    """Preflight every selected stage before allowing any stage execution.

    Args:
        project: Local project identifier.
        root: Artifact root.
        stage: Selected stage, or None to run the complete pipeline.
        input_checkpoint: Exact predecessor for one stage or the rest of a build.
        prepare_input: Local exports, scoped capture or project import to prepare.
        ground_input: Explicit ground settings.
        sample_input: Explicit sample settings.
        export_input: Explicit export settings.
        analyze_input: Typed gateway and discovery options for analyze or a whole run.
        before_stage: Inspect and authorize the exact executable plan before each stage.
        after_stage: Observe each verified checkpoint immediately after publication.
        approved_analysis: Exact standalone preview reviewed before authorizing spend.

    Returns:
        Completed checkpoint references in stage order when execution is available.

    Raises:
        StageUnavailableError: Initial preflight blocks all execution, or a stage's exact-input
            preview blocks further work after earlier checkpoints have completed.
        ValueError: A supplied project or checkpoint is invalid.
    """
    store = ProjectStore(root, project)
    stages = select_stages(
        stage,
        prepare_input=prepare_input,
        resume_after=_resume_after(store, stage, input_checkpoint, prepare_input),
        ground_input=ground_input,
        sample_input=sample_input,
        export_input=export_input,
        analyze_input=analyze_input,
        approved_analysis=approved_analysis,
    )
    with preparation_session(), grounding_session():
        return execute_stages(
            store,
            stages,
            input_checkpoint=input_checkpoint,
            before_stage=before_stage,
            after_stage=after_stage,
        )
