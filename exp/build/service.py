"""Public build entry points binding project and command inputs to the shared pipeline."""

from pathlib import Path

from exp.build.analyze.contracts import AnalyzeInput, AnalyzePreview
from exp.build.base.contracts import BuildStage
from exp.build.pipeline import execute_stages, plan_stages
from exp.build.prepare.contracts import PrepareInput
from exp.build.registry import BuildPlan, select_stages
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore


def plan_build(
    project: str,
    *,
    root: Path,
    stage: BuildStage | None = None,
    input_checkpoint: ArtifactInput | None = None,
    prepare_input: PrepareInput | None = None,
    analyze_input: AnalyzeInput | None = None,
) -> BuildPlan:
    """Preview one stage or the complete pipeline without authorizing or performing work.

    Args:
        project: Local project identifier, validated even when no project exists.
        root: Artifact root, never initialized by planning.
        stage: Selected stage, or None for the entire pipeline.
        input_checkpoint: Optional exact predecessor for a single downstream stage.
        prepare_input: Explicit local file and source format for prepare or the full run.
        analyze_input: Typed gateway and discovery options for analyze or a whole run.

    Returns:
        Ordered stage previews with explicit blockers and unavailable cost estimates.

    Raises:
        ValueError: The project or supplied checkpoint is invalid.
    """
    store = ProjectStore(root, project)
    stages = select_stages(stage, prepare_input=prepare_input, analyze_input=analyze_input)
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
    prepare_input: PrepareInput | None = None,
    analyze_input: AnalyzeInput | None = None,
    approved_analysis: AnalyzePreview | None = None,
) -> tuple[ArtifactInput, ...]:
    """Preflight every selected stage before allowing any stage execution.

    Args:
        project: Local project identifier.
        root: Artifact root.
        stage: Selected stage, or None to run the complete pipeline.
        input_checkpoint: Optional exact predecessor for a single downstream stage.
        prepare_input: Explicit local file and source format for prepare or the full run.
        analyze_input: Typed gateway and discovery options for analyze or a whole run.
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
        analyze_input=analyze_input,
        approved_analysis=approved_analysis,
    )
    return execute_stages(store, stages, input_checkpoint=input_checkpoint)
