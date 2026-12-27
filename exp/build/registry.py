"""Compose the ordered build stages and expose their concrete preview types."""

from exp.build.analyze.contracts import AnalyzeInput, AnalyzePlan, AnalyzePreview
from exp.build.analyze.service import AnalyzeStage
from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.base.interfaces import Stage
from exp.build.export.contracts import ExportInput, ExportPlan
from exp.build.export.service import ExportStage
from exp.build.ground.contracts import GroundInput, GroundPlan
from exp.build.ground.service import GroundStage
from exp.build.prepare.contracts import PreparationInput, PreparePlan
from exp.build.prepare.service import PrepareStage
from exp.build.sample.contracts import SampleInput, SamplePlan
from exp.build.sample.service import SampleStage
from exp.common.core.artifacts import ContractModel


class BuildPlan(ContractModel):
    """Serializable previews for the registered build stages.

    Attributes:
        project: Validated local project identifier.
        stages: Ordered plans retaining concrete preview fields across JSON round trips.
    """

    project: str
    stages: tuple[PreparePlan | AnalyzePlan | GroundPlan | SamplePlan | ExportPlan | StagePlan, ...]


def select_stages(
    stage: BuildStage | None,
    *,
    prepare_input: PreparationInput | None,
    analyze_input: AnalyzeInput | None = None,
    ground_input: GroundInput | None = None,
    sample_input: SampleInput | None = None,
    export_input: ExportInput | None = None,
    resume_after: BuildStage | None = None,
    approved_analysis: AnalyzePreview | None = None,
) -> tuple[Stage, ...]:
    """Bind request-local stage inputs and select one stage or the entire pipeline.

    Args:
        stage: Requested command, or None to include all registered stages.
        prepare_input: Local exports, scoped capture or project import to prepare.
        analyze_input: Typed analysis settings.
        ground_input: Explicit ground settings.
        sample_input: Explicit sample settings.
        export_input: Explicit export settings.
        resume_after: A completed predecessor when continuing a whole build.
        approved_analysis: Exact preview for standalone analysis.

    Returns:
        Implementations in checkpoint order, ready for planning.

    Raises:
        ValueError: The selection is unknown or cannot consume a preparation input.
    """
    if prepare_input is not None and stage not in (None, BuildStage.PREPARE):
        raise ValueError(
            "preparation inputs are accepted only by prepare or run; select a saved checkpoint"
        )
    if analyze_input is not None and stage not in (None, BuildStage.ANALYZE):
        raise ValueError("Analysis settings apply only to analyze or run.")
    if ground_input is not None and stage not in (None, BuildStage.GROUND):
        raise ValueError("Ground settings apply only to ground or run.")
    if sample_input is not None and stage not in (None, BuildStage.SAMPLE):
        raise ValueError("Sample settings apply only to sample or run.")
    if export_input is not None and stage not in (None, BuildStage.EXPORT):
        raise ValueError("Export settings apply only to export or run.")
    if (
        stage is None
        and resume_after != BuildStage.SAMPLE
        and sample_input is not None
        and sample_input.authoring is None
        and sample_input.include_recorded
    ):
        raise ValueError(
            "Export requires authored tasks. Enable Sample authoring for a full build "
            "or use exp build sample --selection-only to stop at candidates."
        )
    if approved_analysis is not None and stage != BuildStage.ANALYZE:
        raise ValueError("An analysis preview authorizes only standalone analysis.")
    stages: tuple[Stage, ...] = (
        PrepareStage(prepare_input),
        AnalyzeStage(analyze_input, approved_analysis),
        GroundStage(ground_input),
        SampleStage(sample_input),
        ExportStage(export_input),
    )
    if resume_after is not None:
        if stage is not None or resume_after == BuildStage.EXPORT:
            raise ValueError("Choose an intermediate checkpoint to continue the pipeline.")
        stages = stages[tuple(BuildStage).index(resume_after) + 1 :]
    if stage is None:
        return stages
    for handler in stages:
        if handler.name == stage:
            return (handler,)
    raise ValueError("unknown build stage; use `exp build --help` to select a stage")
