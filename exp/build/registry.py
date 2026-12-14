"""Compose the ordered build stages and expose their concrete preview types."""

from exp.build import analyze, export, ground, sample
from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.base.interfaces import Stage
from exp.build.prepare.contracts import PrepareInput, PreparePlan
from exp.build.prepare.service import PrepareStage
from exp.common.core.artifacts import ContractModel


class BuildPlan(ContractModel):
    """Serializable previews for the registered build stages.

    Attributes:
        project: Validated local project identifier.
        stages: Ordered plans retaining concrete preview fields across JSON round trips.
    """

    project: str
    stages: tuple[PreparePlan | StagePlan, ...]


def select_stages(
    stage: BuildStage | None, *, prepare_input: PrepareInput | None
) -> tuple[Stage, ...]:
    """Bind request-local stage inputs and select one stage or the entire pipeline.

    Args:
        stage: Requested command, or None to include all registered stages.
        prepare_input: Optional local export for prepare or a whole run.

    Returns:
        Implementations in checkpoint order, ready for planning.

    Raises:
        ValueError: The selection is unknown or cannot consume a source file.
    """
    if prepare_input is not None and stage not in (None, BuildStage.PREPARE):
        raise ValueError(
            "source files are accepted only by prepare or run; select a saved checkpoint"
        )
    stages: tuple[Stage, ...] = (
        PrepareStage(prepare_input),
        analyze.STAGE,
        ground.STAGE,
        sample.STAGE,
        export.STAGE,
    )
    if stage is None:
        return stages
    for handler in stages:
        if handler.name == stage:
            return (handler,)
    raise ValueError("unknown build stage; use `exp build --help` to select a stage")
