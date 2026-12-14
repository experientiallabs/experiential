"""Register the five environment build stages in dependency order."""

from exp.build import analyze, export, ground, sample
from exp.build.contracts import BuildStage
from exp.build.prepare.service import PrepareStage
from exp.build.stage import Stage

STAGES: tuple[Stage, ...] = (
    PrepareStage(BuildStage.PREPARE, "Clean and normalize traces", None),
    analyze.STAGE,
    ground.STAGE,
    sample.STAGE,
    export.STAGE,
)
