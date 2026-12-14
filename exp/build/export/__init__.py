"""Declare the export stage and its required input."""

from exp.build.contracts import BuildStage
from exp.build.stage import Stage

STAGE = Stage(BuildStage.EXPORT, "Export runnable Harbor task packages", BuildStage.SAMPLE)
