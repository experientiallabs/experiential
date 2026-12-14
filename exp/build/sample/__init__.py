"""Declare the sample stage and its required input."""

from exp.build.contracts import BuildStage
from exp.build.stage import Stage

STAGE = Stage(BuildStage.SAMPLE, "Construct and validate tasks and rubrics", BuildStage.GROUND)
