"""Declare the sample stage and its required input."""

from exp.build.base.contracts import BuildStage
from exp.build.unavailable import UnavailableStage

STAGE = UnavailableStage(BuildStage.SAMPLE, "Construct and validate tasks and rubrics")
