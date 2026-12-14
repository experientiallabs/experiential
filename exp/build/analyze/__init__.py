"""Declare the analyze stage and its required input."""

from exp.build.base.contracts import BuildStage
from exp.build.unavailable import UnavailableStage

STAGE = UnavailableStage(BuildStage.ANALYZE, "Tag traces and describe shared environments")
