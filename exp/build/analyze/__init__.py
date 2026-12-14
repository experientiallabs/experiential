"""Declare the analyze stage and its required input."""

from exp.build.contracts import BuildStage
from exp.build.stage import Stage

STAGE = Stage(BuildStage.ANALYZE, "Tag traces and describe shared environments", BuildStage.PREPARE)
