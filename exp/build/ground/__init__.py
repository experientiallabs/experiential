"""Declare the ground stage and its required input."""

from exp.build.contracts import BuildStage
from exp.build.stage import Stage

STAGE = Stage(
    BuildStage.GROUND,
    "Build grounded environment rules, memory and context",
    BuildStage.ANALYZE,
)
