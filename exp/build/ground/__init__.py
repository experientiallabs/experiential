"""Declare the ground stage and its required input."""

from exp.build.base.contracts import BuildStage
from exp.build.unavailable import UnavailableStage

STAGE = UnavailableStage(
    BuildStage.GROUND,
    "Build grounded environment rules, memory and context",
)
