"""Validation of the boundary between an evaluator and its callers."""

import pytest

from exp.eval import Judgment, Rollout, StopReason


def test_an_unexplained_failure_cannot_be_reported_as_a_trial() -> None:
    """Failures must have machine-readable attribution before being saved."""
    with pytest.raises(ValueError, match="structured error"):
        Rollout(stop_reason=StopReason.FAILURE, cost_usd=0)


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan")])
def test_reject_invalid_grades(score: float) -> None:
    """The comparison can only aggregate finite normalized scores."""
    with pytest.raises(ValueError, match="score"):
        Judgment(score=score, cost_usd=0)
