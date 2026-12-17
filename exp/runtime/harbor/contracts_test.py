"""Trial receipt invariants for external executors."""

import pytest

from exp.runtime.harbor.contracts import TrialResult


@pytest.mark.parametrize("value", [True, -1, 1.2, float("nan"), None])
def test_validate_reward(value: float | None) -> None:
    """A completed task must carry a real bounded score."""
    with pytest.raises(ValueError):
        TrialResult(status="scored", reward=value)
    with pytest.raises(ValueError):
        TrialResult(status="unscored", error_code="unknown", reward=0)
    assert TrialResult(status="scored", reward=0).reward == 0
