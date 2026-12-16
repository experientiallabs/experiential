"""Check the requested simulator, family scope and planned output boundary."""

import pytest

from exp.build.ground.contracts import GroundInput


def test_ground_inputs_have_no_implicit_review_or_duplicate_scope() -> None:
    """Use explicit per-family configuration and reject invalid budgets before execution."""
    assert GroundInput().simulator_model == "deepseek-v4.1-flash-1214-uncensored"
    assert GroundInput().review_mode == "disabled"
    with pytest.raises(ValueError, match="unique"):
        GroundInput(family_ids=("sales", "sales"))
    with pytest.raises(ValueError):
        GroundInput(max_usd=float("nan"))
    with pytest.raises(ValueError):
        GroundInput.model_validate({"review_mode": "other"})
