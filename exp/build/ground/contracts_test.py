"""Check the requested simulator, family scope and planned output boundary."""

import pytest

from exp.build.ground.contracts import GroundInput


def test_ground_inputs_have_no_implicit_review_or_duplicate_scope() -> None:
    """Use explicit per-family configuration and reject invalid budgets before execution."""
    assert GroundInput().simulator_model == "deepseek-v4.1-flash-1214"
    assert GroundInput().review_mode == "disabled"
    assert GroundInput().compiler_model == GroundInput().simulator_model
    assert GroundInput().index_transitions
    assert GroundInput().compiler_reasoning_effort == "low"
    assert GroundInput(compiler_model=None).compiler_reasoning_effort is None
    assert GroundInput(compiler_model="another").compiler_reasoning_effort is None
    assert GroundInput(compiler_reasoning_effort="none").compiler_reasoning_effort == "none"
    with pytest.raises(ValueError, match="Enable the compiler"):
        GroundInput(compiler_model=None, compiler_reasoning_effort="high")
    with pytest.raises(ValueError):
        GroundInput.model_validate({"compiler_reasoning_effort": "invalid"})
    assert GroundInput(compiler_model=None).compiler_model is None
    with pytest.raises(ValueError, match="unique"):
        GroundInput(family_ids=("sales", "sales"))
    with pytest.raises(ValueError):
        GroundInput(max_usd=float("nan"))
    with pytest.raises(ValueError):
        GroundInput.model_validate({"review_mode": "other"})
