"""Exercise validation and public planning contract serialization."""

import pytest
from pydantic import ValidationError

from exp.build.analyze.contracts import AnalysisPolicy, AnalyzeInput
from exp.build.analyze.tests.support import fixed_input


def test_semantic_policy_is_independent_of_credentials_and_caps() -> None:
    """Changing a hard spending limit never changes the selected evidence policy."""
    inputs = fixed_input()
    limited = inputs.model_copy(update={"max_usd": 0.05})
    assert limited.policy == inputs.policy
    assert AnalysisPolicy.model_validate_json(limited.policy.model_dump_json()) == inputs.policy
    assert limited.gateway.key_env not in limited.policy.model_dump_json()
    for value in (-1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            AnalyzeInput(max_usd=value)
