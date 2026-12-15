"""Validation of first-turn rule sets and destination names."""

import pytest
from pydantic import ValidationError

from exp.runtime.gateway.first_turn.contracts import RoutingPolicy, RoutingRule


def test_policy_requires_distinct_questions_and_destinations() -> None:
    """Each rule can be addressed independently and the policy can change the model."""
    rule = RoutingRule(model="slow", question="Is this complicated?")
    with pytest.raises(ValidationError, match="unique tag"):
        RoutingPolicy(default_model="fast", rules=(rule, rule))
    with pytest.raises(ValidationError, match="different destination"):
        RoutingPolicy(default_model="slow", rules=(rule,))
    policy = RoutingPolicy(default_model="fast", rules=(rule,))
    assert policy.models == {"fast", "slow"}


@pytest.mark.parametrize("threshold", [0, 1.1, float("nan"), float("inf")])
def test_rule_requires_a_probability(threshold: float) -> None:
    """Reject thresholds outside the supported classification range."""
    with pytest.raises(ValidationError, match="threshold"):
        RoutingRule(model="slow", question="Is this complicated?", threshold=threshold)
