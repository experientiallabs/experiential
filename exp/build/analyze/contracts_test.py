"""Exercise validation and public planning contract serialization."""

import pytest
from pydantic import ValidationError

from exp.build.analyze.contracts import AnalysisPolicy, AnalyzeInput
from exp.build.analyze.tests.support import fixed_input


def test_default_ambiguity_is_limited_to_fresh_state_scoring() -> None:
    """Keep explicit binary choices and saved evidence stable through serialization."""
    band = (0.25, 0.75)
    assert AnalyzeInput().state_ambiguity == AnalyzeInput().policy.state_ambiguity == band
    for inputs in (
        AnalyzeInput(state_enabled=False),
        AnalyzeInput(strict_state=True),
        AnalyzeInput(state_threshold=0.5),
        AnalyzeInput(state_threshold=0.7),
        AnalyzeInput(state_ambiguity=None),
    ):
        assert inputs.state_ambiguity is None
        restored = AnalyzeInput.model_validate_json(inputs.model_dump_json())
        assert restored == inputs and restored.policy.state_ambiguity is None
    assert AnalysisPolicy.model_validate({"state_enabled": True}).state_ambiguity is None


def test_analysis_policy_is_independent_of_credentials_and_caps() -> None:
    """Changing a hard spending limit never changes the selected evidence policy."""
    inputs = fixed_input()
    limited = inputs.model_copy(update={"max_usd": 0.05})
    assert limited.policy == inputs.policy
    assert AnalysisPolicy.model_validate_json(limited.policy.model_dump_json()) == inputs.policy
    assert limited.gateway.key_env not in limited.policy.model_dump_json()
    for value in (-1, float("nan"), float("inf")):
        with pytest.raises(ValidationError):
            AnalyzeInput(max_usd=value)


def test_strategy_selection_round_trips_and_rejects_unknown_values() -> None:
    """Bind alternate methods explicitly and keep canonical default policies compact."""
    base = fixed_input()
    assert (
        base.policy.tool_clustering == "dbscan" and base.policy.family_clustering == "complete_link"
    )
    assert (
        not {"tool_clustering", "family_clustering", "family_min_neighbors"}
        & base.policy.model_dump().keys()
    )
    options = AnalyzeInput(
        tool_clustering="complete_link", family_clustering="dbscan", family_min_neighbors=4
    )
    saved = AnalyzeInput.model_validate_json(options.model_dump_json())
    assert saved.policy == options.policy
    assert (
        saved.policy.family_clustering == "dbscan"
        and saved.policy.tool_clustering == "complete_link"
    )
    assert saved.policy.family_min_neighbors == 4
    for field in ("tool_clustering", "family_clustering"):
        with pytest.raises(ValidationError):
            AnalyzeInput.model_validate({field: "unknown"})
    with pytest.raises(ValidationError):
        AnalysisPolicy(family_min_neighbors=1)


@pytest.mark.parametrize(
    "options",
    [
        {"errors": "all"},
        {"errors": "flagged"},
        {"error_model": "chat"},
        {"cluster_incidents": True},
        {"incident_similarity": 0.5},
        {"max_incidents": 2},
    ],
)
def test_error_configuration_rejects_unsupported_controls(options: dict[str, str | float]) -> None:
    """Reject invalid error modes and per-role model settings."""
    with pytest.raises(ValidationError):
        AnalyzeInput.model_validate(options)
