"""Validate task selection controls and binding identities without a saved project."""

import pytest
from pydantic import ValidationError

from exp.build.sample.contracts import SampleInput, ScoreFilter, TaskInput
from exp.build.sample.rubrics import RubricCheck


def test_incompatible_sampling_selections_rejected() -> None:
    """Require one selection order and prevent duplicate declared identities."""
    with pytest.raises(ValidationError, match="either explicit"):
        SampleInput(request_ids=("one",), limit=1)
    with pytest.raises(ValidationError, match="unique"):
        SampleInput(request_ids=("one", "one"))
    with pytest.raises(ValidationError, match="unique"):
        SampleInput(environment_ids=("world", "world"))
    with pytest.raises(ValidationError, match="authored-only"):
        SampleInput(include_recorded=False)
    with pytest.raises(ValidationError, match="unique"):
        SampleInput(shared_checks=(RubricCheck(check_id="x", label="X", question="Check?"),) * 2)
    with pytest.raises(ValidationError):
        SampleInput(limit=0)
    with pytest.raises(ValidationError):
        SampleInput(max_turns=False)
    with pytest.raises(ValidationError):
        SampleInput(max_actions=0)
    with pytest.raises(ValidationError):
        ScoreFilter(bank="environment", question_id="test", minimum=0.6, maximum=0.4)


def test_supplied_task_lineage_and_secrets_checked() -> None:
    """Derived cases bind an explicit parent. Private credentials cannot enter a suite."""
    with pytest.raises(ValidationError, match="parent_request_id"):
        TaskInput(task_id="manual", environment_id="world", request="Move it", kind="derived")
    with pytest.raises(ValidationError, match="parent_request_id"):
        TaskInput(
            task_id="manual", environment_id="world", request="Move it", parent_request_id="q"
        )
    case = TaskInput(
        task_id="manual",
        environment_id="world",
        request="Move it",
        initial_state={"access_token": "never-save-a-secret"},
    )
    with pytest.raises(ValueError):
        SampleInput(authored=(case,))
