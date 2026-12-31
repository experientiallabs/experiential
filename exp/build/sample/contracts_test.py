"""Check selection policy before any project is opened."""

import pytest
from pydantic import ValidationError

from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.sample.contracts import SampleInput, ScoreFilter


def test_default_author_and_explicit_candidate_selection_roundtrip() -> None:
    """Stored selections must retain an explicit opt-out even when authoring is the default."""
    assert SampleInput().limit == 1
    author = SampleInput().authoring
    assert author and author.model == DEFAULT_CHAT_MODEL
    local = SampleInput(authoring=None)
    assert SampleInput.model_validate_json(local.model_dump_json()).authoring is None


def test_selection_modes_are_unambiguous() -> None:
    """Reject ignored controls, duplicate identities and stale authoring settings."""
    for settings in (
        {"request_ids": ["one"], "limit": 1},
        {"request_ids": ["one"], "turns": "opening"},
        {"request_ids": ["one"], "strategy": "balanced"},
        {"request_ids": ["one", "one"]},
        {"environment_ids": ["world", "world"]},
        {"strategy": "balanced", "focus": ["BODY"]},
        {"strategy": "skill", "focus": ["VERIFY", "VERIFY"]},
        {"limit": 0},
        {"limit": 1, "max_attempts": 1, "required_count": 2},
        {"limit": 2, "max_attempts": 1},
        {"max_turns": 12},
        {"authored": []},
        {"partition": "test"},
    ):
        with pytest.raises(ValidationError):
            SampleInput.model_validate(settings)
    with pytest.raises(ValidationError):
        ScoreFilter(kind="signal", key="test", minimum=0.6, maximum=0.4)
    assert SampleInput(strategy="skill", focus=("VERIFY",)).focus == ("VERIFY",)
