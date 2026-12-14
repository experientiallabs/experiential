"""Explicit local preparation input validation."""

from pathlib import Path

import pytest

from exp.optimize.build.prepare_contracts import PrepareInput


def test_prepare_requires_a_registered_source_name() -> None:
    """Unsupported guessed/private formats fail with actionable supported choices."""
    with pytest.raises(ValueError, match="choose:.*chat-json"):
        PrepareInput(path=Path("traces.jsonl"), source="auto")
    assert PrepareInput(path=Path("traces.jsonl"), source=" CHAT-JSON ").source == "chat-json"
