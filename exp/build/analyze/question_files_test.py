"""Check custom questions at the boundary between local files and pinned decisions."""

from pathlib import Path

import pytest

from exp.build.analyze.errors.vocabulary import vocabulary as errors
from exp.build.analyze.state.vocabulary import vocabulary as state

_STATE = """[[levels]]
level = 1
template = "Track {definition}?"
[[levels.questions]]
id = "SITE"
definition = "a garden"

[[levels]]
level = 2
template = "Record {definition}?"
[[levels.questions]]
id = "BEDS"
definition = "seed beds"
parents = ["SITE"]
"""
_ERRORS = """[turn]
instructions = "Read the tool result."
threshold = 0.75
[[turn.questions]]
id = "PLANTED"
category = "Gardening"
question = "Was a seed planted?"

[request]
instructions = "Review the work."
[[request.checks]]
id = "CARE"
skill = "Water seedlings"
applies = "Was watering requested?"
conflict = "Did the gardener omit watering?"
handled = "Were all seedlings watered?"
"""


@pytest.mark.parametrize(
    "text",
    [
        "template = 'unclosed",
        _STATE.replace("level = 2", "level = 3"),
        _STATE.replace('["SITE"]', '["UNKNOWN"]'),
        _STATE.replace("BEDS", "SITE"),
        _STATE.replace("{definition}", "{definition.__class__}"),
        _STATE.replace("a garden", "   "),
        _STATE.replace("parents", "parent"),
    ],
)
def test_invalid_hierarchy_rejected_even_when_truncated(tmp_path: Path, text: str) -> None:
    """Keep errors actionable without including question text in the diagnostic."""
    path = tmp_path / "state.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="state vocabulary") as failure:
        state(depth=1, path=path)
    assert "seed beds" not in str(failure.value) and "a garden" not in str(failure.value)


@pytest.mark.parametrize(
    "text",
    [
        _ERRORS.replace("threshold = 0.75", "threshold = 1.5"),
        _ERRORS.replace("handled =", "unknown ="),
        _ERRORS.replace("Was a seed planted?", " "),
        _ERRORS + _ERRORS[_ERRORS.index("[[request.checks]]") :],
    ],
)
def test_invalid_actor_questions_are_private(tmp_path: Path, text: str) -> None:
    """Reject malformed skill triples and turn tags without exposing the prompts."""
    path = tmp_path / "errors.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="error vocabulary") as failure:
        errors(path=path)
    assert "seedlings" not in str(failure.value)
