"""Verify human-authored banks resolve through the shared typed vocabulary."""

from pathlib import Path

import pytest

from exp.build.analyze.tagging.contracts import Question, QuestionBank
from exp.build.analyze.tagging.questions import load_question_bank


def test_toml_matches_python(tmp_path: Path) -> None:
    """Preserve author-provided IDs and ordering across equivalent call sites."""
    path = tmp_path / "questions.toml"
    path.write_text("""
bank_id = "support"
version = 3

[[questions]]
id = "state.read"
level = "request"
purpose = "environment"
text = "Can the actor read orders?"

[[questions]]
id = "error.refund"
purpose = "error"
level = "call"
text = "Did the actor claim success without verification?"
family_id = "reviewed"
""")
    bank = load_question_bank(path)
    expected = QuestionBank(
        bank_id="support",
        version=3,
        questions=(
            Question(
                id="state.read",
                level="request",
                purpose="environment",
                text="Can the actor read orders?",
            ),
            Question(
                id="error.refund",
                purpose="error",
                level="call",
                family_id="reviewed",
                text="Did the actor claim success without verification?",
            ),
        ),
    )
    assert bank == expected
    assert bank.revision == expected.revision


@pytest.mark.parametrize(
    "data",
    [
        "invalid",
        'bank_id="a"\nversion=1\nquestions=[]',
        'bank_id="a"\nversion=1\n[[questions]]\nid="onlyone"',
    ],
)
def test_malformed_bank_rejected(tmp_path: Path, data: str) -> None:
    """Show parse or validation guidance instead of reflecting input values."""
    path = tmp_path / "bad.toml"
    path.write_text(data)
    with pytest.raises(ValueError, match="bank") as err:
        load_question_bank(path)
    assert data not in str(err.value)


def test_unexpected_toml_key_is_private(tmp_path: Path) -> None:
    """An extra field can contain sensitive source data, even if its value is benign."""
    key = "sk-" + "x" * 26
    path = tmp_path / "questions.toml"
    path.write_text(f'bank_id="test"\nversion=1\nquestions=[]\n{key}=1\n')
    with pytest.raises(ValueError, match="bank") as err:
        load_question_bank(path)
    assert key not in str(err.value)
