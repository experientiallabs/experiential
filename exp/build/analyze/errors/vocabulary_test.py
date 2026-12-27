"""Check the question inventory for new analyses."""

from pathlib import Path

from exp.build.analyze.errors.vocabulary import EXAMPLE, vocabulary


def test_three_independent_questions_per_skill() -> None:
    """Each leaf has a unique key and explicit affirmative handling prompt."""
    bank = vocabulary()
    assert {c.check_id for c in bank.checks} == {"STATUS", "SCOPE", "RENEWAL"}
    assert len(bank.turn_questions) == 6 and len(bank.questions) == 9
    assert {
        "LOOKUP",
        "EDIT",
        "QUEUED",
        "REFUSED",
        "CONFIRMED",
        "EXTRA_ITEM",
    } == bank.turn_questions.keys()
    for c in bank.checks:
        assert set(c.questions) == {
            f"{c.check_id}_{name}" for name in ("APPLIES", "CONFLICT", "HANDLED")
        }
        assert len(set(c.questions.values())) == 3


def test_integer_thresholds_in_toml(tmp_path: Path) -> None:
    """The two integer endpoints of the inclusive probability band are valid."""
    path = tmp_path / "actor.toml"
    for n in (0, 1):
        path.write_text(
            "\n".join(
                f"threshold = {n}" if line.startswith("threshold =") else line
                for line in EXAMPLE.read_text().splitlines()
            )
        )
        assert vocabulary(path=path).turn_threshold == n
