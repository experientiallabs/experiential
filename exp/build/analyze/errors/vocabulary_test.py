"""Check the question inventory for new analyses."""

from exp.build.analyze.errors.vocabulary import vocabulary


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
