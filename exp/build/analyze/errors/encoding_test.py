"""Check ambiguity, contradictory scores and exact decision coverage."""

import pytest

from exp.build.analyze.errors.context import Packet
from exp.build.analyze.errors.contracts import ErrorVocabulary
from exp.build.analyze.errors.encoding import decision
from exp.build.analyze.errors.vocabulary import vocabulary


def test_require_positive_support_and_reject_partial_scores() -> None:
    """Model uncertainty, inapplicability and conflicting answers stay distinct."""
    check = next(q for q in vocabulary().checks if q.check_id == "STATUS")
    bank = ErrorVocabulary.create(vocabulary().turns, (check,))
    packet = Packet({}, "a" * 64, False)
    for values, label in (
        ((0.99, 0.99, 0.01), "conflict"),
        ((0.99, 0.01, 0.99), "handled"),
        ((0.99, 0.01, 0.01), "unknown"),
        ((0.99, 0.99, 0.98), "inconsistent"),
        ((0.01, 0.01, 0.99), "inconsistent"),
        ((0.01, 0.01, 0.01), "inapplicable"),
        ((0.8, 0.99, 0.01), "unknown"),
        ((0.99, 0.2, 0.99), "unknown"),
    ):
        answers = dict(zip(check.questions, values, strict=True))
        (score,) = decision(packet, bank, answers, (0.2, 0.8)).scores
        assert score.verdict == label and score.probabilities == answers
    for bad in (
        {},
        {"STATUS_HANDLED": 0.1},
        {**answers, "EXTRA": 0.0},
        {**answers, "STATUS_CONFLICT": float("nan")},
        {**answers, "STATUS_CONFLICT": 1.1},
    ):
        with pytest.raises(ValueError):
            decision(packet, bank, bad, (0.2, 0.8))
