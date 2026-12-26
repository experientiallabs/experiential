"""Verify the error vocabulary format and opt-in boundary."""

import pytest
from pydantic import ValidationError

from exp.build.analyze.errors.contracts import ErrorVocabulary
from exp.build.analyze.errors.vocabulary import vocabulary


def test_bank_pins_wording_routes_and_order() -> None:
    """Saved banks reject altered definitions, duplicates and oversized batches."""
    bank = vocabulary()
    assert ErrorVocabulary.model_validate_json(bank.model_dump_json()) == bank
    assert ErrorVocabulary.create(bank.turns, bank.checks[::-1]).revision != bank.revision
    assert ErrorVocabulary.create(bank.turns[::-1], bank.checks).revision != bank.revision
    assert (
        ErrorVocabulary.create(bank.turns, bank.checks, turn_threshold=0.7).revision
        != bank.revision
    )
    first, *rest = bank.checks
    for field in ("check_id", "skill", "applies", "conflict", "handled"):
        changed = first.model_copy(update={field: "DIFFERENT"})
        with pytest.raises(ValidationError, match="changed"):
            ErrorVocabulary(
                turns=bank.turns,
                checks=(changed, *rest),
                turn_threshold=bank.turn_threshold,
                revision=bank.revision,
            )
    with pytest.raises(ValidationError, match="distinct"):
        ErrorVocabulary.create(bank.turns, (first, first))
    with pytest.raises(ValidationError, match="distinct"):
        ErrorVocabulary.create((bank.turns[0], bank.turns[0]), bank.checks)
    with pytest.raises(ValidationError):
        ErrorVocabulary.create(
            bank.turns,
            tuple(first.model_copy(update={"check_id": f"QUESTION_{i}"}) for i in range(11)),
        )
    with pytest.raises(ValidationError):
        ErrorVocabulary.create((*bank.turns, bank.turns[0]), bank.checks)
