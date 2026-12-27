"""Verify the error vocabulary format and opt-in boundary."""

import pytest
from pydantic import ValidationError

from exp.build.analyze.contracts import AnalyzeInput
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


def test_error_model_and_band_validation() -> None:
    """Use Clef for the default state and error passes, including either in isolation."""
    assert AnalyzeInput().decision_roles == ("state.decide", "errors.turn", "errors.request")
    assert AnalyzeInput().decision_model == "clef"
    assert AnalyzeInput(errors="local").decision_roles == ("state.decide",)
    assert AnalyzeInput(errors="off").decision_model == "clef"
    assert AnalyzeInput(state_enabled=False).decision_roles == ("errors.turn", "errors.request")
    assert not AnalyzeInput(state_enabled=False, errors="local").decision_roles
    with pytest.raises(ValidationError, match="clef"):
        AnalyzeInput(decision_model="other")
    for key in ("state_model", "error_decision_model"):
        with pytest.raises(ValidationError):
            AnalyzeInput.model_validate({key: "other"})
    with pytest.raises(ValidationError):
        AnalyzeInput(errors="local", error_ambiguity=(0.3, 0.7))
    for band in ((0.7, 0.5), (0.0, 0.9), (0.3, 1.0)):
        with pytest.raises(ValidationError):
            AnalyzeInput(errors="decision", error_ambiguity=band)
