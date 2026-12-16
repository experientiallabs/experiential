"""Validate safe question identities, bounded selection policies and matrix evidence."""

import pytest

from exp.build.analyze.tagging.contracts import (
    Candidate,
    Question,
    QuestionBank,
    Sample,
    ScoreRow,
    TaggingConfig,
    TaggingResult,
)


def test_bank_identity_pins_what_is_measured() -> None:
    """One supplied column retains its wording, level and order across validation."""
    error = Question(
        id="err.repeat", purpose="error", level="action", text="Was this call repeated?"
    )
    env = Question(id="cash", purpose="environment", level="request", text="Is cash supported?")
    bank = QuestionBank(bank_id="core", version=2, questions=(env, error))
    assert bank.revision == QuestionBank.model_validate_json(bank.model_dump_json()).revision
    assert bank.revision != bank.model_copy(update={"questions": (error, env)}).revision
    assert bank.select("error") == (error,)
    with pytest.raises(ValueError, match="distinct question"):
        QuestionBank(bank_id="core", version=2, questions=(env, env))
    with pytest.raises(ValueError, match="ratings|severity"):
        Candidate(question=error)
    with pytest.raises(ValueError, match="family_id"):
        Question(
            id="test", purpose="environment", level="request", text="Is this?", family_id="family"
        )


@pytest.mark.parametrize("text", ["", "Unclear", "???", "One? Two?", "Send sk-" + "X" * 28 + "?"])
def test_invalid_or_sensitive_questions_fail(text: str) -> None:
    """Never send malformed propositions or discovered credential text."""
    with pytest.raises(ValueError):
        Question(id="test", text=text, purpose="environment", level="request")


def test_limits_and_supplied_mode_validation() -> None:
    """Scope-specific author limits are independent of the decision wire."""
    policy = TaggingConfig()
    assert policy.limits("environment", None) == (256, 1024)
    assert policy.limits("error", None) == (32, 128)
    assert policy.limits("error", "family") == (32, 64)
    assert policy.author_size == policy.pilot_size == 256
    bank = QuestionBank(
        bank_id="core",
        version=1,
        questions=tuple(
            Question(id=f"q-{i}", purpose="environment", level="request", text=f"Is this {i}?")
            for i in range(2)
        ),
    )
    with pytest.raises(ValueError, match="fixed"):
        TaggingConfig(mode="extend", bank=bank, environment_limit=1)
    with pytest.raises(ValueError, match="fixed"):
        TaggingConfig(mode="fixed")
    with pytest.raises(ValueError, match="bank"):
        TaggingConfig(bank=bank)
    with pytest.raises(ValueError, match="min_prevalence"):
        TaggingConfig(min_prevalence=0.95, max_prevalence=0.1)
    with pytest.raises(ValueError, match="ambiguity_band"):
        TaggingConfig(ambiguity_band=(0.6, 0.5))


def test_inconsistent_artifact_rejected() -> None:
    """Never reuse malformed score columns or duplicate pilot membership."""
    with pytest.raises(ValueError, match="sample"):
        Sample(requested=2, random_ids=("q",), diversity_ids=("q",), group_ids=("g", "g"))
    with pytest.raises(ValueError, match="misaligned"):
        ScoreRow(
            unit_id="req",
            request_id="req",
            level="request",
            question_ids=("q", "q"),
            values=(0.2,),
            evidence_sha256="a" * 64,
        )
    question = Question(id="q", purpose="environment", level="request", text="Can we query?")
    row = ScoreRow(
        unit_id="req",
        request_id="req",
        level="request",
        question_ids=("q",),
        values=(0.2,),
        evidence_sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="tag vector"):
        TaggingResult(
            purpose="environment",
            bank=QuestionBank(bank_id="x", version=1, questions=(question,)),
            scores=(row,),
            vectors={"req": (0.4,)},
        )
