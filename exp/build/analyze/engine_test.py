"""Exercise direct in-memory analysis and strict family coverage without project state."""

import pytest

from exp.build.analyze.engine import analyze_evidence
from exp.build.analyze.tagging.service_test import GoldModels
from exp.build.analyze.tests.support import chat_response, fixed_input
from exp.build.prepare.evidence import prepare_evidence
from exp.build.prepare.evidence_test import _chat, _source
from exp.common.core.artifacts import ContractModel, JsonObject


class _ReviewModels(GoldModels):
    """Serve valid family decisions without any disk or network access."""

    def chat[T: ContractModel](
        self,
        role: str,
        instructions: str,
        payload: JsonObject,
        response: type[T],
        *,
        max_tokens: int = 4096,
    ) -> T:
        """Validate fixture answers against each requested schema."""
        assert role == "review"
        return response.model_validate(chat_response(payload), context=payload)


def test_one_unanswered_request_can_be_analyzed_in_memory() -> None:
    """No replay requirement or evaluation holdout is introduced for a singleton."""
    evidence = prepare_evidence([_source("support", _chat("one order"))])
    policy = fixed_input().policy
    result = analyze_evidence(evidence, policy, _ReviewModels())
    assert result.review.families[0].singleton
    assert result.review.families[0].members == (evidence.requests[0].request_id,)
    assert result.shared.active_count == 1
    assert result.environment.vectors[evidence.requests[0].request_id] == (0.05, 0.95)
    bank = policy.tagging.bank
    assert bank
    empty = bank.model_copy(update={"questions": bank.questions[:2]})
    without = policy.model_copy(
        update={"tagging": policy.tagging.model_copy(update={"bank": empty})}
    )
    models = _ReviewModels()
    with pytest.raises(ValueError, match="No usable error"):
        analyze_evidence(evidence, without, models)
    assert not models.calls


def test_singleton_can_use_its_exact_family_error_question() -> None:
    """A corpus with one request has only one possible approved family."""
    evidence = prepare_evidence([_source("support", _chat("one order"))])
    policy = fixed_input().policy
    family = analyze_evidence(evidence, policy, _ReviewModels()).review.families[0]
    bank = policy.tagging.bank
    assert bank is not None
    *environment, error = bank.questions
    error = error.model_copy(update={"family_id": family.family_id})
    bank = bank.model_copy(update={"questions": (*environment, error)})
    tagging = policy.tagging.model_copy(update={"bank": bank})
    result = analyze_evidence(
        evidence, policy.model_copy(update={"tagging": tagging}), _ReviewModels()
    )
    assert result.additions[family.family_id].active_count == 1
