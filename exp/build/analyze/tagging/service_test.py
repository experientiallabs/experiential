"""In-memory tagging regression tests including actual saved preparation evidence."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from exp.build.analyze.base import EvidenceView, Views, estimate_tokens
from exp.build.analyze.tagging.authoring import DEDUPLICATE, ENV_AUTHOR, ERROR_AUTHOR
from exp.build.analyze.tagging.contracts import Question, QuestionBank, TaggingConfig, TaggingResult
from exp.build.analyze.tagging.service import tag_environment, tag_errors
from exp.build.analyze.views import evidence_views
from exp.build.prepare.contracts import PrepareInput
from exp.build.prepare.service import execute_prepare, load_prepared_evidence, plan_prepare
from exp.common.core.artifacts import ContractModel, JsonObject
from exp.common.project import ProjectStore


def request_views(count: int = 8) -> Views:
    """Create distinct request views with reproducible structural diversity."""
    return tuple(
        EvidenceView(
            level="request",
            unit_id=f"request-{i}",
            request_id=f"request-{i}",
            group_id=f"group-{i}",
            conversation_id=f"conversation-{i}",
            state={"user_request": {"content": "order" if i % 2 else "flight"}},
            features=(f"schema-{i % 3}",),
        )
        for i in range(count)
    )


class GoldModels:
    """Offline binding using a hidden binary distinction for pilot and corpus decisions."""

    def __init__(self, context: int = 65536, output: int = 4096) -> None:
        """Record inputs for checking scopes and costs."""
        self.context = context
        self.output = output
        self.calls: Counter[str] = Counter()
        self.decisions: list[tuple[str, JsonObject, dict[str, str]]] = []
        self.prompts: list[tuple[str, str, JsonObject]] = []

    def context_tokens(self, role: str) -> int:
        """Return a fixed corpus-wide token capacity."""
        return self.context

    def output_tokens(self, role: str) -> int:
        """Bound the chat output size."""
        return self.output

    def chat[T: ContractModel](
        self,
        role: str,
        instructions: str,
        payload: JsonObject,
        response: type[T],
        *,
        max_tokens: int = 4096,
    ) -> T:
        """Return typed proposals or an empty equivalence list."""
        assert 0 < max_tokens <= self.output
        assert estimate_tokens(instructions) + estimate_tokens(payload) + max_tokens <= self.context
        self.calls[role] += 1
        self.prompts.append((role, instructions, payload))
        if role == ENV_AUTHOR:
            assert "common model" in instructions and "unused tool" in instructions
            result: JsonObject = {
                "questions": [
                    {"text": "Can the actor exchange a purchased item?", "level": "request"}
                ]
            }
        elif role == ERROR_AUTHOR:
            assert "suboptimal" in instructions and "hypothetical" in instructions
            result = {
                "questions": [
                    {
                        "text": (
                            "Did the actor refund the wrong order?"
                            if payload["family_id"]
                            else "Did the actor update an incorrect record?"
                        ),
                        "level": "request",
                        "severity": 0.9,
                        "plausibility": 0.8,
                        "training_value": 1.0,
                    }
                ]
            }
        else:
            assert role == DEDUPLICATE
            result = {"groups": []}
        return response.model_validate(result, context=payload)

    def decide(self, role: str, state: JsonObject, questions: dict[str, str]) -> dict[str, float]:
        """Return probabilities deliberately ordered differently from the request."""
        self.calls[role] += 1
        self.decisions.append((role, state, questions))
        request = state.get("user_request")
        is_order = isinstance(request, dict) and "order" in str(request.get("content"))
        return {
            key: 0.0 if role.startswith("errors") else 0.95 if is_order else 0.05
            for key in reversed(questions)
        }


def test_verified_input_discovery_and_scoped_errors(tmp_path: Path) -> None:
    """A replayed corpus with unanswered prompts supports discovery without upstream state."""
    path = tmp_path / "queries.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"record-{i}",
                    "messages": [
                        {"role": "user", "content": f"{'order' if i % 2 else 'flight'} status {i}"}
                    ],
                }
            )
            + "\n"
            for i in range(16)
        )
    )
    store = ProjectStore(tmp_path / "store", "trial")
    source = PrepareInput(path=path, source="chat-json")
    ref = execute_prepare(store, source, plan_prepare(store, source))
    path.unlink()
    evidence = load_prepared_evidence(store, ref)
    views = evidence_views(evidence)
    models = GoldModels()
    config = TaggingConfig(environment_limit=2, author_size=4, pilot_size=10)
    env = tag_environment(views, config, models)
    assert env.samples and env.samples.group_overlap == 0
    assert env.active_count == 1
    assert len(env.pilot_scores) == 10
    assert {row.request_id for row in env.pilot_scores} == set(env.samples.pilot.request_ids)
    assert models.calls["discovery.pilot"] == 10
    assert models.calls["tagging.environment"] == 16
    assert env == TaggingResult.model_validate_json(env.model_dump_json())
    assert Counter(env.vectors.values()) == {(0.95,): 8, (0.05,): 8}
    shared = tag_errors(views, config, models)
    assert shared.selection[0].score == pytest.approx(0.45)
    assert shared.selection[0].pilot_evidence == 0
    assert len(shared.vectors) == 16
    addition = tag_errors(views[:2], config, models, family_id="family-a", shared=shared)
    assert addition.family_id == "family-a"
    assert (
        addition.active_count == 1 and addition.bank.questions[0].id != shared.bank.questions[0].id
    )
    assert len(addition.vectors) == 1
    assert models.calls[DEDUPLICATE] == 1
    assert addition.samples and addition.samples.pilot.shortfall == 9
    assert addition.samples.request_overlap == addition.samples.group_overlap == 1


def test_fixed_bank_does_not_require_discovery() -> None:
    """A supplied bank retains its identifier, order and revision even on one prompt."""
    bank = QuestionBank(
        bank_id="features",
        version=4,
        questions=tuple(
            Question(id=f"q-{i}", purpose="environment", level="request", text=f"Is this {i}?")
            for i in range(37)
        ),
    )
    views = request_views(1)
    model = GoldModels()
    config = TaggingConfig(bank=bank, mode="fixed", environment_limit=1)
    result = tag_environment(views, config, model)
    assert result.bank == bank
    assert result.unmatched == ("request-0",)
    assert result.samples is None and not result.selection
    assert tuple(question for _, _, batch in model.decisions for question in batch) == tuple(
        q.id for q in bank.questions
    )
    assert model.calls == {"tagging.environment": 2}
    shared = tag_errors(views, config, model)
    assert not shared.active_count
    assert not tag_errors(views, config, model, family_id="family-1", shared=shared).active_count
    assert not model.prompts


def test_extend_preserves_existing_columns_and_respects_cap() -> None:
    """Never replace existing questions with better-scoring overlapping proposals."""
    bank = QuestionBank(
        bank_id="initial",
        version=4,
        questions=(
            Question(
                id="q", purpose="environment", level="request", text="Can I reverse an order?"
            ),
        ),
    )
    config = TaggingConfig(mode="extend", bank=bank, environment_limit=2, seed=1)
    model = GoldModels()
    result = tag_environment(request_views(50), config, model)
    assert result.bank == bank
    assert result.selection[0].reason == "correlated"
    assert result.selection[0].redundant_with == "q"
    zero = GoldModels()
    cap = TaggingConfig(mode="extend", bank=bank, environment_limit=1)
    assert tag_environment(request_views(), cap, zero).bank == bank
    assert zero.calls == {"tagging.environment": 8}


def test_homogeneous_discovery_reports_before_corpus_calls() -> None:
    """Insufficient variation offers an actionable retry without claiming cluster evidence."""
    model = GoldModels()
    with pytest.raises(ValueError, match="prevalence.*fixed"):
        tag_environment(request_views(1), TaggingConfig(), model)
    assert model.calls == {ENV_AUTHOR: 1, "discovery.pilot": 1}


def test_scope_mismatch_never_spends() -> None:
    """Require a shared result before paid family-specific discovery."""
    model = GoldModels()
    with pytest.raises(ValueError, match="shared"):
        tag_errors(request_views(1), TaggingConfig(), model, family_id="one")
    assert not model.calls
