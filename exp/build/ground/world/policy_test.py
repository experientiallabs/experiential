"""Check the limits that protect model context and the coverage audit."""

import pytest
from pydantic import ValidationError

from exp.build.analyze.tests.support import settings
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.ground.world.context import digest, instructions, payload, revision_input
from exp.build.ground.world.contracts import WorldModel
from exp.build.ground.world.contracts_test import proposal
from exp.build.ground.world.evidence import Evidence
from exp.build.ground.world.policy import POLICY, CompilerPolicy, description


def test_policy_reserves_room_for_trailing_constraints() -> None:
    """Preserve a cost rule well after the first paragraph and flag any real truncation."""
    rule = "Each execution consumes two credits."
    short = "Run a query. " * 25 + rule
    assert description(short, POLICY.description_chars) == short
    long = "Run a query. " * 500 + rule
    trimmed = description(long, POLICY.description_chars)
    assert trimmed.startswith("Run a query.") and trimmed.endswith(rule)
    assert " [...] " in trimmed and len(trimmed) == POLICY.description_chars
    with pytest.raises(ValidationError, match="target"):
        CompilerPolicy(target_tokens=POLICY.spec_tokens + 1)


def test_coverage_focus_is_only_a_revision_hint() -> None:
    """Missing evidence stays out of the denominator and uncommon cues remain available."""
    data = Evidence(
        [{"id": 1, "groups": 2}],
        [],
        {
            "scored": 4,
            "missing": 30,
            "components": [["POOL", "budget", 2, 1, 1], ["CLOCK", "time", 1, 3, 0]],
        },
    )
    assert "coverage_focus" not in payload(data, None)
    second = payload(data, WorldModel.model_validate(proposal()))
    assert second["coverage_focus"] == ["POOL"]
    assert second["state"] == data.state
    assert "coverage_focus" not in revision_input(Evidence([], []))
    assert "coverage_focus" not in revision_input(Evidence([], [], {"scored": 0, "components": []}))
    assert digest(data) != digest(Evidence(data.catalog, []))
    prompt = instructions(revision=True)
    assert "coverage_focus" in prompt and "starting facts" in prompt
    assert "failure" in prompt and "repetition" in prompt


def test_revision_rechecks_declared_effects_alongside_observable_fields() -> None:
    """Highlight trailing charges and thresholds without elevating isolated exceptions."""
    evidence = Evidence(
        [
            {
                "id": 1,
                "groups": 3,
                "description": "Look up records. Cost = 1 + 1 per 100k rows.",
                "returns": ["object", "cost:number", "budget_left:number"],
            },
            {"id": 2, "groups": 5, "description": "Two passed factors verify a session."},
            {"id": 3, "groups": 1, "description": "Two failed factors verify the session."},
        ],
        [],
    )
    assert "action_constraints" not in payload(evidence, None)
    revision = revision_input(evidence)
    assert revision["catalog"] == evidence.catalog
    assert revision["action_constraints"] == [
        {
            "id": 1,
            "conditions": ["Cost = 1 + 1 per 100k rows."],
            "result_fields": ["cost:number", "budget_left:number"],
        },
        {"id": 2, "conditions": ["Two passed factors verify a session."], "result_fields": []},
    ]


def test_reasoning_and_published_specification_have_independent_budgets() -> None:
    """Allow reasoning headroom without copying it into simulator context."""
    assert POLICY.reasoning_tokens == 262144
    assert 6000 <= POLICY.target_tokens <= 8000
    assert POLICY.private_tokens == 32768
    assert POLICY.spec_tokens == 65536
    model = (
        settings()
        .models[DEFAULT_CHAT_MODEL]
        .model_copy(update={"context_tokens": 1048576, "max_output_tokens": 393216})
    )
    assert POLICY.completion_limit(model) == 327680
    assert POLICY.completion_limit(model.model_copy(update={"max_output_tokens": 8192})) == 8192
    assert POLICY.completion_limit(model.model_copy(update={"context_tokens": 32768})) == 8192
    assert (POLICY.description_chars, POLICY.constraints, POLICY.sequences, POLICY.path_length) == (
        4096,
        32,
        96,
        8,
    )
    with pytest.raises(ValidationError, match="target"):
        CompilerPolicy(target_tokens=POLICY.repair_tokens - 1)
