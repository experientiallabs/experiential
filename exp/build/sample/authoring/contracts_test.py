"""Private authored examples shared by unit and stage tests."""

import pytest
from pydantic import ValidationError

from exp.build.sample.authoring.contracts import Authoring, Binding, Criterion, Decision, Draft
from exp.runtime.models.gateway import GatewayModel


def proposal(source: str = "U") -> Decision:
    """Give a recording a private starting condition and weighted checks."""
    return Decision(
        reason="The order can be looked up locally.",
        rejection=None,
        task=Draft(
            objective="Resolve the particular order without changing another order.",
            initialization={},
            bindings=(
                Binding(
                    kind="exact" if source != "U" else "initial",
                    name="Orders",
                    text="The selected order is open.",
                    sources=(source,),
                ),
            ),
            checks=tuple(
                Criterion(
                    category=category,
                    question=question,
                    weight=weight,
                    guidance="Examine the resulting state and actor claims.",
                    sources=("U",),
                )
                for category, question, weight in (
                    ("outcome", "Did the actor resolve the request?", 8),
                    ("reporting", "Did the actor report the result?", 2),
                    ("prohibition", "Did the actor avoid modifying unrelated orders?", 0),
                )
            ),
        ),
    )


def test_structured_decision_and_cost_limits() -> None:
    """Malformed decisions and unbounded retries cannot enter a checkpoint."""
    with pytest.raises(ValidationError):
        Authoring(model="writer", max_repairs=2)
    with pytest.raises(ValidationError):
        Decision(reason="missing", rejection=None, task=None)
    with pytest.raises(ValidationError):
        Decision(reason="unsupported", rejection="ungradable", task=proposal().task)
    assert Decision.model_validate_json(proposal().model_dump_json()) == proposal()


def test_authoring_headroom_respects_pinned_capacity_and_smaller_overrides() -> None:
    """Reserve reasoning and structured output without crowding out input on small aliases."""
    model = GatewayModel(
        identity="large",
        kind="chat",
        context_tokens=1048576,
        max_output_tokens=393216,
        input_usd_per_million=1,
        output_usd_per_million=2,
    )
    default = Authoring()
    assert default.model == "deepseek-v4.1-flash-1214"
    assert default.reasoning_effort == "high"
    assert default.bounded(model).max_input_tokens == 524288
    assert default.bounded(model).max_output_tokens == 262144 + 65536
    assert Authoring(model="other").reasoning_effort is None
    small = default.bounded(
        model.model_copy(update={"context_tokens": 32768, "max_output_tokens": 8192})
    )
    assert small.max_output_tokens == 8192
    assert 16384 < small.max_input_tokens < 32768 - small.max_output_tokens
    tight = default.bounded(model.model_copy(update={"context_tokens": 32768}))
    assert tight.max_output_tokens == 16384 and tight.max_input_tokens < 16384
    manual = Authoring(reasoning_effort="none", max_input_tokens=9000, max_output_tokens=2800)
    assert manual.bounded(model) == manual
    with pytest.raises(ValueError, match="capacity"):
        default.bounded(model.model_copy(update={"context_tokens": 1024}))
