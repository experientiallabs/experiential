"""Compare credential-free tagging preflights to observed offline call counts."""

import pytest

from exp.build.analyze.tagging.contracts import Question, QuestionBank, TaggingConfig
from exp.build.analyze.tagging.service import (
    batch_sizes,
    estimate_tagging,
    fixed_input_bytes,
    tag_environment,
    tag_errors,
)
from exp.build.analyze.tagging.service_test import GoldModels, request_views
from exp.runtime.models.gateway import GatewayModel, GatewaySettings


def test_fixed_preflight_uses_exact_level_and_batch_width() -> None:
    """Fully known banks require only per-unit wire batches with validated widths."""
    config = TaggingConfig(
        mode="fixed",
        bank=QuestionBank(
            bank_id="fixed",
            version=1,
            questions=(
                Question(id="first", purpose="environment", level="request", text="Can I book?"),
                *(
                    Question(
                        id=f"error-{i}", purpose="error", level="request", text=f"Did {i} fail?"
                    )
                    for i in range(33)
                ),
            ),
        ),
    )
    views = request_views(5)
    models = GoldModels()
    estimate = estimate_tagging(views, config, max_families=5, models=models)
    assert estimate == {"tagging.environment": 5, "errors.score": 15}
    assert batch_sizes(views, config, models) == {
        "tagging.environment": 1,
        "errors.score": 16,
    }
    assert not models.calls
    gateway = GatewaySettings(
        models={
            "decision": GatewayModel(
                identity="rev",
                kind="decision",
                context_tokens=65536,
                max_output_tokens=32,
                input_usd_per_million=1.0,
                output_usd_per_million=0.0,
            )
        }
    )
    sizes = fixed_input_bytes(
        views,
        config,
        aliases={"tagging.environment": "decision", "errors.score": "decision"},
        gateway=gateway,
    )
    assert 0 < sizes["tagging.environment"] < sizes["errors.score"] < 65536
    tag_environment(views, config, models)
    tag_errors(views, config, models)
    assert models.calls == estimate


@pytest.mark.parametrize("context", [4096, 131072])
def test_discovery_upper_bound_with_family_additions(context: int) -> None:
    """All shared and conditional calls are bounded before the first dispatch."""
    policy = TaggingConfig(
        seed=13, environment_limit=10, shared_error_limit=2, family_error_limit=2
    )
    views = request_views(18)
    model = GoldModels(context=context)
    plan = estimate_tagging(views, policy, max_families=2, models=model)
    widths = batch_sizes(views, policy, model)
    assert widths == {
        "discovery.pilot": 16,
        "tagging.environment": 10,
        "errors.pilot": 8,
        "errors.score": 2,
    }
    assert not model.calls
    tag_environment(views, policy, model)
    shared = tag_errors(views, policy, model)
    for index, items in enumerate((views[:12], views[12:])):
        tag_errors(items, policy, model, family_id=f"group-{index}", shared=shared)
    assert all(0 < value <= plan[role] for role, value in model.calls.items())
    assert all(len(batch) <= widths[role] for role, _, batch in model.decisions)


def test_empty_or_misconfigured_inputs_do_not_dispatch() -> None:
    """Block an unusable plan even if the caller supplies no model capacities."""
    policy = TaggingConfig(
        mode="fixed",
        bank=QuestionBank(
            bank_id="wrong",
            version=1,
            questions=(Question(id="who", purpose="error", level="request", text="Did it fail?"),),
        ),
    )
    with pytest.raises(ValueError, match="request"):
        estimate_tagging((), policy, max_families=1)
    with pytest.raises(ValueError, match="environment"):
        estimate_tagging(request_views(), policy, max_families=1)
