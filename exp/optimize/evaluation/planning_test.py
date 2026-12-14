"""Read-only quote binding and cost component regressions."""

from pathlib import Path

import pytest

from exp.common.judging import verify_persisted_calibration
from exp.common.models import ModelCatalog, ModelSnapshot, Usage, completion_cost_reservation
from exp.common.models.catalog import GatewayDeploymentMetadata
from exp.common.models.catalog_prices import GatewayLongContextTier, GatewayTokenPrices
from exp.common.tasks import ToolSchema
from exp.common.traces import Trace
from exp.optimize.evaluation.planning import estimate_model_evaluation
from exp.optimize.evaluation.prepare_test import _prepare
from exp.optimize.evaluation.service_test import _prepared
from exp.optimize.evaluation.tests import build_fixtures_test as build_fixtures
from exp.optimize.evaluation.tests.simulation_fixtures_test import _completion_reservation
from exp.simulation.engines.text.grounding import maximum_query_reservation
from exp.simulation.engines.text.resume import MAXIMUM_CELL_ATTEMPTS
from exp.simulation.specs import load_simulation_completion_contract


def test_launch_estimate_prices_each_captured_request_before_averaging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Requests on opposite sides of a whole-input tier cannot be priced at their mean size."""
    original_trace = build_fixtures._trace
    original_catalog = build_fixtures._catalog
    card = GatewayTokenPrices(
        input_nano_usd_per_million_tokens=1_000_000_000,
        cached_input_nano_usd_per_million_tokens=500_000_000,
        cache_creation_input_nano_usd_per_million_tokens=1_500_000_000,
        cache_creation_1h_input_nano_usd_per_million_tokens=1_500_000_000,
        output_nano_usd_per_million_tokens=2_000_000_000,
        reasoning_nano_usd_per_million_tokens=2_000_000_000,
        long_context=GatewayLongContextTier(
            input_threshold_tokens=100,
            input_nano_usd_per_million_tokens=10_000_000_000,
            cached_input_nano_usd_per_million_tokens=5_000_000_000,
            cache_creation_input_nano_usd_per_million_tokens=15_000_000_000,
            cache_creation_1h_input_nano_usd_per_million_tokens=15_000_000_000,
            output_nano_usd_per_million_tokens=20_000_000_000,
            reasoning_nano_usd_per_million_tokens=20_000_000_000,
        ),
    )

    def catalog() -> ModelCatalog:
        """Publish one tiered worker beside an unchanged flat worker."""
        value = original_catalog()
        return value.model_copy(
            update={
                "models": {
                    **value.models,
                    "candidate-a": value.models["candidate-a"].model_copy(
                        update={"gateway": GatewayDeploymentMetadata(prices=card)}
                    ),
                }
            }
        )

    def trace(index: int, model: ModelSnapshot) -> Trace:
        """Keep actual source content while recording two distinctly sized requests."""
        value = original_trace(index, model)
        return value.model_copy(
            update={
                "spans": tuple(
                    span.model_copy(update={"usage": Usage(input_tokens=tokens, output_tokens=0)})
                    for span, tokens in zip(value.spans, (1, 101), strict=True)
                )
            }
        )

    monkeypatch.setattr(build_fixtures, "_catalog", catalog)
    monkeypatch.setattr(build_fixtures, "_trace", trace)
    project, _, _, prepared = _prepare(tmp_path)
    setup = prepared.setup.model_copy(update={"maximum_steps": 2})
    quote = estimate_model_evaluation(project, setup, judge_request=prepared.judge_request)
    expected_per_scenario = (1 + 101 * 10 + 1 + 101) / 1_000_000
    assert quote.workers.estimated_cost_usd == pytest.approx(
        expected_per_scenario * quote.scenario_count * setup.repeats
    )


@pytest.mark.parametrize("tools", [False, True])
def test_quote_bounds_parallel_tool_retrieval_by_worker_output_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tools: bool
) -> None:
    """A tool-bearing turn can need multiple retrievals; a text turn still needs only one."""
    original_trace = build_fixtures._trace
    tool = ToolSchema(name="lookup", description="Look up an account.", input_schema={})

    def trace(index: int, model: ModelSnapshot) -> Trace:
        """Build immutable scenarios with or without declared tool schemas."""
        return original_trace(index, model).model_copy(update={"tools": (tool,) if tools else ()})

    monkeypatch.setattr(build_fixtures, "_trace", trace)
    project, _, _, prepared = _prepare(tmp_path)
    setup = prepared.setup
    query = setup.world_model_settings.query_embedding
    assert query is not None and setup.simulation_completion_input is not None
    unit = maximum_query_reservation(query).cost_usd
    assert unit is not None
    completion, _ = load_simulation_completion_contract(
        project.artifacts, setup.simulation_completion_input.artifact_id
    )
    queries_per_step = sum(
        min(
            request.request.maximum_output_tokens * setup.maximum_steps,
            setup.maximum_rollout_output_tokens,
        )
        if tools
        else setup.maximum_steps
        for request in completion.candidate_requests
    )
    expected = prepared.cost.scenario_count * queries_per_step * unit.value * MAXIMUM_CELL_ATTEMPTS
    assert prepared.cost.retrieval.maximum_cost_usd == pytest.approx(expected)
    assert 0 < prepared.cost.retrieval.estimated_cost_usd < expected


def test_evaluation_quote_is_read_only_and_prices_every_stage(tmp_path: Path) -> None:
    """Quotes include both workers, the environment, retrieval and the persisted judge."""
    project, setup = _prepared(tmp_path, multiple=True)
    calibration, _ = verify_persisted_calibration(
        project, setup.simulation_protocol.judge_calibration_id
    )
    request = _completion_reservation("judge-model").model_copy(
        update={"model": calibration.judge_model}
    )
    before = project.artifacts.list_ids()
    quote = estimate_model_evaluation(project, setup, judge_request=request)
    assert quote.worker_count == 2
    assert quote.judgment_count == quote.scenario_count * 2
    assert quote.maximum_cost_usd >= quote.estimated_cost_usd > 0
    assert quote.workers.estimated_cost_usd > 0
    assert quote.simulation.estimated_cost_usd > 0
    assert quote.judge.estimated_cost_usd > 0
    assert quote.workers.maximum_cost_usd == pytest.approx(
        quote.scenario_count
        * 2
        * setup.maximum_steps
        * MAXIMUM_CELL_ATTEMPTS
        * _completion_reservation("candidate-a").absolute_maximum_call_cost_usd()
    )
    assert quote.judge.maximum_cost_usd == pytest.approx(
        quote.judgment_count * request.absolute_maximum_call_cost_usd()
    )
    assert project.artifacts.list_ids() == before
    changed = estimate_model_evaluation(
        project,
        setup.model_copy(update={"maximum_steps": setup.maximum_steps + 1}),
        judge_request=request,
    )
    assert changed.quote_sha256 != quote.quote_sha256
    assert changed.maximum_cost_usd > quote.maximum_cost_usd
    assert changed.estimated_cost_usd == quote.estimated_cost_usd


def test_quote_refuses_unbound_or_wrong_judge_pricing(tmp_path: Path) -> None:
    """Missing pricing and mismatched judge identities fail closed, never return free work."""
    project, setup = _prepared(tmp_path, multiple=True)
    with pytest.raises(ValueError, match="persisted judge model"):
        estimate_model_evaluation(project, setup, judge_request=_completion_reservation("wrong"))
    with pytest.raises(ValueError, match="frozen completion"):
        estimate_model_evaluation(
            project,
            setup.model_copy(update={"simulation_completion_input": None}),
            judge_request=_completion_reservation("wrong"),
        )


@pytest.mark.parametrize(
    "unknown",
    ["subsets", "input_nano_usd_per_million_tokens", "output_nano_usd_per_million_tokens"],
)
def test_incomplete_schedule_quote_cannot_claim_a_strict_spending_bound(
    tmp_path: Path, unknown: str
) -> None:
    """Known ordinary rates support an estimate without pretending missing subsets are free."""
    project, setup = _prepared(tmp_path, multiple=True)
    original = _completion_reservation("judge-model")
    card = GatewayTokenPrices(
        input_nano_usd_per_million_tokens=int(original.input_usd_per_million_tokens * 1e9),
        output_nano_usd_per_million_tokens=int(original.output_usd_per_million_tokens * 1e9),
        cached_input_nano_usd_per_million_tokens=int(
            original.cached_input_usd_per_million_tokens * 1e9
        ),
        cache_creation_input_nano_usd_per_million_tokens=int(
            original.cache_write_usd_per_million_tokens * 1e9
        ),
    )
    if unknown != "subsets":
        card = card.model_copy(
            update={
                "reasoning_nano_usd_per_million_tokens": 1_000_000_000,
                "cache_creation_1h_input_nano_usd_per_million_tokens": 1_000_000_000,
                "long_context": GatewayLongContextTier(
                    input_threshold_tokens=50_000,
                    input_nano_usd_per_million_tokens=1_000_000_000,
                    cached_input_nano_usd_per_million_tokens=1_000_000_000,
                    cache_creation_input_nano_usd_per_million_tokens=1_000_000_000,
                    cache_creation_1h_input_nano_usd_per_million_tokens=1_000_000_000,
                    output_nano_usd_per_million_tokens=1_000_000_000,
                    reasoning_nano_usd_per_million_tokens=1_000_000_000,
                ).model_copy(update={unknown: None}),
            }
        )
    request = completion_cost_reservation(
        model=original.model,
        token_prices=card,
        input_usd_per_million_tokens=original.input_usd_per_million_tokens,
        output_usd_per_million_tokens=original.output_usd_per_million_tokens,
        cached_input_usd_per_million_tokens=original.cached_input_usd_per_million_tokens,
        cache_write_usd_per_million_tokens=original.cache_write_usd_per_million_tokens,
        maximum_attempts=original.maximum_attempts,
        maximum_input_tokens=original.maximum_input_tokens,
        maximum_output_tokens=original.maximum_output_tokens,
        estimated_input_tokens=original.estimated_input_tokens,
    )
    quote = estimate_model_evaluation(project, setup, judge_request=request)
    assert not quote.maximum_is_upper_bound and not quote.judge.maximum_is_upper_bound
    assert quote.workers.maximum_is_upper_bound and quote.simulation.maximum_is_upper_bound
    assert quote.estimated_cost_usd > 0 and quote.maximum_cost_usd > quote.estimated_cost_usd
    assert quote.model_dump(mode="json")["maximum_is_upper_bound"] is False
    flat = estimate_model_evaluation(project, setup, judge_request=original)
    assert "maximum_is_upper_bound" not in flat.model_dump(mode="json")


def test_quote_refuses_calibration_status_drift(tmp_path: Path) -> None:
    """An authored default cannot be represented as a human-calibrated judge in a quote."""
    project, setup = _prepared(tmp_path, multiple=True)
    with pytest.raises(ValueError, match="judge status or rubric"):
        estimate_model_evaluation(
            project,
            setup.model_copy(update={"judgment_status": "human_calibrated"}),
            judge_request=_completion_reservation("judge-model"),
        )


def test_expected_cost_tracks_repeats_not_unused_rollout_limits(tmp_path: Path) -> None:
    """A large output allowance cannot masquerade as expected consumption on every turn."""
    project, _, _, prepared = _prepare(tmp_path)
    setup = prepared.setup.model_copy(update={"maximum_steps": 100})
    quote = estimate_model_evaluation(project, setup, judge_request=prepared.judge_request)
    larger = estimate_model_evaluation(
        project,
        setup.model_copy(
            update={
                "maximum_steps": 1000,
                "maximum_rollout_output_tokens": 10_000_000,
            }
        ),
        judge_request=prepared.judge_request,
    )
    assert larger.estimated_cost_usd == quote.estimated_cost_usd
    repeated = estimate_model_evaluation(
        project, setup.model_copy(update={"repeats": 3}), judge_request=prepared.judge_request
    )
    assert repeated.estimated_cost_usd == pytest.approx(3 * quote.estimated_cost_usd)
    assert quote.measured_turns == 0
    assert quote.captured_turns == 6


def test_cumulative_output_bound_keeps_unknown_retry_output_reserved(tmp_path: Path) -> None:
    """The cumulative success budget does not erase potentially billed failed provider attempts."""
    project, _, _, prepared = _prepare(tmp_path)
    setup = prepared.setup.model_copy(
        update={"maximum_steps": 100, "maximum_rollout_output_tokens": 1000}
    )
    quote = estimate_model_evaluation(project, setup, judge_request=prepared.judge_request)
    assert setup.simulation_completion_input is not None
    contract, _ = load_simulation_completion_contract(
        project.artifacts, setup.simulation_completion_input.artifact_id
    )
    retry_output = (
        sum(
            100
            * (item.request.maximum_attempts - 1)
            * 1000
            * item.request.output_usd_per_million_tokens
            / 1_000_000
            for item in contract.candidate_requests
        )
        * quote.scenario_count
        * MAXIMUM_CELL_ATTEMPTS
    )
    assert quote.workers.maximum_cost_usd >= retry_output


def test_transition_retry_bound_changes_world_maximum_not_expected_worker_cost(
    tmp_path: Path,
) -> None:
    """Simulator protocol retries have an explicit maximum without becoming extra worker runs."""
    project, _, _, prepared = _prepare(tmp_path)
    setup = prepared.setup
    single = setup.model_copy(
        update={
            "world_model_settings": setup.world_model_settings.model_copy(
                update={"maximum_transition_attempts": 1}
            )
        }
    )
    one = estimate_model_evaluation(project, single, judge_request=prepared.judge_request)
    three = estimate_model_evaluation(project, setup, judge_request=prepared.judge_request)
    assert three.quote_sha256 != one.quote_sha256
    assert three.simulation.maximum_cost_usd == pytest.approx(3 * one.simulation.maximum_cost_usd)
    assert three.workers == one.workers
    assert three.retrieval == one.retrieval
    assert three.judge == one.judge
    assert three.estimated_cost_usd == one.estimated_cost_usd
