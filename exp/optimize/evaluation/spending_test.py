"""Pinned served identities and durable pairwise probe coordinates survive budget pauses."""

import asyncio
import json
from functools import partial
from pathlib import Path

import httpx
import pytest

from exp.common.core.artifacts import sha256_json
from exp.common.judging import Rubric
from exp.common.judging.provenance import read_artifact_json
from exp.common.models import (
    AssistantAction,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSnapshot,
    OperationEconomics,
    Usage,
    completion_cost_reservation,
    load_model_catalog,
)
from exp.common.models.pricing_test import _model
from exp.common.models.token_cost_test import prices
from exp.common.project import ProjectConfig, ProjectStore, artifact_input
from exp.common.project.request_budget import RequestBudgetStore
from exp.common.rollouts import RolloutArtifact
from exp.optimize.evaluation.audit.panel_test import write_catalog
from exp.optimize.evaluation.judging.artifacts import write_production_rollout
from exp.optimize.evaluation.judging.protocol import TemplateJudgeClient
from exp.optimize.evaluation.judging.service import (
    commit_manual_judge_setup,
    prepare_manual_judge_calibration,
    prepare_manual_judge_setup,
)
from exp.optimize.evaluation.judging.service_test import (
    _TIME,
    _built_store,
    _catalog,
    _template,
    _wide_axes,
)
from exp.optimize.evaluation.spending import (
    BudgetedCompletion,
    alias_tariffs,
    operation_spend_ceiling,
    save_spend_receipt,
)
from exp.optimize.evaluation.tests.simulation_fixtures_test import _completion_reservation
from exp.runtime.gateway.decisions_contracts import MAX_DECISION_CRITERIA, MAX_DECISION_QUESTIONS
from exp.runtime.models.budget import RequestBudget, SpendLimitReached
from exp.runtime.models.providers import async_transport, base
from exp.runtime.models.providers.async_transport import (
    HttpxAsyncJsonTransport,
    ProviderDeadlineExceeded,
)
from exp.runtime.models.providers.errors import (
    ProviderPricingUnavailableError,
    ProviderTruncatedResponseError,
    has_unbounded_response_liability,
)
from exp.runtime.models.providers.openai_compatible import OpenAICompatibleClient
from exp.runtime.models.providers.transport import (
    RetryPolicy,
    classify_retry,
    is_known_unbilled_failure,
)
from exp.runtime.models.registry import RuntimeModelCatalog
from exp.runtime.models.registry_test import _catalog as _runtime_catalog
from exp.runtime.models.spend_ceiling import UnpricedDispatchRefused
from exp.simulation.engines.text.tokens import Utf8UpperBoundTokenCounter


class _Client:
    """Return a counted successful provider response with deterministic one-attempt usage."""

    def __init__(self, model: ModelSnapshot) -> None:
        """Bind the exact reported provider identity."""
        self.model = model
        self.calls = 0

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Return valid pairwise feedback, charging the full requested output for this fixture."""
        self.calls += 1
        return ModelResponse(
            model=self.model,
            output=AssistantAction(
                content='{"dimensions":[{"dimension_id":"task-success","winner":"tie"}]}'
            ),
            economics=OperationEconomics(
                usage=Usage(input_tokens=1, output_tokens=request.maximum_output_tokens or 1),
                provider_attempts=1,
            ),
        )


@pytest.mark.parametrize("drift", [None, "model_id", "provider", "connection_sha256"])
def test_budgeted_completion_accepts_only_the_configured_served_identity(
    tmp_path: Path, drift: str | None
) -> None:
    """An explicit served alias retains all other frozen identity pins and replays unchanged."""
    reservation = _completion_reservation("candidate")
    served = reservation.model.model_copy(update={"model_id": "served-name"})
    if drift is not None:
        served = served.model_copy(update={drift: "c" * 64 if "sha256" in drift else "other"})
    client = _Client(served)
    budget = RequestBudget(
        ProjectStore(tmp_path, "budget-test"), identity="served-pin", maximum_cost_usd=100
    )
    wrapper = BudgetedCompletion(
        client, budget, reservation, role="assistant", served_model_id="served-name"
    )
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="hello"),), maximum_output_tokens=1
    )
    if drift is not None:
        with budget.scope("cell"), pytest.raises(ValueError, match="identity") as caught:
            wrapper.complete(request)
        assert not has_unbounded_response_liability(caught.value)
        return
    with budget.scope("cell"):
        first = wrapper.complete(request)
    store = RequestBudgetStore(ProjectStore(tmp_path, "budget-test"), "served-pin")
    receipt = store.read(sha256_json({"scope": "cell", "role": "assistant", "ordinal": 0}))
    assert receipt is not None
    assert "token_prices" not in reservation.model_dump(mode="json")
    assert receipt.fingerprint == sha256_json(
        {
            "request": request.model_dump(mode="json"),
            "reservation": reservation.model_dump(mode="json"),
            "served_model": served.model_dump(mode="json"),
            "response_contract": "priced-completion-v1",
        }
    )
    assert ModelResponse.model_validate(json.loads(store.response(receipt))["response"]) == first
    with budget.scope("cell"):
        assert wrapper.complete(request) == first
    assert first.model == served
    assert client.calls == 1


def test_old_flat_receipt_binding_is_rejected_without_redispatch(tmp_path: Path) -> None:
    """A stale raw-response contract stays untouched and cannot be silently re-executed."""
    project = ProjectStore(tmp_path, "stale-flat")
    reservation = _completion_reservation("candidate")
    client = _Client(reservation.model)
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="hello"),), maximum_output_tokens=1
    )
    budget = RequestBudget(project, identity="stale", maximum_cost_usd=100)
    fingerprint = sha256_json(
        {
            "request": request.model_dump(mode="json"),
            "reservation": reservation.model_dump(mode="json"),
            "served_model": reservation.model.model_dump(mode="json"),
        }
    )
    with budget.scope("cell"):
        budget.call(
            role="assistant",
            fingerprint=fingerprint,
            maximum_cost_usd=1,
            operation=lambda: client.complete(request),
            encode=lambda response: response.model_dump_json(),
            decode=ModelResponse.model_validate_json,
            charge=lambda _response: 0.001,
        )
    store = RequestBudgetStore(project, "stale")
    key = sha256_json({"scope": "cell", "role": "assistant", "ordinal": 0})
    before = store.read(key)
    assert before is not None
    raw = store.response(before)
    wrapper = BudgetedCompletion(client, budget, reservation, role="assistant")
    with budget.scope("cell"), pytest.raises(ValueError, match="changed"):
        wrapper.complete(request)
    assert client.calls == 1
    assert store.read(key) == before and store.response(before) == raw


def test_pairwise_budget_resume_preserves_reverse_probe_identity(tmp_path: Path) -> None:
    """A saved forward probe does not shift the reverse request's durable budget coordinate."""
    store = _built_store(tmp_path, paired=True)
    setup = commit_manual_judge_setup(
        store,
        prepare_manual_judge_setup(
            store,
            _catalog(),
            dimensions=_wide_axes(),
            prompt_template=_template("pairwise"),
            created_at=_TIME,
            code_revision="test-revision",
        ),
        confirmed=True,
    )
    plan = prepare_manual_judge_calibration(store, sample_size=1)
    reference = plan.reference_traces[0]
    assert reference is not None
    pointers = tuple(
        write_production_rollout(store, setup, plan.tasks[0], trace, _TIME, "test-revision")
        for trace in (plan.traces[0], reference)
    )
    rollouts = tuple(
        read_artifact_json(
            store,
            artifact_id=pointer.artifact_id,
            expected_artifact_type="rollout",
            relative_path="rollout.json",
            model_type=RolloutArtifact,
        )[0]
        for pointer in pointers
    )
    rubric, _ = read_artifact_json(
        store,
        artifact_id=setup.rubric.artifact_id,
        expected_artifact_type="rubric",
        relative_path="rubric.json",
        model_type=Rubric,
    )
    reservation = completion_cost_reservation(
        model=setup.judge_model,
        input_usd_per_million_tokens=0,
        output_usd_per_million_tokens=1,
        cached_input_usd_per_million_tokens=0,
        cache_write_usd_per_million_tokens=0,
        maximum_attempts=1,
        maximum_input_tokens=1_000_000,
        maximum_output_tokens=1_000,
    )
    client = _Client(setup.judge_model)
    request = ModelRequest(
        messages=(
            ModelMessage(
                role="system",
                content=setup.prompt_template.prompt.text,
            ),
        )
    )

    def execute(limit: float) -> ModelResponse:
        """Reconstruct both adapters as a fresh process would after increasing its allowance."""
        budget = RequestBudget(
            ProjectStore(tmp_path, "pairwise-budget"), identity="pairwise", maximum_cost_usd=limit
        )
        adapter = TemplateJudgeClient(
            BudgetedCompletion(client, budget, reservation, role="judge"),
            setup.prompt_template,
            rollouts[0],
            rubric,
            rollouts[1],
            store=store,
            setup_input=artifact_input(store.artifacts.read(setup.setup_id).manifest),
            rollout_input=pointers[0],
            reference_input=pointers[1],
            created_at=_TIME,
            code_revision="test-revision",
            maximum_output_tokens=1_000,
            request_scope=budget.scope,
        )
        return adapter.complete(request)

    with pytest.raises(SpendLimitReached):
        execute(0.001)
    assert client.calls == 1
    result = execute(0.002)
    assert client.calls == 2
    assert execute(0.002) == result
    assert client.calls == 2


@pytest.mark.parametrize("role", ["assistant", "world", "judge"])
def test_standard_catalog_admission_retries_charge_only_the_successful_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    """The ordinary catalog path handles six certified wire attempts and exact zero-call replay."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Refuse five requests at the authenticated origin before one successful completion."""
        requests.append(request)
        if len(requests) <= 5:
            return httpx.Response(
                429, json={}, headers={"Retry-After": "0", "x-gateway-admission-refused": "true"}
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            },
        )

    # Patch the reusable HTTP connection only. Catalog and client construction use the same
    # defaults as exp eval; no injected unbilled flag bypasses the public trust boundary.
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(async_transport, "_pooled_client", lambda: http_client)
    catalog = _runtime_catalog(
        provider="openai-compatible", base_url="https://api.experientiallabs.ai/v1"
    )
    resolved = RuntimeModelCatalog(catalog, environment={"FIXTURE_API_KEY": "fixture"}).resolve(
        "fixture-model"
    )
    assert isinstance(resolved.client, OpenAICompatibleClient)
    reservation = completion_cost_reservation(
        model=resolved.snapshot,
        input_usd_per_million_tokens=1,
        output_usd_per_million_tokens=4,
        cached_input_usd_per_million_tokens=1,
        cache_write_usd_per_million_tokens=1,
        maximum_attempts=3,
        maximum_input_tokens=1_000,
        maximum_output_tokens=500,
    )
    budget = RequestBudget(ProjectStore(tmp_path, "retry-test"), identity=role, maximum_cost_usd=1)
    wrapper = BudgetedCompletion(resolved.client, budget, reservation, role=role)
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="hello"),), maximum_output_tokens=500
    )
    with budget.scope("cell"):
        response = wrapper.complete(request)
    assert len(requests) == 6
    assert len({request.headers["Idempotency-Key"] for request in requests}) == 1
    assert response.economics.provider_attempts == 6
    assert response.economics.unbilled_attempts == 5
    assert budget.accounted_usd == pytest.approx(0.00014)
    with budget.scope("cell"):
        assert wrapper.complete(request) == response
    assert len(requests) == 6
    assert budget.accounted_usd == pytest.approx(0.00014)
    asyncio.run(http_client.aclose())


@pytest.mark.parametrize("role", ["assistant", "world", "judge"])
@pytest.mark.parametrize("limit", [None, 1.0])
def test_catalog_truncated_response_is_durable_before_rejection_and_free_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, limit: float | None
) -> None:
    """The real catalog client preserves a paid invalid body without a second wire ledger.

    Args:
        tmp_path: Isolated catalog and request-ledger root retained across replay.
        monkeypatch: Fixture replacing only the pooled HTTP client with a local transport.
        role: Assistant, world-model, or judge role using the catalog completion wrapper.
        limit: Initial aggregate spending cap, or None for explicit uncapped authority.
    """
    requests: list[httpx.Request] = []
    raw = {
        "id": "completed-response",
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"query":'},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        """Return one paid HTTP 200 through the ordinary catalog transport."""
        requests.append(request)
        return httpx.Response(200, json=raw)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(async_transport, "_pooled_client", lambda: http_client)
    catalog = _runtime_catalog(provider="openai-compatible", base_url="https://provider.test/v1")
    resolved = RuntimeModelCatalog(catalog, environment={"FIXTURE_API_KEY": "fixture"}).resolve(
        "fixture-model"
    )
    reservation = completion_cost_reservation(
        model=resolved.snapshot,
        input_usd_per_million_tokens=1,
        output_usd_per_million_tokens=4,
        cached_input_usd_per_million_tokens=1,
        cache_write_usd_per_million_tokens=1,
        maximum_attempts=3,
        maximum_input_tokens=1_000,
        maximum_output_tokens=500,
    )
    project = ProjectStore(tmp_path, "truncated")
    budget = RequestBudget(project, identity="truncated", maximum_cost_usd=limit)
    wrapper = BudgetedCompletion(resolved.client, budget, reservation, role=role)
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="hello"),), maximum_output_tokens=500
    )
    with budget.scope("cell"), pytest.raises(ProviderTruncatedResponseError) as caught:
        wrapper.complete(request)
    assert not classify_retry(caught.value).retryable
    assert has_unbounded_response_liability(caught.value)
    assert len(requests) == 1
    store = RequestBudgetStore(project, "truncated")
    key = sha256_json({"scope": "cell", "role": role, "ordinal": 0})
    receipt = store.read(key)
    assert receipt is not None and receipt.response is not None
    assert receipt.state == "unknown" and not receipt.charge_is_upper_bound
    payload = store.response(receipt)
    assert json.loads(payload)["raw_response"] == raw
    assert json.loads(payload)["charge_usd"] is None
    original_artifacts = project.artifacts.list_ids()

    reopened = RequestBudget(project, identity="truncated", maximum_cost_usd=0.000001)
    replay = BudgetedCompletion(resolved.client, reopened, reservation, role=role)
    with reopened.scope("cell"), pytest.raises(ProviderTruncatedResponseError) as replayed:
        replay.complete(request)
    assert has_unbounded_response_liability(replayed.value)
    assert len(requests) == 1
    assert store.read(key) == receipt and store.response(receipt) == payload
    assert project.artifacts.list_ids() == original_artifacts
    changed = request.model_copy(update={"maximum_output_tokens": 499})
    with (
        reopened.scope("cell"),
        pytest.raises(ValueError, match="saved provider request changed") as changed_error,
    ):
        replay.complete(changed)
    assert not has_unbounded_response_liability(changed_error.value)
    assert len(requests) == 1
    asyncio.run(http_client.aclose())


@pytest.mark.parametrize("mode", ["unpaid", "unknown_then_unpaid", "unpaid_then_inflight"])
def test_sync_completion_timeout_preserves_whole_request_billing_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """The outer sync deadline cannot discard certified evidence when converting cancellation."""
    attempts = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        """Exercise unpaid refusals, prior unknown outcomes, or cancelled active dispatch."""
        del request
        nonlocal attempts
        attempts += 1
        if mode == "unknown_then_unpaid" and attempts == 1:
            return httpx.Response(503, json={})
        if mode == "unpaid_then_inflight" and attempts == 2:
            await asyncio.Event().wait()
            raise AssertionError("active request returned")
        return httpx.Response(429, json={}, headers={"x-gateway-admission-refused": "true"})

    async def delayed_sleep(seconds: float) -> None:
        """Deterministically let the caller's earlier outer timeout interrupt unpaid backoff."""
        del seconds
        if mode != "unpaid" and attempts == 1:
            return
        await asyncio.Event().wait()

    monkeypatch.setattr(
        base,
        "run_with_retry_async",
        partial(async_transport.run_with_retry_async, sleep=delayed_sleep),
    )
    reservation = _completion_reservation("candidate")
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client = OpenAICompatibleClient(
        model=reservation.model,
        api_key="fixture",
        base_url="https://gateway.test/v1",
        transport=HttpxAsyncJsonTransport(
            http_client, trusted_admission_origin="https://gateway.test"
        ),
        timeout_seconds=0.05,
        retry_policy=RetryPolicy(initial_delay_seconds=0.001),
    )
    budget = RequestBudget(
        ProjectStore(tmp_path, "sync-timeout"), identity=mode, maximum_cost_usd=100
    )
    wrapper = BudgetedCompletion(client, budget, reservation, role="judge")
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="hello"),), maximum_output_tokens=1
    )
    with budget.scope("cell"), pytest.raises(ProviderDeadlineExceeded) as caught:
        wrapper.complete(request)
    assert attempts == (1 if mode == "unpaid" else 2)
    assert is_known_unbilled_failure(caught.value) is (mode == "unpaid")
    if mode == "unpaid":
        assert budget.accounted_usd == 0
    else:
        assert budget.accounted_usd > 0
    asyncio.run(http_client.aclose())


class _PaidClient:
    """Record a physical successful call whose reported reasoning has an unknown tariff."""

    def __init__(self) -> None:
        """Use a counter independent of persisted request state."""
        self.calls = 0
        self.response = ModelResponse(
            model=_model(),
            output=AssistantAction(content="paid response retained exactly"),
            economics=OperationEconomics(
                usage=Usage(input_tokens=10, output_tokens=10, reasoning_tokens=3),
                provider_attempts=1,
            ),
        )

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Return already generated output without claiming a price."""
        self.calls += 1
        return self.response


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("unknown_tariff", "not priceable"),
        ("missing_usage", "unknown usage"),
        ("input_overflow", "usage exceeds"),
        ("attempt_overflow", "attempts exceed"),
        ("retry_unknown_tariff", "earlier.*unbounded"),
    ],
)
def test_unknown_tariff_saves_paid_output_and_replays_error_under_lower_cap(
    tmp_path: Path, failure: str, message: str
) -> None:
    """Invalid or incomplete paid evidence is retained, never falsely settled or repeated."""
    project = ProjectStore(tmp_path, "scheduled")
    card = prices()
    if failure in ("unknown_tariff", "retry_unknown_tariff"):
        card = card.model_copy(update={"reasoning_nano_usd_per_million_tokens": None})
    reservation = completion_cost_reservation(
        model=_model(),
        token_prices=card,
        input_usd_per_million_tokens=1,
        output_usd_per_million_tokens=4,
        cached_input_usd_per_million_tokens=0.1,
        cache_write_usd_per_million_tokens=2,
        maximum_attempts=3,
        maximum_input_tokens=1_000,
        maximum_output_tokens=100,
    )
    client = _PaidClient()
    if failure != "unknown_tariff":
        client.response = client.response.model_copy(
            update={
                "economics": OperationEconomics(
                    usage=(
                        None
                        if failure == "missing_usage"
                        else Usage(
                            input_tokens=1_001 if failure == "input_overflow" else 10,
                            output_tokens=10,
                            cached_input_tokens=0,
                            cache_write_input_tokens=0,
                            reasoning_tokens=0 if failure == "retry_unknown_tariff" else 3,
                        )
                    ),
                    provider_attempts=(
                        4
                        if failure == "attempt_overflow"
                        else 2
                        if failure == "retry_unknown_tariff"
                        else 1
                    ),
                )
            }
        )
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="hello"),), maximum_output_tokens=100
    )
    original = RequestBudget(project, identity="schedule", maximum_cost_usd=None)
    wrapper = BudgetedCompletion(client, original, reservation, role="assistant")
    expected_error = (
        ProviderPricingUnavailableError
        if failure in {"unknown_tariff", "missing_usage", "retry_unknown_tariff"}
        else ValueError
    )
    with original.scope("cell"), pytest.raises(expected_error, match=message) as raised:
        wrapper.complete(request)
    assert type(raised.value) is expected_error
    assert has_unbounded_response_liability(raised.value)
    assert not classify_retry(raised.value).retryable
    store = RequestBudgetStore(project, "schedule")
    key = sha256_json({"scope": "cell", "role": "assistant", "ordinal": 0})
    receipt = store.read(key)
    assert receipt is not None and receipt.state == "unknown"
    assert not receipt.charge_is_upper_bound and store.has_unbounded_liability()
    raw = store.response(receipt)
    saved = json.loads(raw)
    assert ModelResponse.model_validate(saved["response"]) == client.response
    assert saved["charge_usd"] is None
    resumed = RequestBudget(project, identity="schedule", maximum_cost_usd=0.0000001)
    resumed_wrapper = BudgetedCompletion(client, resumed, reservation, role="assistant")
    with resumed.scope("cell"), pytest.raises(expected_error, match=message) as replayed:
        resumed_wrapper.complete(request)
    assert type(replayed.value) is expected_error
    assert has_unbounded_response_liability(replayed.value)
    assert not classify_retry(replayed.value).retryable
    with resumed.scope("new-cell"), pytest.raises(ValueError, match="complete applicable"):
        resumed_wrapper.complete(request)
    assert client.calls == 1
    assert store.read(key) == receipt and store.response(receipt) == raw


@pytest.mark.parametrize("limit", [None, 1.0])
def test_over_request_charge_retains_paid_response_before_invalid_bound_failure(
    tmp_path: Path, limit: float | None
) -> None:
    """A charge above the actual request bound cannot discard the paid response body.

    Args:
        tmp_path: Isolated request-ledger root for the invalid response and free replay.
        limit: Aggregate cap, or None, with a true per-request reservation in either case.
    """
    project = ProjectStore(tmp_path, "over-request")
    reservation = completion_cost_reservation(
        model=_model(),
        input_usd_per_million_tokens=1,
        output_usd_per_million_tokens=4,
        cached_input_usd_per_million_tokens=1,
        cache_write_usd_per_million_tokens=1,
        maximum_attempts=1,
        maximum_input_tokens=10_000,
        maximum_output_tokens=1,
    )
    client = _PaidClient()
    client.response = client.response.model_copy(
        update={
            "economics": OperationEconomics(
                usage=Usage(input_tokens=9_999, output_tokens=1), provider_attempts=1
            )
        }
    )
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="hello"),), maximum_output_tokens=1
    )
    assert Utf8UpperBoundTokenCounter().count(request) < 9_999 < reservation.maximum_input_tokens
    budget = RequestBudget(project, identity="over-request", maximum_cost_usd=limit)
    wrapper = BudgetedCompletion(client, budget, reservation, role="assistant")
    with (
        budget.scope("cell"),
        pytest.raises(ValueError, match="charge exceeds the admitted") as caught,
    ):
        wrapper.complete(request)
    assert type(caught.value) is ValueError and not classify_retry(caught.value).retryable
    store = RequestBudgetStore(project, "over-request")
    key = sha256_json({"scope": "cell", "role": "assistant", "ordinal": 0})
    receipt = store.read(key)
    assert receipt is not None and receipt.response is not None
    assert receipt.state == "unknown" and not receipt.charge_is_upper_bound
    assert has_unbounded_response_liability(caught.value)
    payload = store.response(receipt)
    assert ModelResponse.model_validate(json.loads(payload)["response"]) == client.response
    assert json.loads(payload)["charge_usd"] is None
    reopened = RequestBudget(project, identity="over-request", maximum_cost_usd=0.000001)
    replay = BudgetedCompletion(client, reopened, reservation, role="assistant")
    with reopened.scope("cell"), pytest.raises(ValueError, match="charge exceeds the admitted"):
        replay.complete(request)
    with reopened.scope("new-cell"), pytest.raises(ValueError, match="resolved earlier charges"):
        replay.complete(request)
    assert client.calls == 1
    assert store.read(key) == receipt and store.response(receipt) == payload


def test_known_charge_can_exceed_an_uncapped_incomplete_tariff_estimate(tmp_path: Path) -> None:
    """An estimate never becomes a hard ceiling when actual observed usage is priceable.

    Args:
        tmp_path: Isolated ledger root for an uncapped request with a nonbinding estimate.
    """
    project = ProjectStore(tmp_path, "known-charge")
    reservation = completion_cost_reservation(
        model=_model(),
        token_prices=prices().model_copy(update={"reasoning_nano_usd_per_million_tokens": None}),
        input_usd_per_million_tokens=1,
        output_usd_per_million_tokens=4,
        cached_input_usd_per_million_tokens=0.1,
        cache_write_usd_per_million_tokens=2,
        maximum_attempts=1,
        maximum_input_tokens=10_000,
        maximum_output_tokens=1,
    )
    client = _PaidClient()
    client.response = client.response.model_copy(
        update={
            "economics": OperationEconomics(
                usage=Usage(
                    input_tokens=9_999,
                    output_tokens=1,
                    cached_input_tokens=0,
                    cache_write_input_tokens=0,
                    reasoning_tokens=0,
                ),
                provider_attempts=1,
            )
        }
    )
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="hello"),), maximum_output_tokens=1
    )
    budget = RequestBudget(project, identity="known-charge", maximum_cost_usd=None)
    wrapper = BudgetedCompletion(client, budget, reservation, role="assistant")
    with budget.scope("cell"):
        assert wrapper.complete(request) == client.response
    store = RequestBudgetStore(project, "known-charge")
    key = sha256_json({"scope": "cell", "role": "assistant", "ordinal": 0})
    receipt = store.read(key)
    assert receipt is not None and receipt.state == "complete"
    assert receipt.charge == pytest.approx(0.010003)
    assert receipt.charge > reservation.attempt_cost_usd(
        input_tokens=Utf8UpperBoundTokenCounter().count(request), output_tokens=1
    )
    assert not store.has_unbounded_liability()


def test_alias_tariffs_price_exactly_the_aliases_the_estimate_prices(tmp_path: Path) -> None:
    """Priced aliases get worst-case tariffs; the decision wire repeats its input per question."""
    write_catalog(tmp_path)
    catalog = load_model_catalog(tmp_path / "models.toml")
    world = catalog.models["world"]
    jev = catalog.models["jev"]
    assert world.capabilities is not None and jev.capabilities is not None
    priced = catalog.model_copy(
        update={
            "models": {
                **catalog.models,
                "world": world.model_copy(
                    update={
                        "capabilities": world.capabilities.model_copy(
                            update={
                                "input_cost_per_million_tokens_usd": 1.0,
                                "cached_input_cost_per_million_tokens_usd": 0.1,
                                "cache_write_cost_per_million_tokens_usd": 1.25,
                                "output_cost_per_million_tokens_usd": 2.0,
                            }
                        )
                    }
                ),
                "jev": jev.model_copy(
                    update={
                        "capabilities": jev.capabilities.model_copy(
                            update={
                                "input_cost_per_million_tokens_usd": 0.5,
                                "output_cost_per_million_tokens_usd": 0.5,
                            }
                        )
                    }
                ),
            }
        }
    )
    tariffs = alias_tariffs(priced)
    # The judge has no price; the embedder prices input only.
    assert set(tariffs) == {"world", "embed", "jev"}
    assert tariffs["world"].input_usd_per_million == 1.25
    assert tariffs["world"].output_usd_per_million == 2.0
    assert tariffs["world"].context_window_tokens == 200_000
    assert tariffs["world"].default_output_tokens == 8_192
    assert tariffs["world"].output_uses_context_bound
    assert tariffs["embed"].output_usd_per_million is None
    decision = tariffs["jev"]
    assert decision.repeated_input == MAX_DECISION_QUESTIONS
    assert decision.default_output_tokens == MAX_DECISION_QUESTIONS * (
        1024 + 512 * MAX_DECISION_CRITERIA
    )
    assert decision.context_window_tokens is None
    assert not decision.output_uses_context_bound


def test_operation_ceiling_of_a_project_without_a_catalog_prices_nothing(
    tmp_path: Path,
) -> None:
    """Without a catalog every request is unpriced, and the receipt records the consent."""
    project = ProjectStore(tmp_path, "case")
    project.initialize(ProjectConfig(project_id="case"))
    ceiling = operation_spend_ceiling(project, "operation-case")
    ceiling.authorize("stage", ceiling_usd=1.0)
    with pytest.raises(UnpricedDispatchRefused):
        ceiling.reserve(alias="world", url="https://fixture.invalid/v1/chat", payload={})
    path = save_spend_receipt(project, "operation-case", ceiling, "exp eval case")
    receipt = json.loads(path.read_text())
    assert path.parent == project.paths.runtime_directory / "spend" / "operation-case"
    assert receipt["command"] == "exp eval case" and receipt["ceiling_usd"] == 1.0
    assert receipt["accounted_usd"] == 0 and receipt["authorizations"][0]["stage"] == "stage"
    with pytest.raises(ValueError, match="spend operation"):
        operation_spend_ceiling(project, "../escape")
