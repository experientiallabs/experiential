"""Tests for the native attempt-accounting registry's waterfall reservations."""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime
from typing import Literal, cast

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models import ModelCapabilities
from exp.common.models.catalog import (
    GatewayDeploymentCapabilities,
    GatewayDeploymentMetadata,
    GatewayRungDispatchPolicy,
    GatewayTokenPrices,
)
from exp.common.models.dispatch_policy import GatewayThrottleRedialPolicy
from exp.common.models.gateway_catalog import ExactModelDeployment, FailoverMode
from exp.common.models.gateway_chains import ModelExecutionStage
from exp.runtime.gateway import disconnect_estimate, native_recovery
from exp.runtime.gateway.attempt_tokens import counted_input_tokens
from exp.runtime.gateway.budgets import (
    BudgetReservationRejected,
    BudgetScopeKind,
    maximum_attempt_cost_nano_usd,
)
from exp.runtime.gateway.contracts import (
    AuthorizationSnapshot,
    DirectTarget,
    GatewayApiSurface,
    GatewayEvent,
    GatewayEventKind,
    GatewayFailure,
    GatewayFailureClass,
    GatewayMessage,
    GatewayRequest,
    GatewayServiceTierAdmission,
    GatewayServiceTierSettlement,
    GatewayUsage,
)
from exp.runtime.gateway.execution_snapshot import ExecutionSnapshot
from exp.runtime.gateway.ledger import AttemptRejectedError
from exp.runtime.gateway.native_accounting import (
    NativeAttemptAccounting,
    NativeBridgeError,
)
from exp.runtime.gateway.native_accounting_recovery import settle_swept
from exp.runtime.gateway.native_components import SyncWriteLedger
from exp.runtime.gateway.native_execution import (
    InflightRequest,
    deployment_health_key,
    rung_load_key,
)
from exp.runtime.gateway.native_recovery import record_session_outcome, session_cache_key
from exp.runtime.gateway.native_recovery_test import RecoveryHostFake, recovery_entry
from exp.runtime.gateway.native_request_policy import restrict_fallbacks
from exp.runtime.gateway.native_settlement import (
    failure_from_boundary_payload,
    ledger_failure,
    terminal_from_settlement,
)
from exp.runtime.gateway.native_settlement_quote import settlement_reply
from exp.runtime.gateway.recovery import (
    FrozenRecoveryBinding,
    RecoveryHost,
    RecoveryLease,
    RecoveryObservation,
    RecoverySnapshot,
    SessionCacheKey,
    SessionRecoveryRegistry,
)
from exp.runtime.gateway.recovery_test import Clock, eligible
from exp.runtime.gateway.request_policy import GatewayRequestPolicy, GatewayRoutingPolicy
from exp.runtime.gateway.reservation_tokenizer import reservation_encoder
from exp.runtime.gateway.response_extensions import GatewayResponseExtensions
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.rung_admission import RungLoadKey, RungLoadRegistry, RungShed, _RungLoad
from exp.runtime.openai_protocol.errors import (
    THROTTLED_RETRY_AFTER_SECONDS,
    public_failure_error,
)

_DIGEST = "a" * 64


def _deployment(
    deployment_id: str,
    *,
    connection_sha256: str,
    dispatch: GatewayRungDispatchPolicy | None = None,
) -> ExactModelDeployment:
    """Build one deployment in the shared certified exact-model pool."""
    return ExactModelDeployment(
        deployment_id=deployment_id,
        source_alias=deployment_id,
        exact_model_id="exact-one",
        connection=f"connection-{deployment_id}",
        provider="openai",
        provider_model="provider-model",
        connection_sha256=connection_sha256,
        capabilities_sha256="d" * 64,
        capabilities=ModelCapabilities(maximum_output_tokens=128_000),
        gateway=GatewayDeploymentMetadata(
            capabilities=GatewayDeploymentCapabilities(supports_streaming=True),
            dispatch=dispatch,
        ),
    )


def _authorization(catalog_sha256: str) -> AuthorizationSnapshot:
    """Build one direct authority snapshot pinned to the test catalog."""
    return AuthorizationSnapshot(
        request_id="request-one",
        organization_id="organization-one",
        identity_id="identity-one",
        virtual_key_id="key-one",
        alias="public-model",
        alias_revision_id="revision-one",
        target=DirectTarget(pool_id="pool-one"),
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        catalog_sha256=catalog_sha256,
        canonical_request_sha256=_DIGEST,
        deadline_monotonic=1.0,
    )


def _request() -> GatewayRequest:
    """Build one canonical request for physical execution tests."""
    return GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="hello"),),
    )


def _route(
    deployments: tuple[ExactModelDeployment, ...],
    *,
    refusal_failover: bool = False,
) -> GatewayRoute:
    """Build one frozen certified route with a live request deadline."""
    authorization = _authorization(_DIGEST).model_copy(
        update={
            "deadline_monotonic": time.monotonic() + 30,
            "refusal_failover": refusal_failover,
        }
    )
    return GatewayRoute(
        snapshot=ExecutionSnapshot(
            authorization=authorization,
            exact_model_id="exact-one",
            pool_id="pool-one",
            deployment_ids=tuple(item.deployment_id for item in deployments),
        ),
        deployment=deployments[0],
        fallback_deployments=deployments[1:],
        route_reason="direct",
    )


def test_typed_preflight_rejection_survives_public_and_ledger_terminal() -> None:
    """Expected unavailable root preflight never becomes an internal-error settlement."""
    ledger = _RecordingLedger()
    ledger.typed_rejection = GatewayFailure(
        failure_class=GatewayFailureClass.UNAVAILABLE,
        safe_message="root funding preflight is unavailable",
    )
    accounting = NativeAttemptAccounting(ledger)
    route = _route((_deployment("first", connection_sha256="b" * 64),))
    entry = InflightRequest(
        authorization=route.snapshot.authorization,
        route=route,
        request=_request(),
        deadline_monotonic=time.monotonic() + 10,
    )
    accounting.register(entry)
    with pytest.raises(NativeBridgeError) as raised:
        accounting.start_attempt(
            json.dumps({"request_id": entry.authorization.request_id, "attempt_ordinal": 0})
        )
    assert json.loads(raised.value.public_error_json)["status_code"] == 503
    assert ledger.finished_requests == [ledger.typed_rejection]
    assert not ledger.started


class _RecordingLedger:
    """Blocking write-ledger fake recording every waterfall write."""

    def __init__(self) -> None:
        """Start with empty write logs and no scripted rejections."""
        self.started: list[JsonObject] = []
        self.started_request_ids: set[str] = set()
        self.finished: list[JsonObject] = []
        self.terminal_events: list[GatewayEvent | None] = []
        self.service_tiers: list[GatewayServiceTierSettlement | None] = []
        self.upstream_providers: list[str | None] = []
        self.first_token_times: list[datetime | None] = []
        self.web_search_requests: list[int | None] = []
        self.tool_search_requests: list[int | None] = []
        self.rate_limit_settlements: list[JsonObject] = []
        self.finished_requests: list[GatewayFailure] = []
        self.request_search_meters: list[int] = []
        self.budget_rejections: dict[str, BudgetScopeKind | BudgetReservationRejected] = {}
        self.fail_finishes = 0
        self.priced: list[dict[str, object]] = []
        self.fail_prices = 0
        self.fail_request_finishes = 0
        self.typed_rejection: GatewayFailure | None = None
        self._counter = 0

    def accept_request(self, *, authorization: AuthorizationSnapshot) -> None:
        """Record one accepted request (unused by the registry itself)."""
        del authorization

    def start_attempt(
        self,
        *,
        snapshot: ExecutionSnapshot,
        deployment: ExactModelDeployment,
        attempt_ordinal: int,
        route_depth: int,
        maximum_cost_nano_usd: int | None = None,
        reserved_input_tokens: int | None = None,
        reserved_output_tokens: int | None = None,
        route_reason: str | None = None,
        fallback_reason: str | None = None,
        dispatch_reason: str | None = None,
        preferred_deployment: ExactModelDeployment | None = None,
        service_tier: GatewayServiceTierAdmission | None = None,
    ) -> str:
        """Reserve one recorded attempt row, honoring scripted rejections."""
        del fallback_reason
        if self.typed_rejection is not None:
            raise AttemptRejectedError("root preflight required", failure=self.typed_rejection)
        scope = self.budget_rejections.get(deployment.deployment_id)
        if isinstance(scope, BudgetReservationRejected):
            raise scope
        if scope is not None:
            raise BudgetReservationRejected(scope_kind=scope, reason="scripted")
        self._counter += 1
        self.started_request_ids.add(snapshot.authorization.request_id)
        attempt_id = f"attempt-{self._counter}"
        self.started.append(
            {
                "attempt_id": attempt_id,
                "deployment_id": deployment.deployment_id,
                "attempt_ordinal": attempt_ordinal,
                "route_depth": route_depth,
                "reserved_input_tokens": reserved_input_tokens,
                "reserved_output_tokens": reserved_output_tokens,
                "maximum_cost_nano_usd": maximum_cost_nano_usd,
                "route_reason": route_reason,
                "dispatch_reason": dispatch_reason,
                "preferred_deployment_id": (
                    None if preferred_deployment is None else preferred_deployment.deployment_id
                ),
            }
        )
        return attempt_id

    def price_attempt(self, **settlement: object) -> None:
        """Record one priced settlement's keywords, honoring scripted quote failures."""
        if self.fail_prices > 0:
            self.fail_prices -= 1
            raise RuntimeError("scripted quote failure")
        self.priced.append(dict(settlement))

    def finish_attempt(
        self,
        *,
        attempt_id: str,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool = True,
        first_token_at: datetime | None = None,
        retry_after_seconds: int | None = None,
        ratelimit_limit_requests: int | None = None,
        ratelimit_remaining_requests: int | None = None,
        ratelimit_limit_tokens: int | None = None,
        ratelimit_remaining_tokens: int | None = None,
        upstream_provider: str | None = None,
        web_search_requests: int | None = None,
        tool_search_requests: int | None = None,
        service_tier: GatewayServiceTierSettlement | None = None,
    ) -> None:
        """Record one settled attempt, tracking harvested rate-limit values apart.

        ``web_search_requests`` and ``tool_search_requests`` default to ``None``
        here (the protocol says ``0``) so a recorded ``None`` proves the
        registry withheld the keyword.
        """
        self.first_token_times.append(first_token_at)
        self.upstream_providers.append(upstream_provider)
        self.web_search_requests.append(web_search_requests)
        self.tool_search_requests.append(tool_search_requests)
        self.terminal_events.append(terminal_event)
        self.service_tiers.append(service_tier)
        if self.fail_finishes > 0:
            self.fail_finishes -= 1
            raise RuntimeError("scripted terminal-write failure")
        self.finished.append(
            {
                "attempt_id": attempt_id,
                "failure_class": None if failure is None else failure.failure_class.value,
                "finalize": finalize_request,
            }
        )
        if any(
            value is not None
            for value in (
                retry_after_seconds,
                ratelimit_limit_requests,
                ratelimit_remaining_requests,
                ratelimit_limit_tokens,
                ratelimit_remaining_tokens,
            )
        ):
            self.rate_limit_settlements.append(
                {
                    "attempt_id": attempt_id,
                    "retry_after_seconds": retry_after_seconds,
                    "ratelimit_limit_requests": ratelimit_limit_requests,
                    "ratelimit_remaining_requests": ratelimit_remaining_requests,
                    "ratelimit_limit_tokens": ratelimit_limit_tokens,
                    "ratelimit_remaining_tokens": ratelimit_remaining_tokens,
                }
            )

    def finish_request(
        self,
        *,
        authorization: AuthorizationSnapshot,
        failure: GatewayFailure,
        certify_no_effects: bool = False,
        web_search_requests: int = 0,
    ) -> bool:
        """Record terminalization and report the fake's exact prior-attempt history."""
        if self.fail_request_finishes:
            self.fail_request_finishes -= 1
            raise RuntimeError("scripted request terminal-write failure")
        self.finished_requests.append(failure)
        self.request_search_meters.append(web_search_requests)
        return certify_no_effects and authorization.request_id not in self.started_request_ids


def _registry(
    *, background_recovery: bool = True, register: bool = True
) -> tuple[NativeAttemptAccounting, _RecordingLedger, InflightRequest]:
    """Compose one registry over a two-deployment certified route."""
    ledger = _RecordingLedger()
    registry = NativeAttemptAccounting(ledger, background_recovery=background_recovery)  # type: ignore[arg-type]
    deployments = (
        _deployment("deployment-a", connection_sha256="b" * 64),
        _deployment("deployment-b", connection_sha256="c" * 64),
    )
    route = _route(deployments)
    entry = InflightRequest(
        authorization=route.snapshot.authorization,
        route=route,
        request=_request(),
        deadline_monotonic=time.monotonic() + 30,
    )
    if register:
        registry.register(entry)
    return registry, ledger, entry


@pytest.mark.parametrize(
    ("surface", "opened", "marker", "has_usage", "expected"),
    [
        (GatewayApiSurface.DECISIONS, False, True, False, True),
        (GatewayApiSurface.DECISIONS, False, False, False, False),
        (GatewayApiSurface.DECISIONS, False, "true", False, False),
        (GatewayApiSurface.DECISIONS, True, True, False, False),
        (GatewayApiSurface.DECISIONS, False, True, True, False),
        (GatewayApiSurface.CHAT_COMPLETIONS, False, True, False, False),
        (GatewayApiSurface.RESPONSES, False, True, False, False),
    ],
)
def test_rejection_evidence_reaches_only_unopened_unmetered_decision_failures(
    surface: GatewayApiSurface,
    opened: bool,
    marker: bool | str,
    has_usage: bool,
    expected: bool,
) -> None:
    """Only explicit native evidence can release a decision's unobserved liability."""
    registry, ledger, entry = _registry()
    entry.authorization = entry.authorization.model_copy(update={"surface": surface})
    registry.settle(
        json.dumps(
            {
                "request_id": entry.authorization.request_id,
                "attempt_id": "attempt-one",
                "outcome": "failed",
                "usage": {"input_tokens": 7, "output_tokens": 3} if has_usage else None,
                "failure": {"failure_class": "provider_authentication", "safe_message": "rejected"},
                "opened": opened,
                "decision_provider_rejected": marker,
            }
        )
    )
    event = ledger.terminal_events[-1]
    assert event is not None
    assert event.decision_provider_rejected is expected
    assert (event.usage is not None) is has_usage


@pytest.mark.parametrize("frozen_bound", (2_048, 100_000))
def test_attempt_token_and_money_reservations_use_the_frozen_payload_bound(
    frozen_bound: int,
) -> None:
    """Omitted public caps cannot reserve less than the selected wire may generate."""
    registry, ledger, entry = _registry()
    deployment = entry.route.deployment.model_copy(
        update={
            "gateway": GatewayDeploymentMetadata(
                prices=GatewayTokenPrices(
                    input_nano_usd_per_million_tokens=1_000_000,
                    output_nano_usd_per_million_tokens=2_000_000,
                )
            )
        }
    )
    entry.route = entry.route.model_copy(update={"deployment": deployment})
    entry.reserved_output_tokens_by_depth = (frozen_bound, 128_000)
    _start(registry, ordinal=0)
    assert isinstance(entry.request, GatewayRequest)
    assert entry.request.maximum_output_tokens is None
    row = ledger.started[-1]
    assert row["reserved_output_tokens"] == frozen_bound
    assert row["maximum_cost_nano_usd"] == maximum_attempt_cost_nano_usd(
        entry.request.model_copy(update={"maximum_output_tokens": frozen_bound}), deployment
    )


@pytest.mark.parametrize("served", ("priority", "default", None))
@pytest.mark.parametrize("retry", ("direct", "explicit", "sweep"))
def test_service_tier_evidence_survives_every_settlement_path(
    served: Literal["priority", "default"] | None, retry: str
) -> None:
    """Recovery binds the original observation to the same immutable attempt cards."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    attempt_id = str(started["attempt_id"])
    admission = GatewayServiceTierAdmission(
        requested="priority",
        standard_prices=GatewayTokenPrices(
            input_nano_usd_per_million_tokens=1_000_000,
            output_nano_usd_per_million_tokens=2_000_000,
        ),
        requested_prices=GatewayTokenPrices(
            input_nano_usd_per_million_tokens=2_000_000,
            output_nano_usd_per_million_tokens=4_000_000,
        ),
    )
    entry.attempt_service_tiers[attempt_id] = admission
    payload: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": attempt_id,
        "outcome": "completed",
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "finalize": True,
        "service_tier": {
            "served": served,
            "resolution": "missing" if served is None else "confirmed",
        },
    }
    encoded = json.dumps(payload)
    if retry != "direct":
        ledger.fail_finishes = 1
        with pytest.raises(NativeBridgeError):
            registry.settle(encoded)
        assert entry.pending_settlement == payload
    if retry == "sweep":
        registry.sweep_expired()
    else:
        registry.settle(encoded)
    expected = admission.settlement(
        served=served, resolution="missing" if served is None else "confirmed"
    )
    assert ledger.service_tiers[-1] == expected
    assert registry.entry(entry.authorization.request_id) is None
    registry.settle(encoded)
    assert len(ledger.finished) == 1


@pytest.mark.parametrize("partial_usage", (False, True))
@pytest.mark.parametrize("retry", ("direct", "explicit", "sweep"))
def test_disconnect_usage_evidence_survives_every_settlement_path(
    partial_usage: bool, retry: str
) -> None:
    """Observed partial meters never erase the trusted incomplete-usage hold evidence."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    payload: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": started["attempt_id"],
        "outcome": "failed",
        "usage": {"input_tokens": 7, "output_tokens": 3} if partial_usage else None,
        "failure": {"failure_class": "cancelled", "safe_message": "caller disconnected"},
        "finalize": True,
        "opened": partial_usage,
        "dispatched": True,
        "usage_incomplete_due_to_disconnect": True,
    }
    encoded = json.dumps(payload)
    if retry != "direct":
        ledger.fail_finishes = 1
        with pytest.raises(NativeBridgeError):
            registry.settle(encoded)
        assert entry.pending_settlement == payload
        assert ledger.terminal_events[-1] is not None
        assert ledger.terminal_events[-1].usage_incomplete_due_to_disconnect is True
    if retry == "sweep":
        registry.sweep_expired()
    else:
        registry.settle(encoded)
    terminal = ledger.terminal_events[-1]
    assert terminal is not None
    assert terminal.usage_incomplete_due_to_disconnect is True
    assert (terminal.usage is not None) is partial_usage
    if terminal.usage is not None:
        assert terminal.usage.input_tokens == 7
        assert terminal.usage.output_tokens == 3
    assert registry.entry(entry.authorization.request_id) is None
    assert len(ledger.finished) == 1


@pytest.mark.parametrize("retry", ["direct", "sweep"])
def test_opened_disconnect_estimates_cache_reads_from_the_organizations_settled_share(
    retry: str,
) -> None:
    """The org's settled cached fraction fills the cache-read leg, frozen for an exact replay."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    registry._loads.record_settle(  # noqa: SLF001 - seeding the EWMA the settle path reads
        rung_load_key(entry.route.deployments[0]),
        entry.authorization.organization_id,
        cached_tokens=900,
        input_tokens=1_000,
    )
    encoded = json.dumps(
        {
            "request_id": entry.authorization.request_id,
            "attempt_id": started["attempt_id"],
            "outcome": "failed",
            "usage": None,
            "failure": {"failure_class": "cancelled", "safe_message": "caller disconnected"},
            "finalize": True,
            "opened": True,
            "dispatched": True,
            "usage_incomplete_due_to_disconnect": True,
            "streamed_output": {"text": "partial", "reasoning": "", "images": 0},
        }
    )
    if retry == "sweep":
        ledger.fail_finishes = 1
        with pytest.raises(NativeBridgeError):
            registry.settle(encoded)
        # The live signal moves before the sweep lands the retained payload.
        registry._loads.record_settle(  # noqa: SLF001 - moving the EWMA the replay must ignore
            rung_load_key(entry.route.deployments[0]),
            entry.authorization.organization_id,
            cached_tokens=0,
            input_tokens=1_000_000,
        )
        registry.sweep_expired()
    else:
        registry.settle(encoded)
    terminal = ledger.terminal_events[-1]
    assert terminal is not None and terminal.usage is not None
    assert terminal.usage_estimated is True
    counted = counted_input_tokens(entry.request)
    assert terminal.usage.input_tokens == counted
    assert terminal.usage.cached_input_tokens == int(counted * 0.9)
    assert len(ledger.finished) == 1


@pytest.mark.parametrize(("cap", "expected_output"), [(500, 500), (None, None)])
def test_unreported_truncation_settles_its_budget_as_an_estimate_not_unknown(
    cap: int | None, expected_output: int | None
) -> None:
    """A usage-less capped stop (Meta muse, 2026-10-17) bills the dispatched output budget."""
    registry, ledger, entry = _registry()
    entry.request = entry.request.model_copy(update={"maximum_output_tokens": cap})
    started = _start(registry, ordinal=0)
    registry.settle(
        json.dumps(
            {
                "request_id": entry.authorization.request_id,
                "attempt_id": started["attempt_id"],
                "outcome": "incomplete",
                "usage": None,
                "tool_names": [],
                "failure": None,
                "finalize": True,
                "opened": True,
                "dispatched": True,
                "usage_unreported_truncation": True,
                "streamed_output": {"text": "visible output"},
            }
        )
    )
    terminal = ledger.terminal_events[-1]
    assert terminal is not None and terminal.usage is not None
    assert terminal.usage_estimated is True
    assert terminal.usage.input_tokens == counted_input_tokens(entry.request)
    streamed = len(reservation_encoder().encode_ordinary("visible output"))
    assert terminal.usage.output_tokens == (expected_output or streamed)


@pytest.mark.parametrize(("cap", "expected_output"), [(16, 16), (None, 206)])
def test_reported_output_past_the_callers_ceiling_settles_at_the_ceiling(
    cap: int | None, expected_output: int
) -> None:
    """A lane that overshoots the caller's max_tokens bills the ceiling, the sweep included."""
    registry, ledger, entry = _registry()
    entry.request = entry.request.model_copy(update={"maximum_output_tokens": cap})
    started = _start(registry, ordinal=0)
    registry.settle(
        json.dumps(
            {
                "request_id": entry.authorization.request_id,
                "attempt_id": started["attempt_id"],
                "outcome": "completed",
                "usage": {"input_tokens": 12, "output_tokens": 206, "reasoning_tokens": 203},
                "tool_names": [],
                "failure": None,
                "finalize": True,
                "opened": True,
                "dispatched": True,
            }
        )
    )
    terminal = ledger.terminal_events[-1]
    assert terminal is not None and terminal.usage is not None
    assert terminal.usage.output_tokens == expected_output
    assert terminal.usage.reasoning_tokens == min(203, expected_output)
    assert terminal.usage.input_tokens == 12


def test_unreported_truncation_marker_rejects_inconsistent_evidence() -> None:
    """Failed, completed, or undispatched work cannot claim an unreported truncation."""
    base: JsonObject = {
        "attempt_id": "attempt-one",
        "outcome": "incomplete",
        "usage": None,
        "opened": True,
        "dispatched": True,
        "usage_unreported_truncation": True,
    }
    for patch in (
        {"dispatched": False},
        {"outcome": "completed"},
        {"outcome": "failed", "failure": {"failure_class": "timeout", "safe_message": "slow"}},
    ):
        with pytest.raises(ValueError, match="unreported truncation"):
            terminal_from_settlement({**base, **patch})


@pytest.mark.parametrize("first_fraction", [0.0, 0.9])
def test_concurrent_disconnect_estimates_share_one_frozen_fraction(
    monkeypatch: pytest.MonkeyPatch, first_fraction: float
) -> None:
    """A delayed duplicate cannot replace the first frozen sample, including an explicit zero."""
    registry, _ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    payload: JsonObject = {
        "attempt_id": started["attempt_id"],
        "outcome": "failed",
        "failure": {"failure_class": "cancelled", "safe_message": "caller disconnected"},
        "usage": None,
        "opened": True,
        "dispatched": True,
        "usage_incomplete_due_to_disconnect": True,
        "streamed_output": {"text": "partial"},
    }
    reading, release = threading.Event(), threading.Event()
    results: list[GatewayEvent] = []
    errors: list[BaseException] = []
    owner = threading.current_thread()

    def racing_fraction(
        loads: RungLoadRegistry | None, current: InflightRequest, attempt_id: object
    ) -> float:
        """Pause the older sample until the competing settlement freezes its sample."""
        assert current is entry and attempt_id == started["attempt_id"]
        if threading.current_thread() is owner:
            return first_fraction
        reading.set()
        assert release.wait(5)
        return 0.3

    def estimate() -> None:
        """Retain the delayed caller's actual terminal or surface its thread failure."""
        try:
            results.append(disconnect_estimate.settled_terminal(payload, entry)[0])
        except BaseException as error:  # noqa: BLE001 - thread failures must reach the assertion.
            errors.append(error)

    monkeypatch.setattr(disconnect_estimate, "_recent_cached_fraction", racing_fraction)
    worker = threading.Thread(target=estimate)
    worker.start()
    try:
        assert reading.wait(5)
        first = disconnect_estimate.settled_terminal(payload, entry)[0]
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive() and not errors
    assert results == [first]
    assert entry.estimated_cache_fractions[str(started["attempt_id"])] == first_fraction


@pytest.mark.parametrize("retry", ["direct", "sweep"])
@pytest.mark.parametrize("observed_write", [False, True])
def test_estimated_cache_pricing_uses_actual_child_without_creating_observed_evidence(
    monkeypatch: pytest.MonkeyPatch, retry: str, observed_write: bool
) -> None:
    """Child pricing reads only its org/rung sample and never feeds estimates back into evidence."""
    registry, ledger, entry = _registry()
    registry.recovery_host = RecoveryHostFake()
    entry.route = entry.route.model_copy(
        update={
            "snapshot": entry.route.snapshot.model_copy(
                update={
                    "model_stages": tuple(
                        ModelExecutionStage(
                            stage_index=depth,
                            exact_model_id="child-model"
                            if depth
                            else entry.route.snapshot.exact_model_id,
                            pool_id="child-pool" if depth else entry.route.snapshot.pool_id,
                            deployment_ids=(deployment.deployment_id,),
                        )
                        for depth, deployment in enumerate(entry.route.deployments)
                    )
                }
            )
        }
    )
    first = _start(registry, ordinal=0)
    failure: JsonObject = {
        "failure_class": "provider_internal",
        "safe_message": "provider unavailable",
        "retryable_same_deployment": False,
        "failover_eligible": True,
    }
    _settle(
        registry,
        attempt_id=str(first["attempt_id"]),
        outcome="failed",
        finalize=False,
        failure=failure,
    )
    started = _start(registry, ordinal=1, current_depth=0, failure=failure)
    assert started["route_depth"] == 1
    for depth, cached in ((0, 100), (1, 900)):
        registry.loads.record_settle(
            rung_load_key(entry.route.deployments[depth]),
            entry.authorization.organization_id,
            cached_tokens=cached,
            input_tokens=1_000,
        )
    registry.loads.record_settle(
        rung_load_key(entry.route.deployments[1]),
        "other-organization",
        cached_tokens=200,
        input_tokens=1_000,
    )
    recorded = set(entry.recovery_recorded_attempts)
    sessions = dict(registry.recovery._sessions)

    def reject_estimated_sample(
        key: RungLoadKey, organization_id: str, *, cached_tokens: int, input_tokens: int
    ) -> None:
        """An estimated terminal must never reach the observed fairness/EWMA writer."""
        pytest.fail("estimated cache pricing fed the observed cache registry")

    monkeypatch.setattr(registry.loads, "record_settle", reject_estimated_sample)
    payload = json.dumps(
        {
            "request_id": entry.authorization.request_id,
            "attempt_id": started["attempt_id"],
            "outcome": "failed",
            "usage": {"input_tokens": 1_000, "output_tokens": 1, "cache_creation_input_tokens": 800}
            if observed_write
            else None,
            "failure": {"failure_class": "cancelled", "safe_message": "caller disconnected"},
            "finalize": True,
            "opened": True,
            "dispatched": True,
            "usage_incomplete_due_to_disconnect": True,
            "streamed_output": {"text": "partial"},
        }
    )
    if retry == "sweep":
        ledger.fail_finishes = 1
        with pytest.raises(NativeBridgeError):
            registry.settle(payload)
        registry.sweep_expired()
    else:
        registry.settle(payload)
    registry.settle(payload)
    terminal = ledger.terminal_events[-1]
    assert terminal is not None and terminal.usage is not None and terminal.usage_estimated
    expected_read = 200 if observed_write else int(counted_input_tokens(entry.request) * 0.9)
    assert terminal.usage.cached_input_tokens == expected_read
    assert terminal.usage.cache_creation_input_tokens == (800 if observed_write else None)
    assert terminal.usage.cache_creation_1h_input_tokens is None
    assert entry.recovery_recorded_attempts == recorded
    assert registry.recovery._sessions == sessions
    assert not entry.cache_recorded_attempts
    assert len(ledger.finished) == 2


@pytest.mark.parametrize("retry", ["direct", "sweep"])
def test_estimated_disconnect_preserves_search_charges_and_receipt_time_without_cache_proof(
    monkeypatch: pytest.MonkeyPatch, retry: str
) -> None:
    """Known request operations survive an absent meter exactly once, without estimated warmth."""
    registry, ledger, entry = _registry()
    registry.recovery_host = RecoveryHostFake()
    started = _start(registry, ordinal=0)
    attempt_id = str(started["attempt_id"])
    clock = Clock()
    clock.now = 1000
    monkeypatch.setattr(registry.recovery, "observation_time", lambda: clock.now)
    original = disconnect_estimate._text_tokens

    def delayed_tokens(text: str, overflow: int) -> int:
        """Tokenization happens only after the first validated receipt timestamp is retained."""
        assert entry.recovery_observed_at[attempt_id] == 1000
        clock.now = 1100
        return original(text, overflow)

    monkeypatch.setattr(disconnect_estimate, "_text_tokens", delayed_tokens)
    payload = json.dumps(
        {
            "request_id": entry.authorization.request_id,
            "attempt_id": attempt_id,
            "outcome": "failed",
            "failure": {"failure_class": "cancelled", "safe_message": "cut"},
            "usage": None,
            "tool_names": [],
            "dispatched": True,
            "opened": True,
            "finalize": True,
            "usage_incomplete_due_to_disconnect": True,
            "streamed_output": {"text": "visible output"},
            "web_search_requests": 2,
            "tool_search_requests": 3,
        }
    )
    if retry == "sweep":
        ledger.fail_finishes = 1
        with pytest.raises(NativeBridgeError):
            registry.settle(payload)
        registry.sweep_expired()
    else:
        registry.settle(payload)
    registry.settle(payload)
    terminal = ledger.terminal_events[-1]
    assert terminal is not None and terminal.usage_estimated and terminal.usage is not None
    assert terminal.usage.web_search_requests == 2 and terminal.usage.tool_search_requests == 3
    assert ledger.web_search_requests[-1] == 2 and ledger.tool_search_requests[-1] == 3
    assert len(ledger.finished) == 1
    assert entry.recovery_observed_at[attempt_id] == 1000
    assert not entry.recovery_recorded_attempts
    assert not registry.recovery._sessions
    assert (
        registry.loads.cached_fraction(
            rung_load_key(entry.route.deployment), entry.authorization.organization_id
        )
        == 0
    )


@pytest.mark.parametrize("retry", ["direct", "sweep"])
@pytest.mark.parametrize(
    "surface", [GatewayApiSurface.CHAT_COMPLETIONS, GatewayApiSurface.DECISIONS]
)
@pytest.mark.parametrize("opened", [False, True])
def test_opened_disconnect_settles_an_estimated_meter_on_every_path(
    opened: bool, surface: GatewayApiSurface, retry: str
) -> None:
    """An accepted request the caller abandoned prices its prompt and streamed text once."""
    registry, ledger, entry = _registry()
    entry.authorization = entry.authorization.model_copy(update={"surface": surface})
    started = _start(registry, ordinal=0)
    payload: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": started["attempt_id"],
        "outcome": "failed",
        "usage": None,
        "failure": {"failure_class": "cancelled", "safe_message": "caller disconnected"},
        "finalize": True,
        "opened": opened,
        "dispatched": True,
        "usage_incomplete_due_to_disconnect": True,
        "streamed_output": {
            "text": "The sky is blue because",
            "reasoning": "",
            "text_overflow_chars": 0,
            "reasoning_overflow_chars": 0,
        },
    }
    encoded = json.dumps(payload)
    if retry == "sweep":
        ledger.fail_finishes = 1
        with pytest.raises(NativeBridgeError):
            registry.settle(encoded)
        registry.sweep_expired()
    else:
        registry.settle(encoded)
    terminal = ledger.terminal_events[-1]
    assert terminal is not None
    assert terminal.usage_incomplete_due_to_disconnect is True
    estimated = opened and surface is not GatewayApiSurface.DECISIONS
    assert terminal.usage_estimated is estimated
    if estimated:
        assert terminal.usage is not None
        assert terminal.usage.input_tokens == counted_input_tokens(entry.request) > 0
        assert terminal.usage.output_tokens == len(
            reservation_encoder().encode_ordinary("The sky is blue because")
        )
        assert terminal.usage.reasoning_tokens == 0
    else:
        assert terminal.usage is None
    assert registry.entry(entry.authorization.request_id) is None
    assert len(ledger.finished) == 1


@pytest.mark.parametrize(
    ("outcome", "dispatched", "usage"),
    (
        ("failed", False, None),
        ("completed", True, None),
        ("completed", True, {"input_tokens": 7, "output_tokens": 3}),
    ),
)
def test_predispatch_and_provider_terminal_settlements_do_not_invent_disconnect_evidence(
    outcome: str, dispatched: bool, usage: JsonObject | None
) -> None:
    """No terminal meter is different from the native witness of an interrupted provider."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    registry.settle(
        json.dumps(
            {
                "request_id": entry.authorization.request_id,
                "attempt_id": started["attempt_id"],
                "outcome": outcome,
                "usage": usage,
                "failure": (
                    {"failure_class": "cancelled", "safe_message": "cancelled before dispatch"}
                    if outcome == "failed"
                    else None
                ),
                "dispatched": dispatched,
                "finalize": True,
            }
        )
    )
    terminal = ledger.terminal_events[-1]
    assert terminal is not None
    assert terminal.usage_incomplete_due_to_disconnect is False


@pytest.mark.parametrize("opened", [None, False, True])
@pytest.mark.parametrize("paid_prework", [False, True])
def test_settlement_preserves_private_execution_observation(
    opened: bool | None, paid_prework: bool
) -> None:
    """The write seam receives witnessed facts without a meter or customer waiver."""
    registry, ledger, entry = _registry(background_recovery=False)
    entry.no_paid_prework = not paid_prework
    started = _start(registry, ordinal=0)
    payload: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": started["attempt_id"],
        "outcome": "failed",
        "usage": None,
        "failure": {"failure_class": "transport", "safe_message": "transport failed"},
        "finalize": True,
    }
    if opened is not None:
        payload["opened"] = opened
    registry.settle(json.dumps(payload))
    terminal = ledger.terminal_events[-1]
    assert terminal is not None
    assert terminal.attempt_stream_opened is opened
    assert terminal.attempt_paid_prework is (None if opened is None else paid_prework)
    assert terminal.usage is None
    assert not terminal.accounting_release_reservation
    assert not terminal.decision_provider_rejected
    registry.close()


def _start(
    registry: NativeAttemptAccounting,
    *,
    ordinal: int,
    current_depth: int | None = None,
    failure: JsonObject | None = None,
    request_id: str = "request-one",
    throttle_backoff: bool = False,
    tool_search_round: bool = False,
) -> JsonObject:
    """Call one start_attempt with the data plane's wire shape."""
    return json.loads(
        registry.start_attempt(
            json.dumps(
                {
                    "request_id": request_id,
                    "attempt_ordinal": ordinal,
                    "current_depth": current_depth,
                    "failure": failure,
                    "throttle_backoff": throttle_backoff,
                    "tool_search_round": tool_search_round,
                }
            )
        )
    )


def _settle(
    registry: NativeAttemptAccounting,
    *,
    attempt_id: str,
    outcome: str,
    finalize: bool,
    failure: JsonObject | None = None,
    request_id: str = "request-one",
) -> str:
    """Call one settle with the data plane's wire shape."""
    return registry.settle(
        json.dumps(
            {
                "request_id": request_id,
                "attempt_id": attempt_id,
                "outcome": outcome,
                "usage": None,
                "tool_names": [],
                "failure": failure,
                "finalize": finalize,
                "opened": True,
            }
        )
    )


def test_poison_recovery_item_retains_its_meter_without_stopping_later_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing host observation cannot terminate or starve the recovery loop."""
    from unittest.mock import Mock

    from exp.runtime.gateway import native_accounting

    monkeypatch.setattr(NativeAttemptAccounting, "_sweep_loop", lambda self: None)
    ledger = _RecordingLedger()
    accounting = NativeAttemptAccounting(ledger)
    deployments = (_deployment("lead", connection_sha256="b" * 64),)
    first = _admit(accounting, deployments, request_id="poison", organization_id="first")
    second = _admit(accounting, deployments, request_id="healthy", organization_id="second")
    for request_id in ("poison", "healthy"):
        attempt = _start(accounting, ordinal=0, request_id=request_id)
        ledger.fail_finishes = 1
        with pytest.raises(NativeBridgeError):
            _settle(
                accounting,
                attempt_id=str(attempt["attempt_id"]),
                outcome="completed",
                finalize=True,
                request_id=request_id,
            )
    assert first.pending_settlement is not None
    assert second.pending_settlement is not None
    retained = first.pending_settlement
    original = native_accounting.settled_terminal
    good = original(second.pending_settlement, second, loads=accounting.loads)
    with monkeypatch.context() as patch:
        patch.setattr(
            native_accounting,
            "settled_terminal",
            Mock(side_effect=[ValueError("invalid recovery observation"), good]),
        )
        accounting.sweep_expired()
    assert first.pending_settlement == retained
    assert accounting.entry("healthy") is None
    with pytest.raises(NativeBridgeError):
        accounting.require_clear("first")
    accounting.sweep_expired()
    assert accounting.entry("poison") is None
    assert len(ledger.finished) == 2


def test_host_scheduled_recovery_keeps_failed_close_owned_until_acknowledged() -> None:
    """Manual scheduling creates no thread and preserves a failed meter across close."""
    ledger = _RecordingLedger()
    accounting = NativeAttemptAccounting(ledger, background_recovery=False)
    assert accounting._sweeper is None
    deployments = (_deployment("lead", connection_sha256="b" * 64),)
    entry = _admit(accounting, deployments, request_id="request-one")
    attempt = _start(accounting, ordinal=0)
    ledger.fail_finishes = 1
    with pytest.raises(NativeBridgeError):
        _settle(
            accounting, attempt_id=str(attempt["attempt_id"]), outcome="completed", finalize=True
        )
    assert not accounting.close(timeout_seconds=0)
    assert accounting.entry(entry.authorization.request_id) is entry
    with pytest.raises(NativeBridgeError):
        accounting.require_clear("organization-one")
    accounting.sweep_expired()
    assert accounting.close(timeout_seconds=0)
    assert accounting.entry(entry.authorization.request_id) is None
    assert len(ledger.finished) == 1


def _retryable_failure() -> JsonObject:
    """One wire failure the executor may redial on the same deployment."""
    return {
        "failure_class": "provider_internal",
        "safe_message": "provider service failed; retry after a short delay",
        "retryable_same_deployment": True,
        "failover_eligible": True,
    }


@pytest.mark.parametrize("reject_successor", [False, True])
def test_repair_successor_owns_fresh_reservation_without_erasing_prior_unknown(
    reject_successor: bool,
) -> None:
    """A settled unknown first attempt survives both successful and refused repair reservations."""
    registry, ledger, entry = _registry()
    first = _start(registry, ordinal=0)
    _settle(
        registry,
        attempt_id=str(first["attempt_id"]),
        outcome="failed",
        finalize=False,
        failure={"failure_class": "invalid_request", "safe_message": "encrypted item refused"},
    )
    assert ledger.terminal_events[-1] is not None and ledger.terminal_events[-1].usage is None
    assert entry.active_attempt_id is None
    payload = json.dumps(
        {
            "request_id": entry.authorization.request_id,
            "attempt_ordinal": 1,
            "current_depth": 0,
            "reasoning_repair": True,
        }
    )
    if reject_successor:
        ledger.budget_rejections[entry.route.deployment.deployment_id] = BudgetScopeKind.TEAM
        with pytest.raises(NativeBridgeError):
            registry.start_attempt(payload)
        assert len(ledger.started) == 1 and len(ledger.finished) == 1
        assert registry.entry(entry.authorization.request_id) is None
    else:
        second = json.loads(registry.start_attempt(payload))
        assert second["attempt_id"] != first["attempt_id"]
        assert len(ledger.started) == 2 and entry.total_attempts == 2
        assert entry.attempt_counts[0] == 2 and entry.ordinary_attempt_counts[0] == 1
        registry.abandon(json.dumps({"request_id": entry.authorization.request_id}))
        assert len(ledger.finished) == 2
    assert ledger.terminal_events[0] is not None and ledger.terminal_events[0].usage is None


def test_waterfall_reservations_count_every_physical_dispatch() -> None:
    """Ordinals count all dispatches; depth tracks the deployment position."""
    registry, ledger, _entry = _registry()
    first = _start(registry, ordinal=0)
    assert first == {"attempt_id": "attempt-1", "route_depth": 0}
    assert (
        _settle(
            registry,
            attempt_id="attempt-1",
            outcome="failed",
            finalize=False,
            failure=_retryable_failure(),
        )
        == "{}"
    )
    redial = _start(registry, ordinal=1, current_depth=0, failure=_retryable_failure())
    assert redial == {"attempt_id": "attempt-2", "route_depth": 0}
    assert (
        _settle(
            registry,
            attempt_id="attempt-2",
            outcome="failed",
            finalize=False,
            failure=_retryable_failure(),
        )
        == "{}"
    )
    failover = _start(registry, ordinal=2, current_depth=0, failure=_retryable_failure())
    assert failover == {"attempt_id": "attempt-3", "route_depth": 1}
    assert _settle(registry, attempt_id="attempt-3", outcome="completed", finalize=True) == "{}"
    assert [(row["attempt_ordinal"], row["route_depth"]) for row in ledger.started] == [
        (0, 0),
        (1, 0),
        (2, 1),
    ]
    # Every physical dispatch reserves a positive worst-case token window so the
    # platform's token caps bind on the in-flight burst, not only on settlement.
    for row in ledger.started:
        assert isinstance(row["reserved_input_tokens"], int) and row["reserved_input_tokens"] > 0
        assert isinstance(row["reserved_output_tokens"], int) and row["reserved_output_tokens"] > 0
    assert [row["finalize"] for row in ledger.finished] == [False, False, True]
    assert registry.entry("request-one") is None
    assert ledger.finished_requests == []


def test_deployment_budget_rejection_skips_to_the_next_route() -> None:
    """A deployment-scope budget rejection advances without a caller error."""
    registry, ledger, _entry = _registry()
    ledger.budget_rejections["deployment-a"] = BudgetScopeKind.DEPLOYMENT
    started = _start(registry, ordinal=0)
    assert started["route_depth"] == 1
    assert ledger.started[0]["deployment_id"] == "deployment-b"


class _MissingPrice(BudgetReservationRejected):
    """A ledger that refuses to reserve a route with an incomplete price."""

    deployment_failure = GatewayFailure(
        failure_class=GatewayFailureClass.UNAVAILABLE,
        safe_message="Pricing is unavailable for this model. Try another model.",
    )


def test_price_rejection_leaves_a_later_deployment_free_to_serve() -> None:
    """A skipped price check consumes no attempt and leaves no terminal failure."""
    registry, ledger, _entry = _registry()
    ledger.budget_rejections["deployment-a"] = _MissingPrice(
        scope_kind=BudgetScopeKind.DEPLOYMENT, reason="private diagnostic"
    )
    started = _start(registry, ordinal=0)
    assert started["route_depth"] == 1
    assert [row["attempt_ordinal"] for row in ledger.started] == [0]
    assert not ledger.finished_requests


@pytest.mark.parametrize("refuse", [False, True])
@pytest.mark.parametrize("full_depth", [0, 1])
def test_price_skip_preserves_the_other_deployments_capacity_policy(
    refuse: bool, full_depth: int
) -> None:
    """A full sibling may overflow or refuse in either order relative to the skip."""
    ledger = _RecordingLedger()
    registry = NativeAttemptAccounting(ledger)
    pair = (
        _deployment("deployment-a", connection_sha256="b" * 64),
        _deployment(
            "deployment-b",
            connection_sha256="c" * 64,
            dispatch=GatewayRungDispatchPolicy(concurrency_bound=1, saturation="refuse")
            if refuse
            else GatewayRungDispatchPolicy(concurrency_bound=1),
        ),
    )
    if full_depth == 0:
        pair = pair[::-1]
    ledger.budget_rejections["deployment-a"] = _MissingPrice(
        scope_kind=BudgetScopeKind.DEPLOYMENT, reason="private"
    )
    for request_id in ("holder", "caller"):
        _admit(registry, pair, request_id=request_id)
    assert _start(registry, ordinal=0, request_id="holder")["route_depth"] == full_depth
    result = _start(registry, ordinal=0, request_id="caller")
    if refuse:
        assert result["exhausted"] is True
        (terminal,) = ledger.finished_requests
        assert terminal.failure_class is GatewayFailureClass.THROTTLED
        assert terminal.retry_after_seconds
        assert registry.rung_admission_counters() == (1, 0, 1)
    else:
        assert result["route_depth"] == full_depth
        assert ledger.started[-1]["dispatch_reason"] == "saturated_overflow"
        assert not ledger.finished_requests


@pytest.mark.parametrize("throttled_depth", [0, 1])
def test_price_skip_preserves_a_siblings_provider_throttle_window(throttled_depth: int) -> None:
    """The only remaining candidate was unclaimable for a known retry interval."""
    registry, ledger, entry = _registry()
    missing = entry.route.deployments[1 - throttled_depth]
    ledger.budget_rejections[missing.deployment_id] = _MissingPrice(
        scope_kind=BudgetScopeKind.DEPLOYMENT, reason="private"
    )
    registry.health.failed(
        deployment_health_key(entry.authorization, entry.route.deployments[throttled_depth]),
        GatewayFailure(
            failure_class=GatewayFailureClass.THROTTLED,
            safe_message="provider throttled the request",
            retry_after_seconds=20,
        ),
    )
    assert _start(registry, ordinal=0)["exhausted"] is True
    (terminal,) = ledger.finished_requests
    assert terminal.failure_class is GatewayFailureClass.THROTTLED
    assert "throttle window" in terminal.safe_message
    assert terminal.retry_after_seconds
    assert not ledger.started


def test_price_skip_of_a_forced_failover_retires_its_previous_shed() -> None:
    """Once capacity was granted the final reservation failure owns the result."""
    ledger = _RecordingLedger()
    registry = NativeAttemptAccounting(ledger)
    backup, lead = _bounded_pair(1)
    _admit(registry, (backup,), request_id="holder")
    _admit(registry, (lead, backup), request_id="request-one")
    _start(registry, ordinal=0, request_id="holder")
    first = _start(registry, ordinal=0)
    failure: JsonObject = {**_retryable_failure(), "retryable_same_deployment": False}
    _settle(
        registry,
        attempt_id=str(first["attempt_id"]),
        outcome="failed",
        finalize=False,
        failure=failure,
    )
    ledger.budget_rejections[backup.deployment_id] = _MissingPrice(
        scope_kind=BudgetScopeKind.DEPLOYMENT, reason="private"
    )
    result = _start(registry, ordinal=1, current_depth=0, failure=failure)
    assert result["exhausted"] is True
    assert ledger.finished_requests == [_MissingPrice.deployment_failure]
    assert registry.loads.inflight(("deployment-a", "b" * 64)) == 1


@pytest.mark.parametrize("price_last", [False, True])
def test_last_reservation_refusal_decides_the_terminal(price_last: bool) -> None:
    """A real budget and a price refusal on the same route retain distinct remedies."""
    registry, ledger, _entry = _registry()
    missing = _MissingPrice(scope_kind=BudgetScopeKind.DEPLOYMENT, reason="private diagnostic")
    ledger.budget_rejections["deployment-a"] = BudgetScopeKind.DEPLOYMENT if price_last else missing
    ledger.budget_rejections["deployment-b"] = missing if price_last else BudgetScopeKind.DEPLOYMENT
    exhausted = _start(registry, ordinal=0)
    assert exhausted["exhausted"] is True
    assert not ledger.started
    assert registry.entry("request-one") is None
    (failure,) = ledger.finished_requests
    assert exhausted["failure"] == {
        "failure_class": failure.failure_class.value,
        "safe_message": failure.safe_message,
    }
    if price_last:
        assert failure == missing.deployment_failure
    else:
        assert failure.failure_class is GatewayFailureClass.QUOTA_EXCEEDED


def test_non_deployment_budget_rejection_finalizes_with_quota() -> None:
    """A team-scope rejection raises the public quota error and finalizes."""
    registry, ledger, _entry = _registry()
    ledger.budget_rejections["deployment-a"] = BudgetScopeKind.TEAM
    with pytest.raises(NativeBridgeError) as excinfo:
        _start(registry, ordinal=0)
    payload = json.loads(excinfo.value.public_error_json)
    assert payload["status_code"] == 429
    assert payload["code"] == "insufficient_quota"
    assert [failure.failure_class.value for failure in ledger.finished_requests] == [
        "quota_exceeded"
    ]
    assert registry.entry("request-one") is None


def test_exhaustion_finalizes_the_request_with_the_last_failure() -> None:
    """An ineligible failure class exhausts the ladder and finalizes."""
    registry, ledger, _entry = _registry()
    started = _start(registry, ordinal=0)
    assert (
        _settle(
            registry,
            attempt_id=str(started["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure={"failure_class": "invalid_request", "safe_message": "bad request"},
        )
        == "{}"
    )
    exhausted = _start(
        registry,
        ordinal=1,
        current_depth=0,
        failure={
            "failure_class": "invalid_request",
            "safe_message": "bad request",
            "retryable_same_deployment": False,
            "failover_eligible": False,
        },
    )
    assert exhausted["exhausted"] is True
    failure_payload = exhausted["failure"]
    assert isinstance(failure_payload, dict)
    assert failure_payload["failure_class"] == "invalid_request"
    assert [failure.failure_class.value for failure in ledger.finished_requests] == [
        "invalid_request"
    ]
    assert registry.entry("request-one") is None


def test_a_fully_throttled_route_exhausts_as_throttled_not_provider_internal() -> None:
    """Pre-dispatch exhaustion caused only by provider throttle windows is
    caller-facing rate limiting, never platform deadness.

    Production signal (2026-09-04): a single-rung alias whose rung sat inside
    the 30s throttle window after provider 429s reported every shadowed
    request as provider_internal "all exact-model deployments are
    unavailable", misfiling a 429 storm as an outage.
    """
    registry, ledger, entry = _registry()
    # The provider stated its wait, so no paced probe passes the window.
    throttle = GatewayFailure(
        failure_class=GatewayFailureClass.THROTTLED,
        safe_message="provider throttled the request",
        retry_after_seconds=20,
    )
    for deployment in entry.route.deployments:
        registry.health.failed(deployment_health_key(entry.authorization, deployment), throttle)

    exhausted = _start(registry, ordinal=0)

    assert exhausted["exhausted"] is True
    failure_payload = exhausted["failure"]
    assert isinstance(failure_payload, dict)
    assert failure_payload["failure_class"] == "throttled"
    message = str(failure_payload["safe_message"])
    assert "throttle window" in message
    retry_after = failure_payload["retry_after_seconds"]
    assert isinstance(retry_after, int)
    # The advertised Retry-After covers the whole remaining window (floored
    # at the default backoff) and the message names the same wait, so a
    # client honoring the header never retries into the window it was told
    # to sit out.
    assert THROTTLED_RETRY_AFTER_SECONDS <= retry_after <= 30
    assert f"retry in {retry_after}s" in message
    public = public_failure_error(GatewayFailure.model_validate(failure_payload))
    assert public.retry_after_seconds == retry_after
    assert [failure.failure_class.value for failure in ledger.finished_requests] == ["throttled"]
    assert registry.entry("request-one") is None


def test_a_lone_lane_dispatches_the_next_request_after_one_hintless_429() -> None:
    """One 429 with no Retry-After on a single-lane model no longer refuses it.

    Each such 429 used to suppress the lane for the default window on its
    worker, refusing every caller at zero attempts while the provider kept
    serving. The next first dial now takes a paced probe bound to its attempt.
    """
    ledger = _RecordingLedger()
    registry = NativeAttemptAccounting(ledger)  # type: ignore[arg-type]
    route = _route((_deployment("mp-lone-lane", connection_sha256="b" * 64),))
    entry = InflightRequest(
        authorization=route.snapshot.authorization,
        route=route,
        request=_request(),
        deadline_monotonic=time.monotonic() + 30,
    )
    registry.register(entry)
    registry.health.failed(
        deployment_health_key(entry.authorization, entry.route.deployment),
        GatewayFailure(
            failure_class=GatewayFailureClass.THROTTLED,
            safe_message="provider throttled the request: http 429",
        ),
    )

    started = _start(registry, ordinal=0)

    assert started.get("exhausted") is not True
    assert started["route_depth"] == 0
    assert [row["route_depth"] for row in ledger.started] == [0]
    assert not ledger.finished_requests
    key = deployment_health_key(entry.authorization, entry.route.deployment)
    registry.health.succeeded(key, str(started["attempt_id"]))
    assert registry.health.claim(key)


_PINNED_ROUTE_ID = "route_" + "d" * 64


def _pinned_lead_registry(
    *, allow_fallbacks: bool
) -> tuple[NativeAttemptAccounting, _RecordingLedger, InflightRequest]:
    """A direct-provider lead the caller pins, an OpenRouter rung behind.

    The caller sends ``gateway.routing.route_id`` naming the lead lane; with
    ``allow_fallbacks: false`` admission keeps that one rung
    (``restrict_fallbacks``).
    """
    ledger = _RecordingLedger()
    registry = NativeAttemptAccounting(ledger)  # type: ignore[arg-type]
    route = _route(
        (
            _deployment("mp-direct-lead", connection_sha256="b" * 64),
            _deployment("mp-openrouter-sibling", connection_sha256="c" * 64),
        )
    ).model_copy(update={"resolved_route_id": _PINNED_ROUTE_ID})
    request = _request().model_copy(
        update={
            "gateway": GatewayRequestPolicy(
                routing=GatewayRoutingPolicy(
                    route_id=_PINNED_ROUTE_ID, allow_fallbacks=allow_fallbacks
                )
            )
        }
    )
    entry = InflightRequest(
        authorization=route.snapshot.authorization,
        route=restrict_fallbacks(request, route),
        request=request,
        deadline_monotonic=time.monotonic() + 30,
    )
    registry.register(entry)
    return registry, ledger, entry


@pytest.mark.parametrize(
    ("allow_fallbacks", "selection"),
    [
        (False, "gateway.routing.route_id and gateway.routing.allow_fallbacks: false"),
        (True, "gateway.routing.route_id"),
    ],
)
def test_a_throttled_caller_selected_route_names_the_selection_not_every_deployment(
    allow_fallbacks: bool, selection: str
) -> None:
    """A throttle window on the rung the caller pinned names the pin and its remedy.

    The generic "all exact-model deployments are inside a provider throttle
    window" wording reads as a gateway fault while the caller's own request
    excluded the OpenRouter rung. With fallbacks allowed the first dial is
    still the selected rung, and a healthy sibling it may not take must not
    turn the refusal into provider_internal.
    """
    registry, ledger, entry = _pinned_lead_registry(allow_fallbacks=allow_fallbacks)
    assert len(entry.route.deployments) == (2 if allow_fallbacks else 1)
    registry.health.failed(
        deployment_health_key(entry.authorization, entry.route.deployment),
        GatewayFailure(
            failure_class=GatewayFailureClass.THROTTLED,
            safe_message="provider throttled the request: http 429",
        ),
    )

    exhausted = _start(registry, ordinal=0)

    assert exhausted["exhausted"] is True
    failure_payload = exhausted["failure"]
    assert isinstance(failure_payload, dict)
    assert failure_payload["failure_class"] == "throttled"
    message = str(failure_payload["safe_message"])
    retry_after = failure_payload["retry_after_seconds"]
    assert isinstance(retry_after, int)
    assert THROTTLED_RETRY_AFTER_SECONDS <= retry_after <= 30
    assert message == (
        f"the route selected by {selection} is inside a provider throttle window; "
        f"retry in {retry_after}s, or remove {selection} to let the gateway use this "
        "model's other routes"
    )
    assert "exact-model" not in message
    assert not ledger.started
    assert [failure.failure_class.value for failure in ledger.finished_requests] == ["throttled"]


def test_an_unpinned_route_fails_over_past_a_throttled_lead() -> None:
    """Without the caller's pin the same chain serves on OpenRouter inside the lead's window."""
    registry, ledger, entry = _registry()
    registry.health.failed(
        deployment_health_key(entry.authorization, entry.route.deployment),
        GatewayFailure(
            failure_class=GatewayFailureClass.THROTTLED,
            safe_message="provider throttled the request: http 429",
        ),
    )

    started = _start(registry, ordinal=0)

    assert started["route_depth"] == 1
    assert [row["route_depth"] for row in ledger.started] == [1]


def test_an_open_circuit_route_still_dispatches_and_never_reports_throttled() -> None:
    """Circuit-open deployments stay dispatchable through forced claims, so
    the throttled exhaustion class is reserved for real throttle windows."""
    registry, ledger, entry = _registry()
    dead = GatewayFailure(
        failure_class=GatewayFailureClass.PROVIDER_AUTHENTICATION,
        safe_message="provider authentication failed",
    )
    for deployment in entry.route.deployments:
        registry.health.failed(deployment_health_key(entry.authorization, deployment), dead)

    started = _start(registry, ordinal=0)

    assert started["route_depth"] == 0
    assert ledger.finished_requests == []


def test_ordinal_mismatch_is_a_wire_contract_failure() -> None:
    """A desynchronized dispatch count fails closed as an internal error."""
    registry, _ledger, _entry = _registry()
    with pytest.raises(NativeBridgeError):
        _start(registry, ordinal=3)


def test_abandon_without_an_active_attempt_finalizes_the_request_row() -> None:
    """Abandoning an accepted request with no reservation closes the request."""
    registry, ledger, _entry = _registry()
    assert json.loads(registry.abandon(json.dumps({"request_id": "request-one"}))) == {
        "terminalized": True
    }
    assert [failure.failure_class.value for failure in ledger.finished_requests] == ["cancelled"]
    assert registry.entry("request-one") is None


@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("opened", [False, True])
def test_replayed_cancellation_preserves_successful_open_health(opened: bool, swept: bool) -> None:
    """A successful provider open clears prior failures after either durable delivery path."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    key = deployment_health_key(entry.authorization, entry.route.deployment)
    transport = GatewayFailure(
        failure_class=GatewayFailureClass.TRANSPORT, safe_message="fixture transport failure"
    )
    registry.health.failed(key, transport)
    assert not registry.health.suppressed(key)
    data: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": started["attempt_id"],
        "outcome": "failed",
        "failure": {"failure_class": "cancelled", "safe_message": "Input approval withheld."},
        "opened": opened,
        "finalize": True,
    }
    if swept:
        ledger.fail_finishes = 1
        with pytest.raises(NativeBridgeError):
            registry.settle(json.dumps(data))
        assert entry.pending_settlement == data
        registry.sweep_expired()
    else:
        registry.settle(json.dumps(data))
    assert len(ledger.finished) == 1
    assert registry.entry(entry.authorization.request_id) is None
    registry.health.failed(key, transport)
    assert registry.health.suppressed(key) is (not opened)


@pytest.mark.parametrize("swept", [False, True])
def test_graceful_retirements_preserve_retries_prior_failures_and_unknown_usage(
    monkeypatch: pytest.MonkeyPatch, swept: bool
) -> None:
    """Two connection retirements retain both receipts without tripping or healing the circuit."""
    registry, ledger, entry = _registry(background_recovery=False)
    registry.recovery_host = RecoveryHostFake()

    def unexpected_observation(
        recovery: SessionRecoveryRegistry,
        host: RecoveryHost | None,
        observed: InflightRequest,
        attempt_id: str,
        usage: GatewayUsage | None,
        failure: GatewayFailure | None,
    ) -> None:
        """A graceful retirement must produce neither a departure nor a success."""
        if observed is entry:
            raise AssertionError("connection retirement reached recovery history")
        record_session_outcome(recovery, host, observed, attempt_id, usage, failure)

    monkeypatch.setattr(
        "exp.runtime.gateway.native_accounting.record_session_outcome", unexpected_observation
    )
    key = deployment_health_key(entry.authorization, entry.route.deployment)
    transport = GatewayFailure(
        failure_class=GatewayFailureClass.TRANSPORT, safe_message="transport failure"
    )
    registry.health.failed(key, transport)
    for ordinal in range(2):
        started = _start(
            registry,
            ordinal=ordinal,
            current_depth=None if ordinal == 0 else 0,
            failure=None
            if ordinal == 0
            else {
                "failure_class": "transport",
                "safe_message": "transport failure",
                "retryable_same_deployment": True,
                "failover_eligible": True,
            },
        )
        argument = json.dumps(
            {
                "request_id": entry.authorization.request_id,
                "attempt_id": started["attempt_id"],
                "outcome": "failed",
                "failure": {"failure_class": "transport", "safe_message": "transport failure"},
                "usage": None,
                "opened": False,
                "graceful_transport_retirement": True,
                "finalize": ordinal == 1,
            }
        )
        if swept:
            ledger.fail_finishes = 1
            with pytest.raises(NativeBridgeError):
                registry.settle(argument)
            assert entry.pending_settlement == json.loads(argument)
            registry.sweep_expired()
        else:
            registry.settle(argument)
        assert not registry.health.suppressed(key)
    assert len(ledger.finished) == 2
    assert len({row["attempt_id"] for row in ledger.finished}) == 2
    for terminal in ledger.terminal_events:
        assert terminal is not None and terminal.usage is None
        assert not terminal.decision_provider_rejected
        assert not terminal.accounting_release_reservation
    registry.health.failed(key, transport)
    assert registry.health.suppressed(key)


def test_sweep_cancels_the_active_attempt_after_the_deadline() -> None:
    """The deadline sweep closes an unsettled reservation as cancelled."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    entry.deadline_monotonic = time.monotonic() - 60.0
    registry.sweep_expired()
    assert ledger.finished == [
        {
            "attempt_id": started["attempt_id"],
            "failure_class": "cancelled",
            "finalize": True,
        }
    ]
    assert registry.entry("request-one") is None
    assert registry.counters()[1] == 1


@pytest.mark.parametrize("writes", [None, 0, 25])
@pytest.mark.parametrize("fault", ["raise", "provider", "exact_model_id", "organization_id"])
@pytest.mark.parametrize("delivery", ["direct", "retry", "sweep"])
@pytest.mark.parametrize("finalize", [False, True])
def test_recovery_observer_failure_cannot_block_durable_settlement_cleanup(
    writes: int | None,
    fault: Literal["raise", "provider", "exact_model_id", "organization_id"],
    delivery: Literal["direct", "retry", "sweep"],
    finalize: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Both settlement paths release load and finalize despite unusable host scope."""
    ledger = _RecordingLedger()
    registry = NativeAttemptAccounting(ledger, recovery_host=RecoveryHostFake(fault))
    deployments = _bounded_pair(1)
    entry = _admit(registry, deployments, request_id="recovery-fault")
    entry.request = _request().model_copy(
        update={"provider_prompt_cache_key": "xpl-test-session", "prompt_cache_key": "session"}
    )
    deployment = entry.route.deployment
    invalid_scope = (
        RecoveryHostFake()
        .scope_for(deployment, entry.authorization.organization_id)
        .model_copy(update={"provider" if fault == "raise" else fault: "synthetic-private-detail"})
    )
    entry.recovery_bindings[deployment.deployment_id] = FrozenRecoveryBinding(
        deployment.deployment_id,
        deployment.connection_sha256,
        "https://test.invalid",
        deployment.provider_model,
        invalid_scope,
    )
    frozen_bindings = dict(entry.recovery_bindings)
    started = _start(registry, ordinal=0, request_id=entry.authorization.request_id)
    settlement = json.dumps(
        {
            "request_id": entry.authorization.request_id,
            "attempt_id": started["attempt_id"],
            "outcome": "completed",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 5,
                "cached_input_tokens": 50,
                "cache_creation_input_tokens": writes,
            },
            "first_token_at": "2026-09-18T01:02:03+00:00",
            "upstream_provider": "Azure",
            "finalize": finalize,
        }
    )
    if delivery != "direct":
        ledger.fail_finishes = 1
        with pytest.raises(NativeBridgeError):
            registry.settle(settlement)
        assert entry.pending_settlement == json.loads(settlement)
        if delivery == "sweep":
            registry.sweep_expired()
            assert entry.pending_settlement is None
            assert registry.counters()[0] == 1
        else:
            assert registry.settle(settlement) == "{}"
    else:
        assert registry.settle(settlement) == "{}"
    assert len(ledger.finished) == 1 and ledger.finished[0]["finalize"] is finalize
    observed = datetime.fromisoformat("2026-09-18T01:02:03+00:00")
    calls = 1 if delivery == "direct" else 2
    assert ledger.first_token_times == [observed] * calls
    assert ledger.upstream_providers == ["Azure"] * calls
    assert len(ledger.terminal_events) == calls
    for event in ledger.terminal_events:
        assert event is not None and event.usage is not None
        assert event.usage.cache_creation_input_tokens == writes
        assert event.usage.input_tokens == 100
        assert event.usage.cached_input_tokens == 50
    assert registry.loads.inflight(("deployment-a", "b" * 64)) == 0
    assert registry.accounting_healthy
    assert entry.recovery_bindings == frozen_bindings
    assert not entry.recovery_recorded_attempts
    assert not registry.recovery._sessions  # noqa: SLF001 - scope faults must write no evidence.
    assert "synthetic-private-detail" not in caplog.text
    assert caplog.records and all(record.exc_info is None for record in caplog.records)
    if finalize:
        assert registry.entry(entry.authorization.request_id) is None
    else:
        assert registry.entry(entry.authorization.request_id) is entry
        assert entry.active_attempt_id is None
        registry.abandon(json.dumps({"request_id": entry.authorization.request_id}))
    # Another expired request still settles on the next sweep after the host fault.
    other = _admit(registry, deployments, request_id="after-recovery-fault")
    _start(registry, ordinal=0, request_id=other.authorization.request_id)
    other.deadline_monotonic = time.monotonic() - 60
    registry.sweep_expired()
    assert registry.entry(other.authorization.request_id) is None
    assert registry.counters()[1] == 1


def test_rejected_parameter_crosses_the_boundary_only_as_a_string() -> None:
    """The provider-named parameter path survives the failure payload decode."""
    registry, _ledger, _entry = _registry()
    started = _start(registry, ordinal=0)
    assert (
        _settle(
            registry,
            attempt_id=str(started["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure={
                "failure_class": "invalid_request",
                "safe_message": "provider rejected the request",
                "rejected_parameter": "input[1].status",
            },
        )
        == "{}"
    )
    exhausted = _start(
        registry,
        ordinal=1,
        current_depth=0,
        failure={
            "failure_class": "invalid_request",
            "safe_message": "provider rejected the request",
            "rejected_parameter": "input[1].status",
        },
    )
    assert exhausted["exhausted"] is True
    failure_payload = exhausted["failure"]
    assert isinstance(failure_payload, dict)
    assert failure_payload["rejected_parameter"] == "input[1].status"
    # Non-string or empty payload values decode to None, never a coerced str.
    numeric = failure_from_boundary_payload(
        {"failure_class": "invalid_request", "safe_message": "x", "rejected_parameter": 7}
    )
    assert numeric is not None and numeric.rejected_parameter is None
    empty = failure_from_boundary_payload(
        {"failure_class": "invalid_request", "safe_message": "x", "rejected_parameter": ""}
    )
    assert empty is not None and empty.rejected_parameter is None


def _admit(
    registry: NativeAttemptAccounting,
    deployments: tuple[ExactModelDeployment, ...],
    *,
    request_id: str,
    organization_id: str = "organization-one",
    weight: int = 1,
    priority_admission: int = 0,
    failover_mode: FailoverMode = "maximize_availability",
    throttle_cache_threshold: float | None = None,
    throttle_redial: GatewayThrottleRedialPolicy | None = None,
    affinity_fingerprint: bytes | None = None,
    sticky_preferred: bool = False,
    reasoning_pinned_deployment_id: str | None = None,
    cache_placed_deployment_id: str | None = None,
    catalog_sha256: str = _DIGEST,
    no_paid_prework: bool = True,
    fast: bool = False,
) -> InflightRequest:
    """Register one admitted request over the given rung ladder.

    ``reasoning_pinned_deployment_id`` admits the request as a reasoning
    continuation pinned to that rung (route reason ``reasoning_continuation``).
    ``catalog_sha256`` places the request under another catalog revision: its
    health view (circuits, throttle windows) is isolated from the default
    revision's while the physical rung load registry is shared.
    """
    authorization = _authorization(catalog_sha256).model_copy(
        update={
            "request_id": request_id,
            "organization_id": organization_id,
            "fair_share_weight": weight,
            "priority_admission": priority_admission,
            "deadline_monotonic": time.monotonic() + 30,
            "fast": fast,
        }
    )
    route = GatewayRoute(
        snapshot=ExecutionSnapshot(
            authorization=authorization,
            exact_model_id="exact-one",
            pool_id="pool-one",
            deployment_ids=tuple(item.deployment_id for item in deployments),
            failover_mode=failover_mode,
            throttle_cache_threshold=throttle_cache_threshold,
            throttle_redial=throttle_redial,
        ),
        deployment=deployments[0],
        fallback_deployments=deployments[1:],
        route_reason=(
            "direct" if reasoning_pinned_deployment_id is None else "reasoning_continuation"
        ),
        reasoning_pinned_deployment_id=reasoning_pinned_deployment_id,
        cache_placed_deployment_id=cache_placed_deployment_id,
    )
    entry = InflightRequest(
        authorization=authorization,
        route=route,
        request=_request(),
        deadline_monotonic=time.monotonic() + 30,
        no_paid_prework=no_paid_prework,
        affinity_fingerprint=affinity_fingerprint,
        sticky_preferred=sticky_preferred,
    )
    registry.register(entry)
    return entry


def _bounded_pair(
    bound: int,
    *,
    fair_share: bool = False,
) -> tuple[ExactModelDeployment, ExactModelDeployment]:
    """Build a bounded lead rung with an unbounded spill rung behind it."""
    return (
        _deployment(
            "deployment-a",
            connection_sha256="b" * 64,
            dispatch=GatewayRungDispatchPolicy(concurrency_bound=bound, fair_share=fair_share),
        ),
        _deployment("deployment-b", connection_sha256="c" * 64),
    )


def _fast_lane(dispatch: GatewayRungDispatchPolicy) -> ExactModelDeployment:
    """One self-hosted rung carrying a priority card (class_throttles.fast_on_rung)."""
    from exp.common.models import BillingSource
    from exp.common.models.catalog import GatewayServiceTierPrices

    deployment = _deployment(
        "deployment-a",
        connection_sha256="b" * 64,
        dispatch=dispatch.model_copy(update={"upstream_priority": True}),
    )
    card = GatewayServiceTierPrices(
        input_nano_usd_per_million_tokens=2_000_000,
        output_nano_usd_per_million_tokens=8_000_000,
    )
    return deployment.model_copy(
        update={
            "billing_source": BillingSource.HOST_MANAGED,
            "gateway": deployment.gateway.model_copy(
                update={"prices": GatewayTokenPrices(priority=card)}
            ),
        }
    )


class TestFastSplitTerminates:
    """The :fast hard sheds end the ladder walk; they never spin to the deadline."""

    def test_a_free_caller_shed_by_the_split_is_refused_at_once(self) -> None:
        """A soft rung's lower half is full while fast is in flight: refused, not re-forced."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        only = (_fast_lane(GatewayRungDispatchPolicy(concurrency_bound=2)),)
        _admit(registry, only, request_id="request-fast", fast=True)
        for request_id in ("request-1", "request-2"):
            _admit(registry, only, request_id=request_id)
        assert _start(registry, ordinal=0, request_id="request-fast")["route_depth"] == 0
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        started = time.monotonic()
        refused = _start(registry, ordinal=0, request_id="request-2")
        assert time.monotonic() - started < 5
        assert refused["exhausted"] is True
        assert cast("JsonObject", refused["failure"])["failure_class"] == "throttled"

    def test_a_fast_request_shed_on_a_rate_window_overflows_once(self) -> None:
        """A forced fast retry skips the window it shed on, like any forced overflow."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        only = (_fast_lane(GatewayRungDispatchPolicy(concurrency_bound=4, requests_per_minute=1)),)
        for request_id in ("request-fast-1", "request-fast-2"):
            _admit(registry, only, request_id=request_id, fast=True)
        assert _start(registry, ordinal=0, request_id="request-fast-1")["route_depth"] == 0
        started = time.monotonic()
        second = _start(registry, ordinal=0, request_id="request-fast-2")
        assert time.monotonic() - started < 5
        assert second["route_depth"] == 0
        assert ledger.started[-1]["dispatch_reason"] == "saturated_overflow"


class TestLaneSaturation:
    """The worker's default lane bound and refuse-instead-of-overflow (lane_saturation)."""

    def test_default_lane_bound_spills_an_unauthored_rung_sideways(self) -> None:
        """A rung with no authored policy still sheds at the worker's default share."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger, default_lane_bound=1)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        _admit(registry, deployments, request_id="request-1")
        _admit(registry, deployments, request_id="request-2")
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        spilled = _start(registry, ordinal=0, request_id="request-2")
        assert spilled["route_depth"] == 1
        assert ledger.started[1]["dispatch_reason"] == "queue_bound"
        assert ledger.started[1]["preferred_deployment_id"] == "deployment-a"
        assert registry.rung_admission_counters() == (1, 0, 0)

    def test_default_lane_bound_refuses_fast_instead_of_overflowing(self) -> None:
        """Every unauthored rung at its default share: a retryable 429, no dispatch."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger, default_lane_bound=1)
        only = (_deployment("deployment-a", connection_sha256="b" * 64),)
        _admit(registry, only, request_id="request-1")
        _admit(registry, only, request_id="request-2")
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        refused = _start(registry, ordinal=0, request_id="request-2")
        assert refused["exhausted"] is True
        assert refused["known_unbilled"] is True
        failure = cast("JsonObject", refused["failure"])
        assert failure["failure_class"] == "throttled"
        assert failure["retry_after_seconds"] == 5
        # A free caller (the fixture's level 0) hears about Pro priority.
        assert failure["safe_message"] == (
            "This model is at capacity right now. Please retry in a few seconds. "
            "Pro subscribers get priority access when models are busy."
        )
        assert len(ledger.started) == 1
        assert registry.rung_admission_counters() == (1, 0, 1)
        # The refused request is finished, so the slot it never took frees nothing
        # and the next request after a settle admits again.
        started = ledger.started[0]
        _settle(
            registry,
            attempt_id=str(started["attempt_id"]),
            outcome="completed",
            finalize=True,
            request_id="request-1",
        )
        _admit(registry, only, request_id="request-3")
        assert _start(registry, ordinal=0, request_id="request-3")["route_depth"] == 0

    @pytest.mark.parametrize("no_paid_prework", [False, True])
    @pytest.mark.parametrize("prior_attempt", [False, True])
    @pytest.mark.parametrize("write_fails", [False, True])
    def test_capacity_certificate_requires_durable_zero_attempt_proof(
        self, prior_attempt: bool, write_fails: bool, no_paid_prework: bool
    ) -> None:
        """In-memory counters and a swallowed terminal error cannot certify free work."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger, default_lane_bound=1)
        only = (_deployment("deployment-a", connection_sha256="b" * 64),)
        _admit(registry, only, request_id="occupied")
        _admit(registry, only, request_id="refused", no_paid_prework=no_paid_prework)
        _start(registry, ordinal=0, request_id="occupied")
        if prior_attempt:
            ledger.started_request_ids.add("refused")
        ledger.fail_request_finishes = int(write_fails)

        response = _start(registry, ordinal=0, request_id="refused")

        assert response.get("known_unbilled", False) is (
            no_paid_prework and not prior_attempt and not write_fails
        )
        assert registry.accounting_healthy is (not write_fails)
        assert len(ledger.started) == 1

    @pytest.mark.parametrize("authored", [False, True])
    @pytest.mark.parametrize("staged", [False, True])
    def test_reasoning_pin_never_bypasses_a_refusing_lane_bound(
        self, authored: bool, staged: bool
    ) -> None:
        """Pinned reasoning cannot force a default or explicitly refusing lane past its bound."""

        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger, default_lane_bound=1)
        policy = (
            GatewayRungDispatchPolicy(concurrency_bound=1, saturation="refuse")
            if authored
            else None
        )
        only = (_deployment("deployment-a", connection_sha256="b" * 64, dispatch=policy),)
        _admit(registry, only, request_id="occupied")
        assert _start(registry, ordinal=0, request_id="occupied")["route_depth"] == 0
        pinned = _admit(
            registry, only, request_id="pinned", reasoning_pinned_deployment_id="deployment-a"
        )
        if staged:
            snapshot = pinned.route.snapshot.model_copy(
                update={
                    "model_stages": (
                        ModelExecutionStage(
                            stage_index=0,
                            exact_model_id="exact-one",
                            pool_id="pool-one",
                            deployment_ids=("deployment-a",),
                        ),
                    )
                }
            )
            pinned.route = pinned.route.model_copy(update={"snapshot": snapshot})
        refused = _start(registry, ordinal=0, request_id="pinned")
        assert refused["exhausted"] is True
        assert cast("JsonObject", refused["failure"])["failure_class"] == "throttled"
        assert registry.rung_admission_counters() == (1, 0, 1)
        assert len(ledger.started) == 1

    def test_cache_placed_session_is_refused_on_its_full_rung_instead_of_spilling(self) -> None:
        """A conversation whose cache lives on a full rung gets the 429, never the cold twin.

        Twin refusing lanes, the lead at its bound. A new session spills to the
        free twin as before; a session the host placed on the lead is refused
        with ``lane_saturated`` (``Retry-After`` 5) when free, overflows the
        lead itself when Pro (1.5x of 2 is 3), and fails over only after a
        real failure.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        policy = GatewayRungDispatchPolicy(concurrency_bound=2, saturation="refuse")
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64, dispatch=policy),
            _deployment("deployment-b", connection_sha256="c" * 64, dispatch=policy),
        )
        for occupied in ("occupied-1", "occupied-2"):
            _admit(registry, deployments, request_id=occupied)
            assert _start(registry, ordinal=0, request_id=occupied)["route_depth"] == 0
        _admit(
            registry, deployments, request_id="placed", cache_placed_deployment_id="deployment-a"
        )
        refused = _start(registry, ordinal=0, request_id="placed")
        assert refused["exhausted"] is True
        failure = cast("JsonObject", refused["failure"])
        assert failure["failure_class"] == "throttled"
        assert failure["retry_after_seconds"] == 5
        assert len(ledger.started) == 2
        _admit(registry, deployments, request_id="fresh")
        assert _start(registry, ordinal=0, request_id="fresh")["route_depth"] == 1
        assert ledger.started[-1]["dispatch_reason"] == "queue_bound"
        _admit(
            registry,
            deployments,
            request_id="paying",
            priority_admission=2,
            cache_placed_deployment_id="deployment-a",
        )
        kept = _start(registry, ordinal=0, request_id="paying")
        assert kept["route_depth"] == 0
        assert ledger.started[-1]["dispatch_reason"] == "saturated_overflow"
        broken: JsonObject = {
            "failure_class": "transport",
            "safe_message": "provider connection failed",
            "retryable_same_deployment": False,
            "failover_eligible": True,
        }
        _settle(
            registry,
            attempt_id=str(kept["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=broken,
            request_id="paying",
        )
        advanced = _start(registry, ordinal=1, current_depth=0, failure=broken, request_id="paying")
        assert advanced["route_depth"] == 1
        assert ledger.started[-1]["deployment_id"] == "deployment-b"

    def test_cache_placed_session_is_warm_below_the_bound_on_a_fresh_worker(self) -> None:
        """A placed session with no local sticky binding is admitted, not 429'd, under the bound.

        The fresh-session early threshold reserves the top slice of the bound
        for warm sessions; a refusing rung the host's placement names keeps the
        session through sheds, so classing it fresh would refuse a free caller
        while the rung still has headroom.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        policy = GatewayRungDispatchPolicy(
            concurrency_bound=2,
            fresh_session_spill_fraction=0.5,
            sticky_spill_seconds=600,
            saturation="refuse",
        )
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64, dispatch=policy),
            _deployment("deployment-b", connection_sha256="c" * 64, dispatch=policy),
        )
        _admit(
            registry,
            deployments,
            request_id="occupied",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"conversation-1",
        )
        assert _start(registry, ordinal=0, request_id="occupied")["route_depth"] == 0
        _admit(
            registry,
            deployments,
            request_id="placed",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"conversation-2",
            cache_placed_deployment_id="deployment-a",
        )
        placed = _start(registry, ordinal=0, request_id="placed")
        assert placed.get("exhausted") is not True
        assert placed["route_depth"] == 0
        assert registry.rung_rate_counters() == (0, 0)

    @pytest.mark.parametrize("authored", [False, True])
    @pytest.mark.parametrize("conditional_child", [False, True])
    def test_root_child_capacity_refusal_preserves_existing_reservations(
        self, authored: bool, conditional_child: bool
    ) -> None:
        """A full staged ladder cannot overflow or promote a failure-only child after a shed."""

        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger, default_lane_bound=1)
        policy = (
            GatewayRungDispatchPolicy(concurrency_bound=1, saturation="refuse")
            if authored
            else None
        )
        root = _deployment("deployment-a", connection_sha256="b" * 64, dispatch=policy)
        child_policy = GatewayRungDispatchPolicy(
            concurrency_bound=1 if authored else None,
            saturation="refuse" if authored else "overflow",
        )
        child = _deployment(
            "deployment-b", connection_sha256="c" * 64, dispatch=child_policy
        ).model_copy(update={"exact_model_id": "child-model"})
        if conditional_child:
            child = child.model_copy(
                update={
                    "gateway": child.gateway.model_copy(
                        update={
                            "capabilities": child.gateway.capabilities.model_copy(
                                update={
                                    "failover_only_on": frozenset({"throttled"}),
                                }
                            ),
                        }
                    )
                }
            )
        for index, deployment in enumerate((root, child)):
            _admit(registry, (deployment,), request_id=f"occupied-{index}")
            # Occupy only ordinary candidates; a conditional child is never a fresh first dial.
            if not (conditional_child and index == 1):
                assert (
                    _start(registry, ordinal=0, request_id=f"occupied-{index}")["route_depth"] == 0
                )
        before = len(ledger.started)
        entry = _admit(registry, (root, child), request_id="full-chain")
        snapshot = entry.route.snapshot.model_copy(
            update={
                "model_stages": (
                    ModelExecutionStage(
                        stage_index=0,
                        exact_model_id=root.exact_model_id,
                        pool_id="pool-one",
                        deployment_ids=(root.deployment_id,),
                    ),
                    ModelExecutionStage(
                        stage_index=1,
                        exact_model_id=child.exact_model_id,
                        pool_id="child-pool",
                        deployment_ids=(child.deployment_id,),
                    ),
                )
            }
        )
        entry.route = entry.route.model_copy(update={"snapshot": snapshot})
        entry.verified_warm_deployment_id = child.deployment_id
        entry.verified_warm_until_monotonic = time.monotonic() + 30
        entry.recovery_scoped = True
        refused = _start(registry, ordinal=0, request_id="full-chain")
        assert refused["exhausted"] is True
        assert len(ledger.started) == before
        assert registry.entry("full-chain") is None
        assert registry.loads.inflight(rung_load_key(root)) == 1
        assert registry.loads.inflight(rung_load_key(child)) == int(not conditional_child)
        assert registry.rung_admission_counters()[1:] == (0, 1)

    @pytest.mark.parametrize("competing_fill", [False, True])
    def test_ordinary_rate_overflow_uses_latest_hard_shed(
        self, monkeypatch: pytest.MonkeyPatch, competing_fill: bool
    ) -> None:
        """A competing capacity fill replaces the old rate shed and terminates without spinning."""

        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger, default_lane_bound=1)
        deployment = _deployment(
            "deployment-a",
            connection_sha256="b" * 64,
            dispatch=GatewayRungDispatchPolicy(requests_per_minute=1),
        )
        key = rung_load_key(deployment)
        _admit(registry, (deployment,), request_id="spent-rate")
        first = _start(registry, ordinal=0, request_id="spent-rate")
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="completed",
            finalize=True,
            request_id="spent-rate",
        )
        assert registry.loads.inflight(key) == 0
        entry = _admit(registry, (deployment,), request_id="ordinary-overflow")
        reserve = registry._reserve_rung_slot
        calls: list[tuple[bool, bool, str]] = []
        competitor: list[str] = []

        def interleaved_reserve(
            request_entry: InflightRequest,
            selected: ExactModelDeployment,
            *,
            reserved_tokens: int,
            force: bool,
            rate_retry: bool = False,
            failover: bool = False,
        ) -> str | RungShed | None:
            """Fill capacity after the initial rate decision and fail on a repeated hard refusal."""
            assert len(calls) < 2, "stale shed retried a hard-refused overflow target"
            result = reserve(
                request_entry,
                selected,
                reserved_tokens=reserved_tokens,
                force=force,
                rate_retry=rate_retry,
                failover=failover,
            )
            calls.append(
                (force, rate_retry, result.reason if isinstance(result, RungShed) else "admitted")
            )
            if len(calls) == 1 and competing_fill:
                assert isinstance(result, RungShed) and result.reason == "rate_limit"
                ticket = registry.loads.reserve(
                    key,
                    organization_id="competitor",
                    weight=1,
                    bound=1,
                    fair_share=False,
                )
                assert isinstance(ticket, str)
                competitor.append(ticket)
            return result

        monkeypatch.setattr(registry, "_reserve_rung_slot", interleaved_reserve)
        result = _start(registry, ordinal=0, request_id=entry.authorization.request_id)
        assert calls == [
            (False, False, "rate_limit"),
            (True, False, "queue_bound" if competing_fill else "admitted"),
        ]
        if competing_fill:
            assert result["exhausted"] is True
            assert cast("JsonObject", result["failure"])["failure_class"] == "throttled"
            assert len(ledger.started) == 1 and len(ledger.finished_requests) == 1
            assert registry.entry(entry.authorization.request_id) is None
            assert registry.rung_admission_counters() == (2, 0, 1)
            assert registry.loads.inflight(key) == 1
            registry.loads.release_ticket(competitor[0])
            assert registry.loads.inflight(key) == 0
            calls.clear()
            monkeypatch.setattr(registry, "_reserve_rung_slot", reserve)
            _admit(registry, (deployment,), request_id="after-release")
            accepted = _start(registry, ordinal=0, request_id="after-release")
            assert accepted["route_depth"] == 0 and len(ledger.started) == 2
            assert registry.rung_admission_counters() == (3, 1, 1)
            _settle(
                registry,
                attempt_id=str(accepted["attempt_id"]),
                outcome="completed",
                finalize=True,
                request_id="after-release",
            )
        else:
            assert result["route_depth"] == 0 and len(ledger.started) == 2
            assert registry.rung_admission_counters() == (1, 1, 0)
            _settle(
                registry,
                attempt_id=str(result["attempt_id"]),
                outcome="completed",
                finalize=True,
                request_id=entry.authorization.request_id,
            )
        assert registry.loads.inflight(key) == 0

    @pytest.mark.parametrize("interruption", ["deadline", "cancel"])
    def test_lane_reselection_observes_request_interruption(
        self, monkeypatch: pytest.MonkeyPatch, interruption: str
    ) -> None:
        """A request ending after its initial shed cannot dispatch through a later selection."""

        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployment = _deployment(
            "deployment-a",
            connection_sha256="b" * 64,
            dispatch=GatewayRungDispatchPolicy(requests_per_minute=1),
        )
        _admit(registry, (deployment,), request_id="spent-rate")
        first = _start(registry, ordinal=0, request_id="spent-rate")
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="completed",
            finalize=True,
            request_id="spent-rate",
        )
        entry = _admit(registry, (deployment,), request_id="interrupted")
        reserve = registry._reserve_rung_slot
        calls = 0

        def interrupt_after_shed(
            request_entry: InflightRequest,
            selected: ExactModelDeployment,
            *,
            reserved_tokens: int,
            force: bool,
            rate_retry: bool = False,
            failover: bool = False,
        ) -> str | RungShed | None:
            """Advance the deadline or durably abandon before the next selection."""
            nonlocal calls
            calls += 1
            assert calls == 1, "interrupted request retried its reservation"
            result = reserve(
                request_entry,
                selected,
                reserved_tokens=reserved_tokens,
                force=force,
                rate_retry=rate_retry,
                failover=failover,
            )
            assert isinstance(result, RungShed)
            if interruption == "deadline":
                entry.deadline_monotonic = time.monotonic() - 1
            else:
                registry.abandon(json.dumps({"request_id": entry.authorization.request_id}))
            return result

        monkeypatch.setattr(registry, "_reserve_rung_slot", interrupt_after_shed)
        result = _start(registry, ordinal=0, request_id=entry.authorization.request_id)
        assert result["exhausted"] is True
        assert cast("JsonObject", result["failure"])["failure_class"] == (
            "timeout" if interruption == "deadline" else "cancelled"
        )
        assert calls == 1 and len(ledger.started) == 1
        assert len(ledger.finished_requests) == 1
        assert registry.entry(entry.authorization.request_id) is None

    def test_authored_bound_keeps_the_default_on_its_unauthored_sibling(self) -> None:
        """The authored bound wins on its rung; the sibling gets the worker default."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger, default_lane_bound=1)
        deployments = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(concurrency_bound=2),
            ),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        for request_id in ("request-1", "request-2", "request-3"):
            _admit(registry, deployments, request_id=request_id)
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        assert _start(registry, ordinal=0, request_id="request-2")["route_depth"] == 0
        # Both slots of the authored bound are held; the third spills to the
        # sibling, whose own (default) bound of one is still free.
        assert _start(registry, ordinal=0, request_id="request-3")["route_depth"] == 1
        assert registry.rung_admission_counters() == (1, 0, 0)

    def test_authored_refuse_saturation_replaces_the_overflow(self) -> None:
        """``saturation="refuse"`` on a single authored rung refuses rather than overflows."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        only = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(concurrency_bound=1, saturation="refuse"),
            ),
        )
        _admit(registry, only, request_id="request-1")
        _admit(registry, only, request_id="request-2")
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        refused = _start(registry, ordinal=0, request_id="request-2")
        assert refused["exhausted"] is True
        assert cast("JsonObject", refused["failure"])["failure_class"] == "throttled"
        assert registry.rung_admission_counters() == (1, 0, 1)

    def test_refuse_saturation_overflows_for_a_priority_caller(self) -> None:
        """A paying caller is admitted past a refusing rung's bound; the free caller is refused."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        only = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(concurrency_bound=2, saturation="refuse"),
            ),
        )
        for request_id in ("request-1", "request-2"):
            _admit(registry, only, request_id=request_id)
        _admit(registry, only, request_id="request-paid", priority_admission=2)
        _admit(registry, only, request_id="request-free")
        for request_id in ("request-1", "request-2"):
            assert _start(registry, ordinal=0, request_id=request_id)["route_depth"] == 0
        paid = _start(registry, ordinal=0, request_id="request-paid")
        assert paid["route_depth"] == 0
        assert ledger.started[-1]["dispatch_reason"] == "saturated_overflow"
        refused = _start(registry, ordinal=0, request_id="request-free")
        assert refused["exhausted"] is True
        assert cast("JsonObject", refused["failure"])["failure_class"] == "throttled"

    def test_default_lane_bound_overflows_a_pro_caller_up_to_one_and_a_half_times(self) -> None:
        """Pro overflows the worker default to 1.5x (never all permits); free is refused."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger, default_lane_bound=2)
        only = (_deployment("deployment-a", connection_sha256="b" * 64),)
        for request_id in ("request-1", "request-2", "request-free"):
            _admit(registry, only, request_id=request_id)
        for request_id in ("request-paid-1", "request-paid-2"):
            _admit(registry, only, request_id=request_id, priority_admission=2)
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        assert _start(registry, ordinal=0, request_id="request-2")["route_depth"] == 0
        free = _start(registry, ordinal=0, request_id="request-free")
        assert free["exhausted"] is True
        paid = _start(registry, ordinal=0, request_id="request-paid-1")
        assert paid["route_depth"] == 0
        assert ledger.started[-1]["dispatch_reason"] == "saturated_overflow"
        # Three in flight on a default bound of two (1.5x): the next is refused.
        capped = _start(registry, ordinal=0, request_id="request-paid-2")
        assert capped["exhausted"] is True
        assert cast("JsonObject", capped["failure"])["failure_class"] == "throttled"

    def test_paying_callers_overflow_to_one_and_a_quarter_times_the_bound(self) -> None:
        """A paying (level 1) caller on a refusing bound of 4 reaches 5 in flight, never 6."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        only = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(concurrency_bound=4, saturation="refuse"),
            ),
        )
        request_ids = [f"request-paying-{index}" for index in range(6)]
        for request_id in request_ids:
            _admit(registry, only, request_id=request_id, priority_admission=1)
        for request_id in request_ids[:5]:
            assert _start(registry, ordinal=0, request_id=request_id)["route_depth"] == 0
        capped = _start(registry, ordinal=0, request_id=request_ids[5])
        assert capped["exhausted"] is True
        assert cast("JsonObject", capped["failure"])["failure_class"] == "throttled"

    def test_authored_overflow_multiple_replaces_the_default_on_its_rung(self) -> None:
        """A rung authoring priority_overflow_pro=1.0 refuses Pro at the bound like free."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        only = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(
                    concurrency_bound=2, saturation="refuse", priority_overflow_pro=1.0
                ),
            ),
        )
        for request_id in ("request-1", "request-2"):
            _admit(registry, only, request_id=request_id)
            assert _start(registry, ordinal=0, request_id=request_id)["route_depth"] == 0
        _admit(registry, only, request_id="request-pro", priority_admission=2)
        refused = _start(registry, ordinal=0, request_id="request-pro")
        assert refused["exhausted"] is True
        assert cast("JsonObject", refused["failure"])["failure_class"] == "throttled"

    def test_refuse_saturation_caps_pro_overflow_at_one_and_a_half_times_the_bound(self) -> None:
        """An authored refusing bound of 2 admits Pro callers to 3 in flight, never 4."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        only = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(concurrency_bound=2, saturation="refuse"),
            ),
        )
        request_ids = [f"request-paid-{index}" for index in range(4)]
        for request_id in request_ids:
            _admit(registry, only, request_id=request_id, priority_admission=2)
        for request_id in request_ids[:3]:
            assert _start(registry, ordinal=0, request_id=request_id)["route_depth"] == 0
        capped = _start(registry, ordinal=0, request_id=request_ids[3])
        assert capped["exhausted"] is True
        assert cast("JsonObject", capped["failure"])["failure_class"] == "throttled"

    def test_priority_rate_shed_on_a_default_bound_rung_admits_without_looping(self) -> None:
        """A learned-rate shed on an unauthored rung overflows once for Pro, like for free."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger, default_lane_bound=4)
        only = (_deployment("deployment-a", connection_sha256="b" * 64),)
        _admit(registry, only, request_id="request-pro", priority_admission=2)
        key = (only[0].deployment_id, only[0].connection_sha256)
        with registry.loads._lock:  # noqa: SLF001 - seed a learned ceiling
            rung = registry.loads._rungs.setdefault(key, _RungLoad())  # noqa: SLF001
            rung.learned_rpm = 0.5
            rung.window.append((time.monotonic(), 0))
            rung.window_requests = 1
        started = _start(registry, ordinal=0, request_id="request-pro")
        assert started["route_depth"] == 0
        assert len(ledger.started) == 1


@pytest.mark.parametrize(
    "dispatch",
    [
        None,
        GatewayRungDispatchPolicy(concurrency_bound=1),
        GatewayRungDispatchPolicy(concurrency_bound=1, saturation="refuse"),
        GatewayRungDispatchPolicy(requests_per_minute=1),
    ],
)
@pytest.mark.parametrize("reasoning_pinned", [False, True])
def test_selected_first_route_refuses_load_shed_without_spill_or_overflow(
    dispatch: GatewayRungDispatchPolicy | None, reasoning_pinned: bool
) -> None:
    """A caller selector neither moves sideways nor overrides any lane load ceiling."""
    ledger = _RecordingLedger()
    registry = NativeAttemptAccounting(ledger, default_lane_bound=1)
    deployments = (
        _deployment("deployment-a", connection_sha256="b" * 64, dispatch=dispatch),
        _deployment("deployment-b", connection_sha256="c" * 64),
    )
    _admit(registry, deployments, request_id="occupied")
    selected = _admit(
        registry,
        deployments,
        request_id="selected",
        reasoning_pinned_deployment_id="deployment-a" if reasoning_pinned else None,
    )
    selected.route = selected.route.model_copy(update={"resolved_route_id": "route_" + "a" * 64})
    assert _start(registry, ordinal=0, request_id="occupied")["route_depth"] == 0
    if dispatch is not None and dispatch.requests_per_minute is not None:
        # Release concurrency so this arm exercises only the retained rate window.
        _settle(
            registry,
            attempt_id=str(ledger.started[0]["attempt_id"]),
            outcome="completed",
            finalize=True,
            request_id="occupied",
        )
    refused = _start(registry, ordinal=0, request_id="selected")
    assert refused["exhausted"] is True
    failure = refused["failure"]
    assert isinstance(failure, dict)
    assert failure["failure_class"] == "throttled"
    assert failure["retry_after_seconds"] == THROTTLED_RETRY_AFTER_SECONDS
    assert len(ledger.started) == 1
    assert registry.rung_admission_counters() == (1, 0, 1)
    assert registry.entry("selected") is None


def test_selected_first_route_overflows_its_own_rung_for_a_priority_caller() -> None:
    """A Pro caller's selected rung overflows in place: no sideways move, still a ceiling.

    The rung's authored bound is SOFT (``overflow``), which a selected first
    dial would otherwise exceed without limit: the Pro ceiling (1.5x) caps it.
    """
    ledger = _RecordingLedger()
    registry = NativeAttemptAccounting(ledger)
    deployments = (
        _deployment(
            "deployment-a",
            connection_sha256="b" * 64,
            dispatch=GatewayRungDispatchPolicy(concurrency_bound=2),
        ),
        _deployment("deployment-b", connection_sha256="c" * 64),
    )
    _admit(registry, deployments, request_id="occupied")
    _admit(registry, deployments, request_id="occupied-2")
    for request_id in ("selected-1", "selected-2"):
        selected = _admit(registry, deployments, request_id=request_id, priority_admission=2)
        selected.route = selected.route.model_copy(
            update={"resolved_route_id": "route_" + "a" * 64}
        )
    assert _start(registry, ordinal=0, request_id="occupied")["route_depth"] == 0
    assert _start(registry, ordinal=0, request_id="occupied-2")["route_depth"] == 0
    assert _start(registry, ordinal=0, request_id="selected-1")["route_depth"] == 0
    assert ledger.started[-1]["dispatch_reason"] == "saturated_overflow"
    capped = _start(registry, ordinal=0, request_id="selected-2")
    assert capped["exhausted"] is True
    assert cast("JsonObject", capped["failure"])["failure_class"] == "throttled"
    assert all(row["route_depth"] == 0 for row in ledger.started)


@pytest.mark.parametrize("probe_occupied", [False, True])
def test_selected_first_route_does_not_force_an_open_health_circuit(
    probe_occupied: bool,
) -> None:
    """Selecting a suppressed lead never converts a healthy sibling into circuit override."""
    registry, ledger, selected = _registry()
    selected.route = selected.route.model_copy(update={"resolved_route_id": "route_" + "a" * 64})
    key = deployment_health_key(selected.authorization, selected.route.deployment)
    registry.health.failed(
        key,
        GatewayFailure(
            failure_class=GatewayFailureClass.PROVIDER_AUTHENTICATION,
            safe_message="provider rejected its credential",
        ),
    )
    if probe_occupied:
        assert registry.health.claim_last_resort(key)
    refused = _start(registry, ordinal=0)
    assert refused["exhausted"] is True
    failure = refused["failure"]
    assert isinstance(failure, dict)
    # The refusal names the account failure that opened the circuit.
    assert failure["failure_class"] == "provider_authentication"
    assert failure["safe_message"] == "provider rejected its credential"
    assert not ledger.started
    assert registry.entry(selected.authorization.request_id) is None
    ordinary = _admit(registry, selected.route.deployments, request_id="ordinary")
    assert _start(registry, ordinal=0, request_id="ordinary")["route_depth"] == 1
    assert ordinary.total_attempts == 1


_QUOTA_MESSAGE = (
    "provider account quota or billing is exhausted; ask the gateway operator "
    "to fund or enable the provider account"
)


def _selected_single_rung(registry: NativeAttemptAccounting, request_id: str) -> InflightRequest:
    """Admit one request whose caller pinned the only rung (``route_id``, no fallbacks)."""
    entry = _admit(
        registry, (_deployment("deployment-a", connection_sha256="b" * 64),), request_id=request_id
    )
    entry.route = entry.route.model_copy(update={"resolved_route_id": "route_" + "a" * 64})
    return entry


def test_selected_route_on_a_quota_exhausted_account_answers_the_quota_failure() -> None:
    """A pinned no-fallback rung whose account ran dry is refused as provider_quota, not an outage.

    A dispatched attempt on the selected rung answers ``provider_quota`` and
    opens its circuit. A later selected request inside the cooldown is refused
    before dispatch with that same class and message, never the generic
    ``provider_internal`` "all exact-model deployments are unavailable".
    """
    ledger = _RecordingLedger()
    registry = NativeAttemptAccounting(ledger)
    _selected_single_rung(registry, "dispatched")
    attempt = _start(registry, ordinal=0, request_id="dispatched")
    assert attempt["route_depth"] == 0
    _settle(
        registry,
        attempt_id=str(attempt["attempt_id"]),
        outcome="failed",
        finalize=True,
        request_id="dispatched",
        failure={
            "failure_class": "provider_quota",
            "safe_message": _QUOTA_MESSAGE,
            "failover_eligible": True,
            "provider_detail": "Insufficient balance for request abc",
        },
    )

    _selected_single_rung(registry, "refused")
    refused = _start(registry, ordinal=0, request_id="refused")

    assert refused["exhausted"] is True
    assert refused["failure"] == {"failure_class": "provider_quota", "safe_message": _QUOTA_MESSAGE}
    assert len(ledger.started) == 1
    assert ledger.finished_requests[-1].failure_class is GatewayFailureClass.PROVIDER_QUOTA
    # Another request's provider detail never rides along on this refusal.
    assert ledger.finished_requests[-1].provider_detail is None
    assert registry.entry("refused") is None


def test_selected_route_held_open_by_transport_failures_stays_unavailable() -> None:
    """Only an account failure is named: an operational circuit keeps the generic answer."""
    registry, ledger, selected = _registry()
    selected.route = selected.route.model_copy(update={"resolved_route_id": "route_" + "a" * 64})
    key = deployment_health_key(selected.authorization, selected.route.deployment)
    for _ in range(2):
        registry.health.failed(
            key,
            GatewayFailure(
                failure_class=GatewayFailureClass.TRANSPORT,
                safe_message="provider transport failed; retry the request",
            ),
        )
    refused = _start(registry, ordinal=0)
    failure = refused["failure"]
    assert isinstance(failure, dict)
    assert failure["failure_class"] == "provider_internal"
    assert failure["safe_message"] == "all exact-model deployments are unavailable"
    assert not ledger.started


def test_selected_route_on_a_throttled_lead_answers_throttled_despite_a_free_fallback() -> None:
    """A selected first dial may claim only its own rung, so only that rung's window decides."""
    registry, ledger, selected = _registry()
    selected.route = selected.route.model_copy(update={"resolved_route_id": "route_" + "a" * 64})
    key = deployment_health_key(selected.authorization, selected.route.deployment)
    registry.health.failed(
        key,
        GatewayFailure(
            failure_class=GatewayFailureClass.THROTTLED,
            safe_message="provider throttled the request",
            retry_after_seconds=30,
        ),
    )
    refused = _start(registry, ordinal=0)
    failure = refused["failure"]
    assert isinstance(failure, dict)
    assert failure["failure_class"] == "throttled"
    assert not ledger.started


def test_selected_route_names_an_account_failure_newer_than_its_throttle_window() -> None:
    """An account failure recorded inside a throttle window wins over the older throttle."""
    registry, ledger, selected = _registry()
    selected.route = selected.route.model_copy(update={"resolved_route_id": "route_" + "a" * 64})
    key = deployment_health_key(selected.authorization, selected.route.deployment)
    registry.health.failed(
        key,
        GatewayFailure(
            failure_class=GatewayFailureClass.THROTTLED,
            safe_message="provider throttled the request",
            retry_after_seconds=600,
        ),
    )
    # A post-backoff redial passes the window and the account then refuses it.
    assert registry.health.claim_throttle_redial(key)
    registry.health.failed(
        key,
        GatewayFailure(
            failure_class=GatewayFailureClass.PROVIDER_QUOTA,
            safe_message=_QUOTA_MESSAGE,
        ),
    )
    refused = _start(registry, ordinal=0)
    assert refused["failure"] == {"failure_class": "provider_quota", "safe_message": _QUOTA_MESSAGE}
    assert not ledger.started


def test_a_settled_tenant_origin_account_failure_is_not_replayed_on_a_selected_route() -> None:
    """A customer-addressed origin's settled failure opens the circuit but is never named."""
    registry, ledger, selected = _registry()
    selected.route = selected.route.model_copy(update={"resolved_route_id": "route_" + "a" * 64})
    attempt = _start(registry, ordinal=0)
    _settle(
        registry,
        attempt_id=str(attempt["attempt_id"]),
        outcome="failed",
        finalize=True,
        failure={
            "failure_class": "provider_authentication",
            "safe_message": "provider rejected its credential",
            "tenant_origin": True,
        },
    )
    key = deployment_health_key(selected.authorization, selected.route.deployment)
    assert not registry.health.claim(key)  # The circuit is open, with no nameable cause.
    _admit(registry, selected.route.deployments, request_id="refused").route = selected.route
    refused = _start(registry, ordinal=0, request_id="refused")
    failure = refused["failure"]
    assert isinstance(failure, dict)
    assert failure["failure_class"] == "provider_internal"
    assert len(ledger.started) == 1


def test_an_exhausted_tenant_origin_ladder_echoes_the_opaque_marker() -> None:
    """The data plane's tenant-origin last failure comes back flagged, never as a bare class.

    The data plane renders the echoed exhausting failure, so the marker it sent
    must survive or the caller would read the specific provider class.
    """
    registry, ledger, _ = _registry()
    tenant_failure: JsonObject = {
        "failure_class": "provider_authentication",
        "safe_message": "provider rejected its credential",
        "failover_eligible": False,
        "tenant_origin": True,
    }
    first = _start(registry, ordinal=0)
    _settle(
        registry,
        attempt_id=str(first["attempt_id"]),
        outcome="failed",
        finalize=False,
        failure=tenant_failure,
    )
    exhausted = _start(registry, ordinal=1, current_depth=0, failure=tenant_failure)
    assert exhausted["exhausted"] is True
    failure = exhausted["failure"]
    assert isinstance(failure, dict)
    assert failure["tenant_origin"] is True
    assert len(ledger.started) == 1


class TestRungDispatchPolicy:
    """Bounded-queue spill, fair-share sheds, overflow, and their disclosures."""

    def test_bound_spills_to_the_next_rung_with_disclosure(self) -> None:
        """The dispatch past the bound lands on the spill rung, disclosed."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _bounded_pair(1)
        _admit(registry, deployments, request_id="request-1")
        _admit(registry, deployments, request_id="request-2")
        first = _start(registry, ordinal=0, request_id="request-1")
        assert first["route_depth"] == 0
        assert ledger.started[0]["dispatch_reason"] is None
        assert ledger.started[0]["preferred_deployment_id"] is None
        spilled = _start(registry, ordinal=0, request_id="request-2")
        assert spilled["route_depth"] == 1
        assert ledger.started[1]["dispatch_reason"] == "queue_bound"
        assert ledger.started[1]["preferred_deployment_id"] == "deployment-a"
        assert registry.rung_admission_counters() == (1, 0, 0)

    def test_settle_frees_the_bounded_slot(self) -> None:
        """A settled dispatch returns its slot so the next request is not shed."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _bounded_pair(1)
        _admit(registry, deployments, request_id="request-1")
        _admit(registry, deployments, request_id="request-2")
        started = _start(registry, ordinal=0, request_id="request-1")
        _settle(
            registry,
            attempt_id=str(started["attempt_id"]),
            outcome="completed",
            finalize=True,
            request_id="request-1",
        )
        follow = _start(registry, ordinal=0, request_id="request-2")
        assert follow["route_depth"] == 0
        assert registry.rung_admission_counters() == (0, 0, 0)

    def test_saturated_overflow_never_manufactures_a_failure(self) -> None:
        """A single-rung pool at its bound still dispatches, disclosed as such."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        only = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(concurrency_bound=1),
            ),
        )
        _admit(registry, only, request_id="request-1")
        _admit(registry, only, request_id="request-2")
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        overflow = _start(registry, ordinal=0, request_id="request-2")
        assert overflow["route_depth"] == 0
        assert ledger.started[1]["dispatch_reason"] == "saturated_overflow"
        assert ledger.started[1]["preferred_deployment_id"] is None
        assert registry.rung_admission_counters() == (1, 1, 0)

    def test_fair_share_shed_discloses_and_spills(self) -> None:
        """An over-share organization spills while the under-share one admits."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _bounded_pair(4, fair_share=True)
        for index in range(1, 4):
            _admit(registry, deployments, request_id=f"a-{index}", organization_id="org-a")
            assert _start(registry, ordinal=0, request_id=f"a-{index}")["route_depth"] == 0
        # org-b admits its first (total 4, at the bound afterwards)...
        _admit(registry, deployments, request_id="b-1", organization_id="org-b")
        assert _start(registry, ordinal=0, request_id="b-1")["route_depth"] == 0
        # ...one org-a request settles, freeing a slot reserved for org-b.
        settled = ledger.started[0]
        _settle(
            registry,
            attempt_id=str(settled["attempt_id"]),
            outcome="completed",
            finalize=True,
            request_id="a-1",
        )
        _admit(registry, deployments, request_id="a-4", organization_id="org-a")
        shed = _start(registry, ordinal=0, request_id="a-4")
        assert shed["route_depth"] == 1
        assert ledger.started[-1]["dispatch_reason"] == "fair_share_shed"
        assert ledger.started[-1]["preferred_deployment_id"] == "deployment-a"
        # The under-share organization still lands on the house rung.
        _admit(registry, deployments, request_id="b-2", organization_id="org-b")
        assert _start(registry, ordinal=0, request_id="b-2")["route_depth"] == 0

    def test_affinity_pool_discloses_every_attempt(self) -> None:
        """Affinity pools stamp the happy path and name a dead preferred rung."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache_affinity",
        )
        first = _start(registry, ordinal=0, request_id="request-1")
        assert first["route_depth"] == 0
        assert ledger.started[0]["dispatch_reason"] == "affinity"
        assert ledger.started[0]["preferred_deployment_id"] is None
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure={
                "failure_class": "provider_internal",
                "safe_message": "provider failed",
                "failover_eligible": True,
            },
            request_id="request-1",
        )
        failover = _start(
            registry,
            ordinal=1,
            current_depth=0,
            failure={
                "failure_class": "provider_internal",
                "safe_message": "provider failed",
                "failover_eligible": True,
            },
            request_id="request-1",
        )
        assert failover["route_depth"] == 1
        assert ledger.started[1]["dispatch_reason"] == "rung_dead"
        assert ledger.started[1]["preferred_deployment_id"] == "deployment-a"

    def test_affinity_throttle_fails_over_unlike_maximize_cache(self) -> None:
        """A throttle on an affinity pool spills to the deterministic alternate."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache_affinity",
        )
        first = _start(registry, ordinal=0, request_id="request-1")
        throttle: JsonObject = {
            "failure_class": "throttled",
            "safe_message": "provider throttled the request",
            "failover_eligible": True,
        }
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=throttle,
            request_id="request-1",
        )
        failover = _start(
            registry, ordinal=1, current_depth=0, failure=throttle, request_id="request-1"
        )
        assert failover["route_depth"] == 1

    def test_flag_off_attempts_carry_no_disclosures_or_load_state(self) -> None:
        """Untouched pools keep null disclosure fields and an empty registry."""
        registry, ledger, _entry = _registry()
        started = _start(registry, ordinal=0)
        _settle(
            registry,
            attempt_id=str(started["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_retryable_failure(),
        )
        _start(registry, ordinal=1, current_depth=0, failure=_retryable_failure())
        assert all(row["dispatch_reason"] is None for row in ledger.started)
        assert all(row["preferred_deployment_id"] is None for row in ledger.started)
        assert registry.loads.inflight(("deployment-a", "b" * 64)) == 0
        assert registry.rung_admission_counters() == (0, 0, 0)

    def test_budget_skip_releases_the_reserved_slot(self) -> None:
        """A deployment-budget rejection frees the rung's bounded reservation."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _bounded_pair(1)
        ledger.budget_rejections["deployment-a"] = BudgetScopeKind.DEPLOYMENT
        _admit(registry, deployments, request_id="request-1")
        started = _start(registry, ordinal=0, request_id="request-1")
        assert started["route_depth"] == 1
        assert registry.loads.inflight(("deployment-a", "b" * 64)) == 0

    def test_abandon_releases_the_reserved_slot(self) -> None:
        """An abandoned active attempt frees its rung slot for new arrivals."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _bounded_pair(1)
        _admit(registry, deployments, request_id="request-1")
        _admit(registry, deployments, request_id="request-2")
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        assert json.loads(registry.abandon(json.dumps({"request_id": "request-1"}))) == {
            "terminalized": True
        }
        assert registry.loads.inflight(("deployment-a", "b" * 64)) == 0
        assert _start(registry, ordinal=0, request_id="request-2")["route_depth"] == 0


def test_provider_detail_crosses_the_boundary_only_as_a_string() -> None:
    """The provider explanation survives the failure payload decode."""
    registry, _ledger, _entry = _registry()
    _start(registry, ordinal=0)
    exhausted = _start(
        registry,
        ordinal=1,
        current_depth=0,
        failure={
            "failure_class": "invalid_request",
            "safe_message": "provider rejected the request",
            "provider_detail": "`top_p` is deprecated for this model.",
        },
    )
    failure_payload = exhausted["failure"]
    assert isinstance(failure_payload, dict)
    assert failure_payload["provider_detail"] == "`top_p` is deprecated for this model."
    numeric = failure_from_boundary_payload(
        {"failure_class": "invalid_request", "safe_message": "x", "provider_detail": 7}
    )
    assert numeric is not None and numeric.provider_detail is None
    empty_detail = failure_from_boundary_payload(
        {"failure_class": "invalid_request", "safe_message": "x", "provider_detail": ""}
    )
    assert empty_detail is not None and empty_detail.provider_detail is None


def test_deployment_priced_for_service_tier_overrides_only_for_a_carried_tier() -> None:
    """A requested tier with a pass-through card reprices the deployment copy;
    no tier, or a tier the deployment lacks, returns the deployment unchanged."""
    from exp.common.models.catalog import (
        GatewayDeploymentMetadata,
        GatewayServiceTierPrices,
        GatewayTokenPrices,
    )
    from exp.common.models.gateway_catalog import ExactModelDeployment
    from exp.runtime.gateway.native_attempt_pricing import deployment_priced_for_service_tier

    deployment = ExactModelDeployment(
        deployment_id="d1",
        source_alias="d1",
        exact_model_id="exact-one",
        connection="connection-d1",
        provider="openai",
        provider_model="provider-model",
        connection_sha256="b" * 64,
        capabilities_sha256="c" * 64,
        gateway=GatewayDeploymentMetadata(
            prices=GatewayTokenPrices(
                input_nano_usd_per_million_tokens=1_000_000,
                output_nano_usd_per_million_tokens=4_000_000,
                flex=GatewayServiceTierPrices(
                    input_nano_usd_per_million_tokens=500_000,
                    output_nano_usd_per_million_tokens=2_000_000,
                ),
            )
        ),
    )

    flex = deployment_priced_for_service_tier(deployment, "flex", forwards_tier=True)
    assert flex is not deployment
    assert flex.gateway.prices.input_nano_usd_per_million_tokens == 500_000
    assert flex.gateway.prices.output_nano_usd_per_million_tokens == 2_000_000
    # Identity and everything else is preserved on the copy.
    assert flex.deployment_id == "d1" and flex.exact_model_id == "exact-one"

    # No tier, default/auto, and a tier the deployment does not carry: unchanged.
    assert deployment_priced_for_service_tier(deployment, None, forwards_tier=False) is deployment
    assert (
        deployment_priced_for_service_tier(deployment, "default", forwards_tier=False) is deployment
    )
    assert (
        deployment_priced_for_service_tier(deployment, "priority", forwards_tier=False)
        is deployment
    )

    # A carded tier that the SELECTED depth does not forward (a card on a lane
    # whose wire would strip the tier) bills the BASE schedule, never the card:
    # forwards_tier=False returns the deployment unchanged even though the flex
    # card exists.
    assert deployment_priced_for_service_tier(deployment, "flex", forwards_tier=False) is deployment


def test_start_attempt_reprices_only_when_the_selected_depth_forwards_the_tier() -> None:
    """The reservation applies the tier card ONLY on a depth that forwards it.

    Regression for the forward/bill divergence: a flex CARD on a lane the
    selected depth does not forward reserves the BASE schedule, never the card,
    so the gateway can never reserve the tier rate while the provider runs the
    base schedule.
    """
    from exp.common.models.catalog import GatewayServiceTierPrices, GatewayTokenPrices

    class _PriceCapturingLedger(_RecordingLedger):
        """Recording ledger that also captures each reserved input rate."""

        def __init__(self) -> None:
            """Track the per-attempt reserved input rate alongside the base log."""
            super().__init__()
            self.reserved_input_micro: list[int | None] = []

        def start_attempt(
            self,
            *,
            snapshot: ExecutionSnapshot,
            deployment: ExactModelDeployment,
            attempt_ordinal: int,
            route_depth: int,
            maximum_cost_nano_usd: int | None = None,
            reserved_input_tokens: int | None = None,
            reserved_output_tokens: int | None = None,
            route_reason: str | None = None,
            fallback_reason: str | None = None,
            dispatch_reason: str | None = None,
            preferred_deployment: ExactModelDeployment | None = None,
            service_tier: GatewayServiceTierAdmission | None = None,
        ) -> str:
            """Record the reserved input rate, then reserve as the base fake does."""
            self.reserved_input_micro.append(
                deployment.gateway.prices.input_nano_usd_per_million_tokens
            )
            return super().start_attempt(
                snapshot=snapshot,
                deployment=deployment,
                attempt_ordinal=attempt_ordinal,
                route_depth=route_depth,
                maximum_cost_nano_usd=maximum_cost_nano_usd,
                reserved_input_tokens=reserved_input_tokens,
                reserved_output_tokens=reserved_output_tokens,
                route_reason=route_reason,
                fallback_reason=fallback_reason,
                dispatch_reason=dispatch_reason,
                preferred_deployment=preferred_deployment,
            )

    carded = _deployment("deployment-a", connection_sha256="b" * 64).model_copy(
        update={
            "gateway": GatewayDeploymentMetadata(
                capabilities=GatewayDeploymentCapabilities(supports_streaming=True),
                prices=GatewayTokenPrices(
                    input_nano_usd_per_million_tokens=1_000_000,
                    output_nano_usd_per_million_tokens=4_000_000,
                    flex=GatewayServiceTierPrices(
                        input_nano_usd_per_million_tokens=500_000,
                        output_nano_usd_per_million_tokens=2_000_000,
                    ),
                ),
            )
        }
    )
    route = _route((carded,))
    flex_request = _request().model_copy(update={"service_tier": "flex"})

    def _reserved_rate(*, forwards: bool) -> int | None:
        ledger = _PriceCapturingLedger()
        registry = NativeAttemptAccounting(ledger)  # type: ignore[arg-type]
        registry.register(
            InflightRequest(
                authorization=route.snapshot.authorization,
                route=route,
                request=flex_request,
                deadline_monotonic=time.monotonic() + 30,
                tier_forwarded_by_depth=(forwards,),
            )
        )
        _start(registry, ordinal=0)
        assert len(ledger.reserved_input_micro) == 1
        return ledger.reserved_input_micro[0]

    # The selected depth forwards flex -> reserve at the flex card rate.
    assert _reserved_rate(forwards=True) == 500_000
    # Same flex card, but the selected depth strips the tier -> reserve at BASE.
    assert _reserved_rate(forwards=False) == 1_000_000


def test_customer_owned_failures_round_trip_and_file_as_the_callers_invalid_request() -> None:
    """A BYOK credential failure keeps its ladder class, echoes its ownership, and
    is recorded as the caller's invalid request."""
    parsed = failure_from_boundary_payload(
        {
            "failure_class": "provider_authentication",
            "safe_message": "your connected openai credential was rejected by the provider",
            "failover_eligible": True,
            "customer_owned": True,
        }
    )
    assert parsed is not None
    assert parsed.customer_owned is True
    assert parsed.failure_class == GatewayFailureClass.PROVIDER_AUTHENTICATION
    assert ledger_failure(parsed).failure_class == GatewayFailureClass.INVALID_REQUEST
    # Only the two customer-configurable provider classes re-file; a
    # house-shaped failure (or one without the flag) is untouched.
    house = failure_from_boundary_payload(
        {
            "failure_class": "provider_authentication",
            "safe_message": "provider authentication failed",
        }
    )
    assert house is not None and ledger_failure(house).failure_class is (
        GatewayFailureClass.PROVIDER_AUTHENTICATION
    )

    registry, _ledger, _entry = _registry()
    _start(registry, ordinal=0)
    exhausted = _start(
        registry,
        ordinal=1,
        current_depth=0,
        failure={
            "failure_class": "provider_quota",
            "safe_message": "your connected openrouter account has exhausted its quota",
            "customer_owned": True,
        },
    )
    failure_payload = exhausted["failure"]
    assert isinstance(failure_payload, dict)
    assert failure_payload["customer_owned"] is True
    assert failure_payload["failure_class"] == "provider_quota"


def _rated_pair(
    *,
    requests_per_minute: int | None = None,
    tokens_per_minute: int | None = None,
) -> tuple[ExactModelDeployment, ExactModelDeployment]:
    """Build a rate-capped lead rung with an unlimited spill rung behind it."""
    return (
        _deployment(
            "deployment-a",
            connection_sha256="b" * 64,
            dispatch=GatewayRungDispatchPolicy(
                requests_per_minute=requests_per_minute,
                tokens_per_minute=tokens_per_minute,
            ),
        ),
        _deployment("deployment-b", connection_sha256="c" * 64),
    )


class TestRateLimitSheds:
    """Rate windows spill sideways pre-429 and force-admit at exhaustion."""

    def test_request_rate_shed_spills_sideways_with_disclosure(self) -> None:
        """The over-rate dispatch lands on the next rung, disclosed verbatim."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _rated_pair(requests_per_minute=1)
        _admit(registry, deployments, request_id="request-1")
        _admit(registry, deployments, request_id="request-2")
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        spilled = _start(registry, ordinal=0, request_id="request-2")
        assert spilled["route_depth"] == 1
        assert ledger.started[1]["dispatch_reason"] == "rate_limit"
        assert ledger.started[1]["preferred_deployment_id"] == "deployment-a"
        assert registry.rung_admission_counters() == (1, 0, 0)
        assert registry.rung_rate_counters() == (1, 0)

    def test_rate_shed_force_admits_a_reasoning_pinned_rung_until_a_real_failure(self) -> None:
        """A pinned continuation never spills to a stripped fallback on a policy shed.

        The issuing rung's per-worker rate window is already used by another
        request; the continuation is still force-admitted THERE
        (``saturated_overflow``), because its fallbacks run without the
        request's thinking and a rate fact trips under ordinary load. A real
        failover-eligible throttle on that attempt then advances to the
        fallback, recorded as ``reasoning_continuation_failover``.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _rated_pair(requests_per_minute=1)
        _admit(registry, deployments, request_id="request-1")
        _admit(
            registry,
            deployments,
            request_id="request-2",
            reasoning_pinned_deployment_id="deployment-a",
        )
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        kept = _start(registry, ordinal=0, request_id="request-2")
        assert kept["route_depth"] == 0
        assert ledger.started[1]["deployment_id"] == "deployment-a"
        assert ledger.started[1]["dispatch_reason"] == "saturated_overflow"
        assert ledger.started[1]["route_reason"] == "reasoning_continuation"
        assert registry.rung_admission_counters() == (1, 1, 0)
        throttled: JsonObject = {
            "failure_class": "throttled",
            "safe_message": "provider throttled the request",
            "retryable_same_deployment": False,
            "failover_eligible": True,
        }
        _settle(
            registry,
            attempt_id=str(kept["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=throttled,
            request_id="request-2",
        )
        advanced = _start(
            registry, ordinal=1, current_depth=0, failure=throttled, request_id="request-2"
        )
        assert advanced["route_depth"] == 1
        assert ledger.started[2]["deployment_id"] == "deployment-b"
        assert ledger.started[2]["route_reason"] == "reasoning_continuation_failover"
        assert ledger.started[2]["dispatch_reason"] != "saturated_overflow"

    def test_token_rate_counts_the_worst_case_reservation(self) -> None:
        """An over-cap request bursts into an empty window; the next one spills.

        The burst allowance keeps a token cap below one request's worst case
        from becoming a permanent shed loop: the first dispatch lands on the
        rung and occupies the window, and the follow-up spills as a normal
        ``rate_limit`` shed until the window slides.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _rated_pair(tokens_per_minute=1)
        _admit(registry, deployments, request_id="request-1")
        _admit(registry, deployments, request_id="request-2")
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        spilled = _start(registry, ordinal=0, request_id="request-2")
        assert spilled["route_depth"] == 1
        assert ledger.started[1]["dispatch_reason"] == "rate_limit"

    def test_whole_ladder_rate_limited_still_force_admits(self) -> None:
        """A single rate-capped rung never manufactures a failure."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        only = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(requests_per_minute=1),
            ),
        )
        _admit(registry, only, request_id="request-1")
        _admit(registry, only, request_id="request-2")
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        overflow = _start(registry, ordinal=0, request_id="request-2")
        assert overflow["route_depth"] == 0
        assert ledger.started[1]["dispatch_reason"] == "saturated_overflow"
        assert registry.rung_admission_counters() == (1, 1, 0)

    def test_whole_ladder_fresh_spill_limited_still_force_admits(self) -> None:
        """A narrow ladder blocked only by the fresh threshold never mints a 429.

        Production showed one org taking hard 429s while its only eligible
        rung sat healthy; both new shed reasons (rate_limit above,
        fresh_session_spill here) must participate in the saturated-overflow
        force-admit so policy sheds can never manufacture a caller failure.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        only = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(
                    concurrency_bound=2,
                    fresh_session_spill_fraction=0.5,
                    sticky_spill_seconds=600,
                ),
            ),
        )
        _admit(
            registry,
            only,
            request_id="request-1",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"conversation-1",
        )
        _admit(
            registry,
            only,
            request_id="request-2",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"conversation-2",
        )
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        overflow = _start(registry, ordinal=0, request_id="request-2")
        assert overflow["route_depth"] == 0
        assert ledger.started[1]["dispatch_reason"] == "saturated_overflow"
        assert registry.rung_admission_counters() == (1, 1, 0)
        assert registry.rung_rate_counters() == (0, 1)

    def test_throttled_settle_teaches_the_rungs_learned_ceiling(self) -> None:
        """A provider 429 clamps the physical lane's learned request ceiling."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _rated_pair(requests_per_minute=100)
        _admit(registry, deployments, request_id="request-1")
        started = _start(registry, ordinal=0, request_id="request-1")
        _settle(
            registry,
            attempt_id=str(started["attempt_id"]),
            outcome="failed",
            finalize=True,
            failure={
                "failure_class": "throttled",
                "safe_message": "provider throttled the request",
                "failover_eligible": True,
            },
            request_id="request-1",
        )
        # One dispatch observed in the window: learned = 1 * 0.9 (a float; the
        # ceiling may sit below one per minute so fleet totals can undershoot).
        assert registry.loads.learned_ceilings() == {"deployment-a:bbbbbbbb": 0.9}

    def test_bound_only_rungs_calibrate_and_unpolicied_rungs_do_not(self) -> None:
        """A bound-only rung learns from its real window; unpolicied lanes never do."""
        throttle: JsonObject = {
            "failure_class": "throttled",
            "safe_message": "provider throttled the request",
            "failover_eligible": True,
        }
        # Bound-only: the reservation fed the window, so the throttle clamps
        # to the observed dispatch rate rather than an empty window's floor.
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _bounded_pair(4)
        _admit(registry, deployments, request_id="request-1")
        started = _start(registry, ordinal=0, request_id="request-1")
        _settle(
            registry,
            attempt_id=str(started["attempt_id"]),
            outcome="failed",
            finalize=True,
            failure=throttle,
            request_id="request-1",
        )
        assert registry.loads.learned_ceilings() == {"deployment-a:bbbbbbbb": 0.9}
        # Unpolicied: a throttle teaches nothing (nothing would enforce it and
        # the window never observed the lane's rate).
        bare_ledger = _RecordingLedger()
        bare_registry = NativeAttemptAccounting(bare_ledger)
        bare = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        _admit(bare_registry, bare, request_id="request-1")
        bare_started = _start(bare_registry, ordinal=0, request_id="request-1")
        _settle(
            bare_registry,
            attempt_id=str(bare_started["attempt_id"]),
            outcome="failed",
            finalize=True,
            failure=throttle,
            request_id="request-1",
        )
        assert bare_registry.loads.learned_ceilings() == {}


class TestRateLimitSettlement:
    """Harvested rate-limit headers reach the ledger and the throttle window."""

    def test_settle_plumbs_harvested_headers_to_the_ledger(self) -> None:
        """The normalized header integers ride the finish_attempt kwargs."""
        registry, ledger, _entry = _registry()
        started = _start(registry, ordinal=0)
        registry.settle(
            json.dumps(
                {
                    "request_id": "request-one",
                    "attempt_id": str(started["attempt_id"]),
                    "outcome": "completed",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                    "tool_names": [],
                    "failure": None,
                    "finalize": True,
                    "opened": True,
                    "rate_limit_headers": {
                        "x-ratelimit-limit-requests": "10000",
                        "x-ratelimit-remaining-requests": "9999",
                        "x-ratelimit-limit-tokens": "180000000",
                        "x-ratelimit-remaining-tokens": "179000000",
                    },
                }
            )
        )
        assert ledger.rate_limit_settlements == [
            {
                "attempt_id": str(started["attempt_id"]),
                "retry_after_seconds": None,
                "ratelimit_limit_requests": 10_000,
                "ratelimit_remaining_requests": 9_999,
                "ratelimit_limit_tokens": 180_000_000,
                "ratelimit_remaining_tokens": 179_000_000,
            }
        ]

    def test_settle_without_headers_records_no_rate_limit_values(self) -> None:
        """An engine that sends no header map keeps every kwarg None."""
        registry, ledger, _entry = _registry()
        started = _start(registry, ordinal=0)
        _settle(
            registry,
            attempt_id=str(started["attempt_id"]),
            outcome="completed",
            finalize=True,
        )
        assert ledger.rate_limit_settlements == []

    def test_settle_feeds_the_cached_fraction_ewma(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Settled cached and input tokens reach the load registry's EWMA."""
        recorded: list[tuple[tuple[str, str], str, int, int]] = []
        registry, _ledger, _entry = _registry()

        def _record(
            key: tuple[str, str],
            organization_id: str,
            *,
            cached_tokens: int,
            input_tokens: int,
        ) -> None:
            """Record one EWMA sample instead of folding it."""
            recorded.append((key, organization_id, cached_tokens, input_tokens))

        monkeypatch.setattr(registry.loads, "record_settle", _record)
        started = _start(registry, ordinal=0)
        settlement = json.dumps(
            {
                "request_id": "request-one",
                "attempt_id": str(started["attempt_id"]),
                "outcome": "completed",
                "usage": {
                    "input_tokens": 1_000,
                    "cached_input_tokens": 800,
                    "output_tokens": 5,
                },
                "tool_names": [],
                "failure": None,
                "finalize": False,
                "opened": True,
            }
        )
        registry.settle(settlement)
        # A redelivered settlement (the ledger write is idempotent) must not
        # fold the same attempt's sample into the EWMA a second time.
        registry.settle(settlement)
        assert recorded == [(("deployment-a", "b" * 64), "organization-one", 800, 1_000)]

    def test_cache_sample_gate_excludes_promo_funded_attempts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A hosted gate can veto samples so promo replay cannot buy weight.

        A gate answering False (the host marked the attempt promo-funded) and
        a raising gate both skip the fold; only an admitted attempt records.
        """
        for verdict, folds in (("deny", 0), ("raise", 0), ("admit", 1)):
            recorded: list[str] = []
            ledger = _RecordingLedger()

            def _gate(attempt_id: str, verdict: str = verdict) -> bool:
                """Answer the scripted verdict for every attempt."""
                del attempt_id
                if verdict == "raise":
                    raise RuntimeError("scripted gate failure")
                return verdict == "admit"

            registry = NativeAttemptAccounting(ledger, cache_sample_gate=_gate)
            deployments = (
                _deployment("deployment-a", connection_sha256="b" * 64),
                _deployment("deployment-b", connection_sha256="c" * 64),
            )
            entry = _admit(registry, deployments, request_id="request-1")
            del entry

            def _record(
                key: tuple[str, str],
                organization_id: str,
                *,
                cached_tokens: int,
                input_tokens: int,
                folds: list[str] = recorded,
            ) -> None:
                """Record the fold instead of applying it."""
                del key, organization_id, cached_tokens, input_tokens
                folds.append("fold")

            monkeypatch.setattr(registry.loads, "record_settle", _record)
            started = _start(registry, ordinal=0, request_id="request-1")
            registry.settle(
                json.dumps(
                    {
                        "request_id": "request-1",
                        "attempt_id": str(started["attempt_id"]),
                        "outcome": "completed",
                        "usage": {
                            "input_tokens": 1_000,
                            "cached_input_tokens": 800,
                            "output_tokens": 5,
                        },
                        "tool_names": [],
                        "failure": None,
                        "finalize": True,
                        "opened": True,
                    }
                )
            )
            assert len(recorded) == folds, verdict

    @pytest.mark.parametrize(
        ("surface", "marker", "opened", "expected"),
        [
            (GatewayApiSurface.DECISIONS, True, False, True),
            (GatewayApiSurface.DECISIONS, False, False, False),
            (GatewayApiSurface.DECISIONS, True, True, False),
            (GatewayApiSurface.CHAT_COMPLETIONS, True, False, False),
        ],
    )
    def test_swept_rejection_keeps_exact_scoped_liability_evidence(
        self,
        surface: GatewayApiSurface,
        marker: bool,
        opened: bool,
        expected: bool,
    ) -> None:
        """A failed ledger write must not change a rejection into unknown paid work on retry."""
        registry, ledger, entry = _registry()
        started = _start(registry, ordinal=0)
        entry.authorization = entry.authorization.model_copy(update={"surface": surface})
        ledger.fail_finishes = 1
        settlement = json.dumps(
            {
                "request_id": entry.authorization.request_id,
                "attempt_id": str(started["attempt_id"]),
                "outcome": "failed",
                "usage": None,
                "failure": {"failure_class": "provider_internal", "safe_message": "rejected"},
                "finalize": True,
                "opened": opened,
                "decision_provider_rejected": marker,
            }
        )
        with pytest.raises(NativeBridgeError):
            registry.settle(settlement)
        first = ledger.terminal_events[-1]
        assert first is not None and first.decision_provider_rejected is expected
        assert entry.pending_settlement is not None
        registry.sweep_expired()
        recovered = ledger.terminal_events[-1]
        assert recovered is not None and recovered.decision_provider_rejected is expected
        assert recovered.usage is None
        assert entry.pending_settlement is None
        assert len(ledger.finished) == 1

    def test_swept_retained_settlement_still_records_the_cache_fraction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A settlement recovered by the sweep feeds the EWMA like a direct one."""
        recorded: list[tuple[tuple[str, str], str, int, int]] = []
        registry, ledger, _entry = _registry()

        def _record(
            key: tuple[str, str],
            organization_id: str,
            *,
            cached_tokens: int,
            input_tokens: int,
        ) -> None:
            """Record one EWMA sample instead of folding it."""
            recorded.append((key, organization_id, cached_tokens, input_tokens))

        monkeypatch.setattr(registry.loads, "record_settle", _record)
        started = _start(registry, ordinal=0)
        ledger.fail_finishes = 1
        settlement = json.dumps(
            {
                "request_id": "request-one",
                "attempt_id": str(started["attempt_id"]),
                "outcome": "completed",
                "usage": {
                    "input_tokens": 1_000,
                    "cached_input_tokens": 800,
                    "output_tokens": 5,
                },
                "tool_names": [],
                "failure": None,
                "finalize": True,
                "opened": True,
                "rate_limit_headers": {"x-ratelimit-remaining-requests": "9999"},
            }
        )
        with pytest.raises(NativeBridgeError):
            registry.settle(settlement)
        assert recorded == []
        registry.sweep_expired()
        assert recorded == [(("deployment-a", "b" * 64), "organization-one", 800, 1_000)]
        # The harvested rate-limit values ride the swept write too.
        assert ledger.rate_limit_settlements == [
            {
                "attempt_id": str(started["attempt_id"]),
                "retry_after_seconds": None,
                "ratelimit_limit_requests": None,
                "ratelimit_remaining_requests": 9_999,
                "ratelimit_limit_tokens": None,
                "ratelimit_remaining_tokens": None,
            }
        ]


class TestStickySpillBindings:
    """Dispatches record conversation bindings; disclosures name sticky leads."""

    def test_affinity_dispatch_binds_the_fingerprint_to_its_rung(self) -> None:
        """A sticky-enabled rung records where the conversation's cache lives."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(sticky_spill_seconds=600),
            ),
            _deployment(
                "deployment-b",
                connection_sha256="c" * 64,
                dispatch=GatewayRungDispatchPolicy(sticky_spill_seconds=600),
            ),
        )
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"conversation-1",
        )
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        assert registry.sticky.bound_deployment(b"conversation-1") == "deployment-a"
        # A spilled dispatch of another conversation binds to the spill rung.
        bounded = (
            deployments[0].model_copy(
                update={
                    "gateway": deployments[0].gateway.model_copy(
                        update={
                            "dispatch": GatewayRungDispatchPolicy(
                                concurrency_bound=1, sticky_spill_seconds=600
                            )
                        }
                    )
                }
            ),
            deployments[1],
        )
        _admit(
            registry,
            bounded,
            request_id="request-2",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"conversation-2",
        )
        _admit(
            registry,
            bounded,
            request_id="request-3",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"conversation-3",
        )
        assert _start(registry, ordinal=0, request_id="request-2")["route_depth"] == 0
        spilled = _start(registry, ordinal=0, request_id="request-3")
        assert spilled["route_depth"] == 1
        assert registry.sticky.bound_deployment(b"conversation-3") == "deployment-b"

    def test_rung_without_sticky_lifetime_records_no_binding(self) -> None:
        """No authored lifetime means no binding, even on an affinity pool."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"conversation-1",
        )
        _start(registry, ordinal=0, request_id="request-1")
        assert registry.sticky.size() == 0

    def test_sticky_lead_discloses_affinity_sticky(self) -> None:
        """A route whose depth 0 was sticky-chosen names the binding, not rendezvous."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"conversation-1",
            sticky_preferred=True,
        )
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        assert ledger.started[0]["dispatch_reason"] == "affinity_sticky"
        assert ledger.started[0]["preferred_deployment_id"] is None


class TestFreshSessionSpillDispatch:
    """The early threshold spills fresh sessions and keeps warm ones home."""

    def test_fresh_session_sheds_early_while_a_warm_session_admits(self) -> None:
        """At the early threshold the fresh session spills, the bound one stays."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(
                    concurrency_bound=2,
                    fresh_session_spill_fraction=0.5,
                    sticky_spill_seconds=600,
                ),
            ),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        # A first (fresh) conversation occupies the sub-threshold slot and, by
        # dispatching, becomes warm on the rung.
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"warm-conversation",
        )
        assert _start(registry, ordinal=0, request_id="request-1")["route_depth"] == 0
        # A second fresh conversation hits the early threshold (1 >= 2 * 0.5)
        # and spills, disclosed as a fresh-session spill...
        _admit(
            registry,
            deployments,
            request_id="request-2",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"fresh-conversation",
        )
        spilled = _start(registry, ordinal=0, request_id="request-2")
        assert spilled["route_depth"] == 1
        assert ledger.started[1]["dispatch_reason"] == "fresh_session_spill"
        assert ledger.started[1]["preferred_deployment_id"] == "deployment-a"
        assert registry.rung_rate_counters() == (0, 1)
        # ...while the warm conversation's next turn rides to the hard bound.
        _admit(
            registry,
            deployments,
            request_id="request-3",
            failover_mode="maximize_cache_affinity",
            affinity_fingerprint=b"warm-conversation",
        )
        assert _start(registry, ordinal=0, request_id="request-3")["route_depth"] == 0


_THROTTLE: JsonObject = {
    "failure_class": "throttled",
    "safe_message": "provider throttled the request",
    "failover_eligible": True,
}


def _settle_with_usage(
    registry: NativeAttemptAccounting,
    *,
    attempt_id: str,
    request_id: str,
    cached_input_tokens: int,
    input_tokens: int,
) -> None:
    """Settle one completed attempt with observed usage, finalizing its request."""
    registry.settle(
        json.dumps(
            {
                "request_id": request_id,
                "attempt_id": attempt_id,
                "outcome": "completed",
                "usage": {
                    "input_tokens": input_tokens,
                    "cached_input_tokens": cached_input_tokens,
                    "output_tokens": 5,
                },
                "tool_names": [],
                "failure": None,
                "finalize": True,
                "opened": True,
            }
        )
    )


@pytest.mark.parametrize("mode", ["maximize_availability", "maximize_cache_affinity"])
def test_recovery_placement_reason_does_not_replace_throttle_redial_reason(
    mode: FailoverMode,
) -> None:
    """Initial recovery placement and a later physical backoff remain distinguishable."""
    ledger = _RecordingLedger()
    registry = NativeAttemptAccounting(ledger)
    deployments = (_deployment("deployment-a", connection_sha256="b" * 64),)
    entry = _admit(
        registry,
        deployments,
        request_id="request-1",
        failover_mode=mode,
        throttle_redial=GatewayThrottleRedialPolicy(
            max_attempts=1, base_delay_ms=100, max_delay_ms=100
        ),
    )
    entry.recovery_reason = "retained_warm_fallback"
    first = _start(registry, ordinal=0, request_id="request-1")
    assert ledger.started[0]["dispatch_reason"] == "retained_warm_fallback"
    _settle(
        registry,
        attempt_id=str(first["attempt_id"]),
        outcome="failed",
        finalize=False,
        failure=_THROTTLE,
        request_id="request-1",
    )
    redial = _start(
        registry,
        ordinal=1,
        current_depth=0,
        failure=_THROTTLE,
        throttle_backoff=True,
        request_id="request-1",
    )
    assert redial["route_depth"] == 0
    assert ledger.started[1]["dispatch_reason"] == "throttle_backoff"
    assert ledger.started[1]["preferred_deployment_id"] is None
    registry.abandon(json.dumps({"request_id": "request-1"}))


def test_recovery_placement_reason_does_not_replace_forced_overflow() -> None:
    """A retained route forced past its capacity reports the real admission override."""
    ledger = _RecordingLedger()
    registry = NativeAttemptAccounting(ledger)
    deployments = (_bounded_pair(1)[0],)
    _admit(registry, deployments, request_id="holder")
    _start(registry, ordinal=0, request_id="holder")
    entry = _admit(
        registry, deployments, request_id="overflow", failover_mode="maximize_cache_affinity"
    )
    entry.recovery_reason = "retained_warm_fallback"
    assert _start(registry, ordinal=0, request_id="overflow")["route_depth"] == 0
    assert ledger.started[-1]["dispatch_reason"] == "saturated_overflow"
    assert registry.rung_admission_counters() == (1, 1, 0)
    for request_id in ("holder", "overflow"):
        registry.abandon(json.dumps({"request_id": request_id}))


class TestThrottleCacheThreshold:
    """The per-request cache-stakes throttle decision and its disclosures."""

    def test_cold_failover_discloses_the_throttled_rung_on_the_next_attempt(self) -> None:
        """Below the threshold a throttle fails over, disclosed as throttle_failover_cold.

        The organization has no cache evidence on the lead rung, so the
        fraction reads 0 and the request advances; the cold attempt names the
        throttled warm rung as its bypassed preferred counterfactual.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache",
            throttle_cache_threshold=0.5,
        )
        first = _start(registry, ordinal=0, request_id="request-1")
        assert first["route_depth"] == 0
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        failover = _start(
            registry, ordinal=1, current_depth=0, failure=_THROTTLE, request_id="request-1"
        )
        assert failover["route_depth"] == 1
        assert ledger.started[0]["dispatch_reason"] is None
        assert ledger.started[1]["dispatch_reason"] == "throttle_failover_cold"
        assert ledger.started[1]["preferred_deployment_id"] == "deployment-a"
        assert registry.throttle_cache_counters() == (0, 1, 0, 0)

    def test_warm_cache_surfaces_the_throttle_instead_of_failing_over(self) -> None:
        """At or above the threshold the ladder ends and the caller gets the throttle.

        The organization's earlier settled traffic on the lead rung taught the
        worker a cached fraction of 0.9, so under a 0.5 threshold the throttle
        surfaces even though the pool's mode (availability) would fail over.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        _admit(registry, deployments, request_id="request-warm", throttle_cache_threshold=0.5)
        warm = _start(registry, ordinal=0, request_id="request-warm")
        _settle_with_usage(
            registry,
            attempt_id=str(warm["attempt_id"]),
            request_id="request-warm",
            cached_input_tokens=900,
            input_tokens=1_000,
        )
        assert registry.loads.cached_fraction(("deployment-a", "b" * 64), "organization-one") == (
            pytest.approx(0.9)
        )

        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_availability",
            throttle_cache_threshold=0.5,
        )
        first = _start(registry, ordinal=0, request_id="request-1")
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        surfaced = _start(
            registry, ordinal=1, current_depth=0, failure=_THROTTLE, request_id="request-1"
        )
        assert surfaced["exhausted"] is True
        exhaustion = surfaced["failure"]
        assert isinstance(exhaustion, dict)
        assert exhaustion["failure_class"] == "throttled"
        # No cold attempt was reserved; the request terminalized as throttled.
        assert [row["deployment_id"] for row in ledger.started] == ["deployment-a", "deployment-a"]
        assert ledger.finished_requests[-1].failure_class == GatewayFailureClass.THROTTLED
        assert registry.throttle_cache_counters() == (1, 0, 0, 0)

    def test_another_organizations_cache_never_counts(self) -> None:
        """The fraction is scoped to the requesting organization on the throttled rung."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        registry.loads.record_settle(
            ("deployment-a", "b" * 64),
            "organization-other",
            cached_tokens=1_000,
            input_tokens=1_000,
        )
        _admit(registry, deployments, request_id="request-1", throttle_cache_threshold=0.5)
        first = _start(registry, ordinal=0, request_id="request-1")
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        failover = _start(
            registry, ordinal=1, current_depth=0, failure=_THROTTLE, request_id="request-1"
        )
        assert failover["route_depth"] == 1
        assert ledger.started[1]["dispatch_reason"] == "throttle_failover_cold"

    def test_no_threshold_keeps_legacy_decisions_and_records_nothing(self) -> None:
        """Unauthored pools decide by mode as before: no disclosure, no counters."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        # Even a fully warm cache changes nothing without a threshold.
        registry.loads.record_settle(
            ("deployment-a", "b" * 64), "organization-one", cached_tokens=1_000, input_tokens=1_000
        )
        _admit(registry, deployments, request_id="request-1", failover_mode="maximize_availability")
        first = _start(registry, ordinal=0, request_id="request-1")
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        failover = _start(
            registry, ordinal=1, current_depth=0, failure=_THROTTLE, request_id="request-1"
        )
        assert failover["route_depth"] == 1
        assert all(row["dispatch_reason"] is None for row in ledger.started)

        _admit(registry, deployments, request_id="request-2", failover_mode="maximize_cache")
        first = _start(registry, ordinal=0, request_id="request-2")
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-2",
        )
        surfaced = _start(
            registry, ordinal=1, current_depth=0, failure=_THROTTLE, request_id="request-2"
        )
        assert surfaced["exhausted"] is True
        assert registry.throttle_cache_counters() == (0, 0, 0, 0)

    def test_cold_decision_that_exhausts_the_ladder_counts_no_failover(self) -> None:
        """A below-threshold throttle with nothing claimable ends as a plain exhausted throttle.

        The decision was to fail over, but no fallback attempt was reserved,
        so neither disposition is counted and no attempt discloses a cold
        failover: the metric reports only failovers that happened.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        entry = _admit(registry, deployments, request_id="request-1", throttle_cache_threshold=0.5)
        # The only fallback rung sits inside its own provider throttle window.
        registry.health.failed(
            deployment_health_key(entry.authorization, deployments[1]),
            GatewayFailure(
                failure_class=GatewayFailureClass.THROTTLED,
                safe_message="provider throttled the request",
                retry_after_seconds=30,
            ),
        )
        first = _start(registry, ordinal=0, request_id="request-1")
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        exhausted = _start(
            registry, ordinal=1, current_depth=0, failure=_THROTTLE, request_id="request-1"
        )
        assert exhausted["exhausted"] is True
        assert len(ledger.started) == 1
        assert registry.throttle_cache_counters() == (0, 0, 0, 0)


class TestThrottleRedial:
    """Post-backoff redials of a throttled rung and their disclosures."""

    def test_backoff_redials_reserve_the_same_rung_then_the_cold_advance_is_disclosed(
        self,
    ) -> None:
        """Each redial is its own attempt row on the warm rung; the spent budget fails over."""
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache",
            throttle_redial=GatewayThrottleRedialPolicy(
                max_attempts=2, base_delay_ms=100, max_delay_ms=2_000
            ),
        )
        first = _start(registry, ordinal=0, request_id="request-1")
        assert first["route_depth"] == 0
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        # The data plane waited the backoff: two redials of the throttled rung,
        # each reserved through the rung's own throttle window.
        for ordinal in (1, 2):
            redial = _start(
                registry,
                ordinal=ordinal,
                current_depth=0,
                failure=_THROTTLE,
                request_id="request-1",
                throttle_backoff=True,
            )
            assert redial["route_depth"] == 0
            assert ledger.started[ordinal]["dispatch_reason"] == "throttle_backoff"
            assert ledger.started[ordinal]["preferred_deployment_id"] is None
            _settle(
                registry,
                attempt_id=str(redial["attempt_id"]),
                outcome="failed",
                finalize=False,
                failure=_THROTTLE,
                request_id="request-1",
            )
        # The budget is spent: the data plane no longer asks to wait, and
        # the throttle advances cold under maximize_cache instead of surfacing.
        cold = _start(
            registry, ordinal=3, current_depth=0, failure=_THROTTLE, request_id="request-1"
        )
        assert cold["route_depth"] == 1
        assert ledger.started[3]["dispatch_reason"] == "throttle_failover_cold"
        assert ledger.started[3]["preferred_deployment_id"] == "deployment-a"
        assert [row["attempt_ordinal"] for row in ledger.started] == [0, 1, 2, 3]
        assert registry.throttle_cache_counters() == (0, 1, 2, 0)

    @pytest.mark.parametrize("saturation", ["overflow", "refuse"])
    def test_backoff_redial_is_force_admitted_past_the_warm_rungs_own_rate_shed(
        self, saturation: Literal["overflow", "refuse"]
    ) -> None:
        """A paid-for redial stays on the throttled rung when its rate window would shed it.

        The warm rung authors ``requests_per_minute: 1`` per worker and this
        request's first attempt already spent that window before the provider
        throttled it. After the data plane waited the pool's backoff, the
        redial is admitted THERE anyway, disclosed ``throttle_backoff`` with no
        counterfactual (never ``rate_limit`` on the cold rung, never
        ``saturated_overflow``): the per-minute window is pacing the redial
        already paid on the provider's 429 clock. The shed is still counted,
        and the forced redial has its own worker counter. Once the redial
        budget is spent the next throttle advances cold as
        ``throttle_failover_cold`` exactly as before.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _rated_pair(requests_per_minute=1)
        deployments = tuple(
            deployment.model_copy(
                update={
                    "gateway": deployment.gateway.model_copy(
                        update={
                            "dispatch": GatewayRungDispatchPolicy(
                                concurrency_bound=10,
                                requests_per_minute=1,
                                saturation=saturation,
                            )
                        }
                    )
                }
            )
            for deployment in deployments
        )
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache",
            throttle_redial=GatewayThrottleRedialPolicy(
                max_attempts=1, base_delay_ms=100, max_delay_ms=2_000
            ),
        )
        first = _start(registry, ordinal=0, request_id="request-1")
        assert first["route_depth"] == 0
        assert ledger.started[0]["dispatch_reason"] is None
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        redial = _start(
            registry,
            ordinal=1,
            current_depth=0,
            failure=_THROTTLE,
            request_id="request-1",
            throttle_backoff=True,
        )
        assert redial["route_depth"] == 0
        assert ledger.started[1]["deployment_id"] == "deployment-a"
        assert ledger.started[1]["dispatch_reason"] == "throttle_backoff"
        assert ledger.started[1]["preferred_deployment_id"] is None
        # The rate shed happened and is counted as one; the forced admission is
        # a backoff redial, not a saturated overflow.
        assert registry.rung_admission_counters() == (1, 0, 0)
        assert registry.rung_rate_counters() == (1, 0)
        assert registry.throttle_cache_counters() == (0, 0, 1, 1)
        _settle(
            registry,
            attempt_id=str(redial["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        cold = _start(
            registry, ordinal=2, current_depth=0, failure=_THROTTLE, request_id="request-1"
        )
        assert cold["route_depth"] == 1
        assert ledger.started[2]["deployment_id"] == "deployment-b"
        assert ledger.started[2]["dispatch_reason"] == "throttle_failover_cold"
        assert ledger.started[2]["preferred_deployment_id"] == "deployment-a"
        assert [row["attempt_ordinal"] for row in ledger.started] == [0, 1, 2]
        assert registry.throttle_cache_counters() == (0, 1, 1, 1)

    def test_a_non_redial_rate_shed_after_a_real_failure_still_spills_sideways(self) -> None:
        """Only the redialed rung is kept; a shed elsewhere on a failed ladder spills as today.

        Rung 1 authors ``requests_per_minute: 1`` and another request already
        holds its window. This request's throttle on rung 0 advances cold with a
        spent budget; the shed on rung 1 is not a redial of rung 1, so it spills
        on to rung 2. The disclosure names the first bypass of the walk, the
        cold advance past the throttled rung 0, and the shed is counted.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment(
                "deployment-b",
                connection_sha256="c" * 64,
                dispatch=GatewayRungDispatchPolicy(requests_per_minute=1),
            ),
            _deployment("deployment-c", connection_sha256="d" * 64),
        )
        _admit(registry, (deployments[1],), request_id="request-other")
        assert _start(registry, ordinal=0, request_id="request-other")["route_depth"] == 0
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache",
            throttle_redial=GatewayThrottleRedialPolicy(
                max_attempts=1, base_delay_ms=100, max_delay_ms=2_000
            ),
        )
        first = _start(registry, ordinal=0, request_id="request-1")
        assert first["route_depth"] == 0
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        redial = _start(
            registry,
            ordinal=1,
            current_depth=0,
            failure=_THROTTLE,
            request_id="request-1",
            throttle_backoff=True,
        )
        assert redial["route_depth"] == 0
        _settle(
            registry,
            attempt_id=str(redial["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        spilled = _start(
            registry, ordinal=2, current_depth=0, failure=_THROTTLE, request_id="request-1"
        )
        assert spilled["route_depth"] == 2
        assert ledger.started[3]["deployment_id"] == "deployment-c"
        assert ledger.started[3]["dispatch_reason"] == "throttle_failover_cold"
        assert ledger.started[3]["preferred_deployment_id"] == "deployment-a"
        assert registry.rung_admission_counters() == (1, 0, 0)
        assert registry.rung_rate_counters() == (1, 0)
        assert registry.throttle_cache_counters() == (0, 1, 1, 0)

    def test_backoff_redial_shed_by_the_concurrency_bound_spills_sideways(self) -> None:
        """The hard per-worker bound stays hard for a redial; only the rate window is pacing.

        Rung 0 authors ``concurrency_bound: 1``. This request's first attempt
        held the slot until the provider throttled it; a request under another
        catalog revision (its own health view, the same physical rung) then
        took the slot. The post-backoff redial is shed ``queue_bound`` and
        spills sideways to rung 1 exactly like any other dispatch: the bound
        protects the provider connection and the other tenants on the rung,
        so no redial force-admits past it, and nothing is counted as a backoff
        redial. Only the redial's own accounting deltas are asserted: the
        slot-holder's admission on a single-rung ladder is not under test.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = _bounded_pair(1)
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache",
            throttle_redial=GatewayThrottleRedialPolicy(
                max_attempts=1, base_delay_ms=100, max_delay_ms=2_000
            ),
        )
        first = _start(registry, ordinal=0, request_id="request-1")
        assert first["route_depth"] == 0
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        _admit(
            registry,
            (deployments[0],),
            request_id="request-other",
            organization_id="organization-two",
            catalog_sha256="f" * 64,
        )
        assert _start(registry, ordinal=0, request_id="request-other")["route_depth"] == 0
        sheds_before, overflows_before, _ = registry.rung_admission_counters()
        redial = _start(
            registry,
            ordinal=1,
            current_depth=0,
            failure=_THROTTLE,
            request_id="request-1",
            throttle_backoff=True,
        )
        assert redial["route_depth"] == 1
        assert ledger.started[2]["deployment_id"] == "deployment-b"
        assert ledger.started[2]["dispatch_reason"] == "queue_bound"
        assert ledger.started[2]["preferred_deployment_id"] == "deployment-a"
        sheds_after, overflows_after, _ = registry.rung_admission_counters()
        assert (sheds_after - sheds_before, overflows_after - overflows_before) == (1, 0)
        assert registry.throttle_cache_counters() == (0, 0, 0, 0)

    def test_budget_rejection_of_a_forced_redial_releases_the_forced_state(self) -> None:
        """A redial forced past rung 0's rate shed, then budget-rejected there, forces nothing else.

        Rung 0 and rung 1 both author ``requests_per_minute: 1``; another
        request already holds rung 1's window, and rung 0's hard deployment
        budget rejects the redial after the shed was force-admitted. The
        ladder advances to rung 1 with the forced state cleared, so rung 1's
        own rate shed spills the request on to rung 2 (two sheds, zero
        saturated overflows, zero backoff redials) instead of rung 1 being
        forced open and disclosed ``saturated_overflow``.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment(
                "deployment-a",
                connection_sha256="b" * 64,
                dispatch=GatewayRungDispatchPolicy(requests_per_minute=1),
            ),
            _deployment(
                "deployment-b",
                connection_sha256="c" * 64,
                dispatch=GatewayRungDispatchPolicy(requests_per_minute=1),
            ),
            _deployment("deployment-c", connection_sha256="d" * 64),
        )
        _admit(registry, (deployments[1],), request_id="request-other")
        assert _start(registry, ordinal=0, request_id="request-other")["route_depth"] == 0
        _admit(
            registry,
            deployments,
            request_id="request-1",
            failover_mode="maximize_cache",
            throttle_redial=GatewayThrottleRedialPolicy(
                max_attempts=1, base_delay_ms=100, max_delay_ms=2_000
            ),
        )
        first = _start(registry, ordinal=0, request_id="request-1")
        assert first["route_depth"] == 0
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="failed",
            finalize=False,
            failure=_THROTTLE,
            request_id="request-1",
        )
        ledger.budget_rejections["deployment-a"] = BudgetScopeKind.DEPLOYMENT
        redial = _start(
            registry,
            ordinal=1,
            current_depth=0,
            failure=_THROTTLE,
            request_id="request-1",
            throttle_backoff=True,
        )
        assert redial["route_depth"] == 2
        assert ledger.started[2]["deployment_id"] == "deployment-c"
        assert ledger.started[2]["dispatch_reason"] != "saturated_overflow"
        assert ledger.started[2]["dispatch_reason"] != "throttle_backoff"
        assert registry.rung_admission_counters() == (2, 0, 0)
        assert registry.rung_rate_counters() == (2, 0)
        assert registry.throttle_cache_counters() == (0, 0, 0, 0)
        assert registry.loads.inflight(("deployment-b", "c" * 64)) == 1


class _LegacySignatureLedger(_RecordingLedger):
    """A hosted ledger whose settle predates the ``upstream_provider`` keyword."""

    def finish_attempt(  # ty: ignore[invalid-method-override] - the drift under test
        self,
        *,
        attempt_id: str,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool = True,
        first_token_at: datetime | None = None,
        retry_after_seconds: int | None = None,
        ratelimit_limit_requests: int | None = None,
        ratelimit_remaining_requests: int | None = None,
        ratelimit_limit_tokens: int | None = None,
        ratelimit_remaining_tokens: int | None = None,
    ) -> None:
        """Record the settle exactly as the previous engine handed it over."""
        del retry_after_seconds, ratelimit_limit_requests
        del ratelimit_remaining_requests, ratelimit_limit_tokens, ratelimit_remaining_tokens
        self.first_token_times.append(first_token_at)
        self.terminal_events.append(terminal_event)
        self.finished.append(
            {"attempt_id": attempt_id, "finalize": finalize_request, "failed": failure is not None}
        )


@pytest.mark.parametrize("writes", [None, 0, 25])
@pytest.mark.parametrize("legacy", [False, True])
def test_cache_write_usage_keeps_legacy_and_current_host_signatures(
    writes: int | None, legacy: bool
) -> None:
    """Cache writes ride typed usage, never a new keyword an older host must accept."""
    ledger = _LegacySignatureLedger() if legacy else _RecordingLedger()
    registry = NativeAttemptAccounting(cast("SyncWriteLedger", ledger))
    _admit(registry, _bounded_pair(1), request_id="cache-write-host")
    started = _start(registry, ordinal=0, request_id="cache-write-host")
    observed = datetime(2026, 9, 18, 1, 2, 3, tzinfo=UTC)
    registry.settle(
        json.dumps(
            {
                "request_id": "cache-write-host",
                "attempt_id": started["attempt_id"],
                "outcome": "completed",
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 5,
                    "cached_input_tokens": 50,
                    "cache_creation_input_tokens": writes,
                },
                "first_token_at": observed.isoformat(),
                "upstream_provider": "Azure",
                "finalize": True,
                "opened": True,
            }
        )
    )
    (event,) = ledger.terminal_events
    assert event is not None and event.usage is not None
    assert event.usage.cache_creation_input_tokens == writes
    assert ledger.first_token_times == [observed]
    assert ledger.upstream_providers == ([] if legacy else ["Azure"])
    assert len(ledger.finished) == 1
    assert registry.entry("cache-write-host") is None


def _settle_naming_upstream(
    registry: NativeAttemptAccounting, *, attempt_id: str, request_id: str
) -> str:
    """One completed settle whose stream named the upstream that served it."""
    return registry.settle(
        json.dumps(
            {
                "request_id": request_id,
                "attempt_id": attempt_id,
                "outcome": "completed",
                "usage": None,
                "tool_names": [],
                "failure": None,
                "finalize": True,
                "opened": True,
                "upstream_provider": "Azure",
            }
        )
    )


def test_settle_hands_the_upstream_provider_only_to_a_ledger_that_accepts_it() -> None:
    """The hosted-ledger seam: a pre-keyword ledger settles cleanly; a current one gets the value.

    The engine repins independently of the host's ledger, so the new settle
    keyword must never TypeError a host that has not learned it (the 2026-08-30
    hosted-ledger incident class); the signature is probed once at construction.
    """
    legacy = _LegacySignatureLedger()
    # The older host shape is exactly the drift under test, so the protocol
    # mismatch is asserted away at this one seam.
    registry = NativeAttemptAccounting(cast("SyncWriteLedger", legacy))
    deployments = _bounded_pair(1)
    _admit(registry, deployments, request_id="request-1")
    started = _start(registry, ordinal=0, request_id="request-1")
    _settle_naming_upstream(registry, attempt_id=str(started["attempt_id"]), request_id="request-1")
    assert legacy.finished[-1]["finalize"] is True
    assert legacy.upstream_providers == []

    current = _RecordingLedger()
    registry = NativeAttemptAccounting(current)
    _admit(registry, deployments, request_id="request-2")
    started = _start(registry, ordinal=0, request_id="request-2")
    _settle_naming_upstream(registry, attempt_id=str(started["attempt_id"]), request_id="request-2")
    assert current.upstream_providers == ["Azure"]


def _settle_billing_searches(
    registry: NativeAttemptAccounting,
    *,
    attempt_id: str,
    request_id: str,
    web_search_requests: int | None,
    tool_search_requests: int | None = None,
) -> str:
    """One completed, token-bearing settle that bills the gateway's own search meters.

    ``None`` omits the key exactly as an engine predating the field does.
    """
    payload: JsonObject = {
        "request_id": request_id,
        "attempt_id": attempt_id,
        "outcome": "completed",
        "usage": {"input_tokens": 12, "output_tokens": 4},
        "tool_names": [],
        "failure": None,
        "finalize": True,
        "opened": True,
    }
    if web_search_requests is not None:
        payload["web_search_requests"] = web_search_requests
    if tool_search_requests is not None:
        payload["tool_search_requests"] = tool_search_requests
    return registry.settle(json.dumps(payload))


def test_settle_hands_web_search_requests_only_to_a_ledger_that_accepts_it() -> None:
    """The hosted-ledger seam for the search meter mirrors ``upstream_provider``.

    A ledger predating the keyword settles cleanly with it withheld; a current
    ledger receives the settled count; zero or an absent count is withheld from
    every ledger so an attempt that never searched settles as before the field.
    """
    legacy = _LegacySignatureLedger()
    registry = NativeAttemptAccounting(cast("SyncWriteLedger", legacy))
    deployments = _bounded_pair(1)
    _admit(registry, deployments, request_id="request-1")
    started = _start(registry, ordinal=0, request_id="request-1")
    _settle_billing_searches(
        registry,
        attempt_id=str(started["attempt_id"]),
        request_id="request-1",
        web_search_requests=3,
    )
    assert legacy.finished[-1]["finalize"] is True
    assert legacy.web_search_requests == []

    current = _RecordingLedger()
    registry = NativeAttemptAccounting(current)
    for ordinal, (request_id, count) in enumerate(
        (("request-2", 3), ("request-3", 0), ("request-4", None))
    ):
        _admit(registry, deployments, request_id=request_id)
        started = _start(registry, ordinal=0, request_id=request_id)
        _settle_billing_searches(
            registry,
            attempt_id=str(started["attempt_id"]),
            request_id=request_id,
            web_search_requests=count,
        )
        assert len(current.finished) == ordinal + 1
    terminal = current.terminal_events[0]
    assert terminal is not None and terminal.usage is not None
    assert terminal.usage.web_search_requests == 3
    assert current.web_search_requests == [3, None, None]


def test_swept_retained_settlement_still_bills_its_web_searches() -> None:
    """A settlement the sweep recovers hands the ledger the same search count as a direct one."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    ledger.fail_finishes = 1
    with pytest.raises(NativeBridgeError):
        _settle_billing_searches(
            registry,
            attempt_id=str(started["attempt_id"]),
            request_id="request-one",
            web_search_requests=2,
        )
    assert entry.pending_settlement is not None
    registry.sweep_expired()
    assert entry.pending_settlement is None
    assert len(ledger.finished) == 1
    assert ledger.web_search_requests == [2, 2]


class _PreToolSearchLedger(_RecordingLedger):
    """A hosted ledger that learned the web-search meter but not ``tool_search_requests``."""

    def finish_attempt(  # ty: ignore[invalid-method-override] - the drift under test
        self,
        *,
        attempt_id: str,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool = True,
        first_token_at: datetime | None = None,
        retry_after_seconds: int | None = None,
        ratelimit_limit_requests: int | None = None,
        ratelimit_remaining_requests: int | None = None,
        ratelimit_limit_tokens: int | None = None,
        ratelimit_remaining_tokens: int | None = None,
        upstream_provider: str | None = None,
        web_search_requests: int | None = None,
    ) -> None:
        """Record the settle exactly as the previous engine handed it over."""
        del first_token_at, retry_after_seconds, ratelimit_limit_requests
        del ratelimit_remaining_requests, ratelimit_limit_tokens, ratelimit_remaining_tokens
        self.upstream_providers.append(upstream_provider)
        self.web_search_requests.append(web_search_requests)
        self.terminal_events.append(terminal_event)
        self.finished.append(
            {"attempt_id": attempt_id, "finalize": finalize_request, "failed": failure is not None}
        )


def test_settle_hands_tool_search_requests_only_to_a_ledger_that_accepts_it() -> None:
    """The hosted-ledger seam for the tool-search meter mirrors ``web_search_requests``.

    A ledger that learned the web-search meter but predates the tool-search
    keyword settles cleanly with it withheld (and still receives the web-search
    count); a current ledger receives the settled count; zero or an absent
    count is withheld from every ledger.
    """
    legacy = _PreToolSearchLedger()
    registry = NativeAttemptAccounting(cast("SyncWriteLedger", legacy))
    deployments = _bounded_pair(1)
    _admit(registry, deployments, request_id="request-1")
    started = _start(registry, ordinal=0, request_id="request-1")
    _settle_billing_searches(
        registry,
        attempt_id=str(started["attempt_id"]),
        request_id="request-1",
        web_search_requests=1,
        tool_search_requests=3,
    )
    assert legacy.finished[-1]["finalize"] is True
    assert legacy.web_search_requests == [1]
    assert legacy.tool_search_requests == []

    current = _RecordingLedger()
    registry = NativeAttemptAccounting(current)
    for ordinal, (request_id, count) in enumerate(
        (("request-2", 3), ("request-3", 0), ("request-4", None))
    ):
        _admit(registry, deployments, request_id=request_id)
        started = _start(registry, ordinal=0, request_id=request_id)
        _settle_billing_searches(
            registry,
            attempt_id=str(started["attempt_id"]),
            request_id=request_id,
            web_search_requests=None,
            tool_search_requests=count,
        )
        assert len(current.finished) == ordinal + 1
    terminal = current.terminal_events[0]
    assert terminal is not None and terminal.usage is not None
    assert terminal.usage.tool_search_requests == 3
    assert terminal.usage.web_search_requests == 0
    assert current.tool_search_requests == [3, None, None]
    assert current.web_search_requests == [None, None, None]


def test_swept_retained_settlement_still_bills_its_tool_searches() -> None:
    """A settlement the sweep recovers hands the ledger the same tool-search count as a direct."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    ledger.fail_finishes = 1
    with pytest.raises(NativeBridgeError):
        _settle_billing_searches(
            registry,
            attempt_id=str(started["attempt_id"]),
            request_id="request-one",
            web_search_requests=1,
            tool_search_requests=2,
        )
    assert entry.pending_settlement is not None
    registry.sweep_expired()
    assert entry.pending_settlement is None
    assert len(ledger.finished) == 1
    assert ledger.web_search_requests == [1, 1]
    assert ledger.tool_search_requests == [2, 2]


class TestToolSearchRound:
    """A gateway tool-search round re-dials the serving rung as a fresh attempt."""

    def test_round_reserves_the_same_rung_with_its_own_dispatch_reason(self) -> None:
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(ledger)
        deployments = (
            _deployment("deployment-a", connection_sha256="b" * 64),
            _deployment("deployment-b", connection_sha256="c" * 64),
        )
        _admit(registry, deployments, request_id="request-1")
        first = _start(registry, ordinal=0, request_id="request-1")
        assert first["route_depth"] == 0
        _settle(
            registry,
            attempt_id=str(first["attempt_id"]),
            outcome="completed",
            finalize=False,
            request_id="request-1",
        )
        again = _start(
            registry, ordinal=1, current_depth=0, request_id="request-1", tool_search_round=True
        )
        assert again["route_depth"] == 0
        assert ledger.started[1]["dispatch_reason"] == "tool_search_round"
        assert ledger.started[1]["route_depth"] == 0
        # Not a throttle redial: the throttle budget is untouched.
        assert registry.throttle_cache_counters() == (0, 0, 0, 0)


@pytest.mark.parametrize("failed_cleanup", [False, True])
def test_abandon_during_committed_reservation_retains_and_closes_late_attempt(
    monkeypatch: pytest.MonkeyPatch,
    failed_cleanup: bool,
) -> None:
    """A cancelled callback cannot orphan a reservation committed before its result returns."""
    monkeypatch.setattr(NativeAttemptAccounting, "_sweep_loop", lambda self: None)
    ledger = _RecordingLedger()
    accounting = NativeAttemptAccounting(ledger)
    entry = _admit(
        accounting,
        (_deployment("lead", connection_sha256="b" * 64),),
        request_id="late-reservation",
        failover_mode="maximize_availability",
    )
    entry.web_search_requests = 1
    original = ledger.start_attempt
    committed, release = threading.Event(), threading.Event()
    results: list[JsonObject] = []
    errors: list[BaseException] = []

    def start() -> None:
        """Enter actual accounting and wait after its durable reservation commits."""
        try:
            results.append(_start(accounting, ordinal=0, request_id="late-reservation"))
        except BaseException as error:  # noqa: BLE001 - propagate the worker's failure.
            errors.append(error)

    def pause_after_commit(
        *,
        snapshot: ExecutionSnapshot,
        deployment: ExactModelDeployment,
        attempt_ordinal: int,
        route_depth: int,
        maximum_cost_nano_usd: int | None = None,
        reserved_input_tokens: int | None = None,
        reserved_output_tokens: int | None = None,
        route_reason: str | None = None,
        fallback_reason: str | None = None,
        dispatch_reason: str | None = None,
        preferred_deployment: ExactModelDeployment | None = None,
        service_tier: GatewayServiceTierAdmission | None = None,
    ) -> str:
        """Delay the existing typed ledger method without changing reservation semantics."""
        result = original(
            snapshot=snapshot,
            deployment=deployment,
            attempt_ordinal=attempt_ordinal,
            route_depth=route_depth,
            maximum_cost_nano_usd=maximum_cost_nano_usd,
            reserved_input_tokens=reserved_input_tokens,
            reserved_output_tokens=reserved_output_tokens,
            route_reason=route_reason,
            fallback_reason=fallback_reason,
            dispatch_reason=dispatch_reason,
            preferred_deployment=preferred_deployment,
        )
        committed.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(ledger, "start_attempt", pause_after_commit)
    worker = threading.Thread(target=start)
    worker.start()
    try:
        assert committed.wait(5)
        accounting.abandon(json.dumps({"request_id": "late-reservation"}))
        # Cancellation intent while reserve still owns the request lock is not
        # a failed ledger write and must not fence sibling admissions.
        accounting.require_clear("organization-one")
        assert not accounting.accounting_healthy
        assert accounting.entry("late-reservation") is entry
        assert not ledger.finished_requests and not ledger.finished
        if failed_cleanup:
            ledger.fail_finishes = 1
    finally:
        release.set()
        worker.join(5)
    assert not worker.is_alive()
    if failed_cleanup:
        assert len(errors) == 1 and isinstance(errors[0], NativeBridgeError)
        assert not results and accounting.entry("late-reservation") is entry
        assert entry.active_attempt_id is not None and not ledger.finished
        with pytest.raises(NativeBridgeError):
            accounting.require_clear("organization-one")
        accounting.sweep_expired()
    else:
        assert not errors and results and results[0].get("exhausted") is True
    assert len(ledger.started) == len(ledger.finished) == 1
    assert ledger.finished[0]["failure_class"] == "cancelled"
    assert ledger.terminal_events[-1] is not None
    assert ledger.terminal_events[-1].usage is None
    assert ledger.web_search_requests == ([1, 1] if failed_cleanup else [1])
    assert ledger.request_search_meters == []
    assert accounting.entry("late-reservation") is None
    accounting.sweep_expired()
    assert len(ledger.finished) == 1


@pytest.mark.parametrize("swept", [False, True])
@pytest.mark.parametrize("failure_class", ["provider_authentication", "provider_quota"])
def test_customer_account_failure_replaces_transport_recovery_only(
    monkeypatch: pytest.MonkeyPatch,
    swept: bool,
    failure_class: str,
) -> None:
    """Ledger and house health stay caller-owned while recovery remembers failed credentials."""
    monkeypatch.setattr(NativeAttemptAccounting, "_sweep_loop", lambda self: None)
    ledger, host, clock = _RecordingLedger(), RecoveryHostFake(), Clock()
    accounting = NativeAttemptAccounting(ledger, recovery_host=host)
    accounting.recovery = SessionRecoveryRegistry(clock=clock)
    entry = recovery_entry()
    usage = GatewayUsage(input_tokens=100, output_tokens=5, cached_input_tokens=80)
    record_session_outcome(accounting.recovery, host, entry, "attempt", usage, None)
    record_session_outcome(
        accounting.recovery,
        host,
        entry,
        "departure",
        None,
        GatewayFailure(failure_class=GatewayFailureClass.TRANSPORT, safe_message="transport"),
    )
    record_session_outcome(accounting.recovery, host, entry, "fallback", usage, None)
    entry.attempt_depths["account-failure"] = 0
    entry.active_attempt_id = "account-failure"
    accounting.register(entry)
    payload = json.dumps(
        {
            "request_id": entry.authorization.request_id,
            "attempt_id": "account-failure",
            "outcome": "failed",
            "failure": {
                "failure_class": failure_class,
                "safe_message": "account failed",
                "customer_owned": True,
            },
        }
    )
    if swept:
        ledger.fail_finishes = 1
        with pytest.raises(NativeBridgeError):
            accounting.settle(payload)
        clock.now += 1
        accounting.sweep_expired()
    else:
        accounting.settle(payload)
    assert ledger.finished[-1]["failure_class"] == "invalid_request"
    assert not accounting.health.suppressed(
        deployment_health_key(entry.authorization, entry.route.deployment)
    )
    clock.now += 10
    key = session_cache_key(entry)
    assert key is not None
    candidates = tuple(
        (d.deployment_id, entry.recovery_bindings[d.deployment_id].scope)
        for d in entry.route.deployments
    )
    scope = candidates[0][1]
    snapshot = RecoverySnapshot(
        loaded_at=clock.now,
        observations=(
            RecoveryObservation(
                scope=scope.operational(), cause="transport", observed_at=clock.now, healthy=True
            ),
        ),
        leases=(
            RecoveryLease(
                lease_id="after-account", scope=scope.operational(), expires_at=clock.now + 20
            ),
        ),
    )
    decision = accounting.recovery.choose(key, candidates, eligible=eligible, snapshot=snapshot)
    assert decision.deployment_id == entry.route.deployments[1].deployment_id
    assert decision.reason == "retained_warm_fallback"


def _retained_settlement(
    monkeypatch: pytest.MonkeyPatch, *, failing: bool = False
) -> tuple[NativeAttemptAccounting, _RecordingLedger, Clock, InflightRequest, JsonObject]:
    """Retain a real accounting write at its original arrival time for deterministic retry."""
    monkeypatch.setattr(NativeAttemptAccounting, "_sweep_loop", lambda self: None)
    ledger, host, clock = _RecordingLedger(), RecoveryHostFake(), Clock(now=990)
    accounting = NativeAttemptAccounting(ledger, recovery_host=host)
    assert accounting._sweeper is not None
    accounting._sweeper.join(timeout=5)
    accounting.recovery = SessionRecoveryRegistry(clock=clock)
    entry = recovery_entry()
    usage = GatewayUsage(input_tokens=100, output_tokens=5, cached_input_tokens=50)
    if failing:
        for attempt_id in ("attempt", "fallback"):
            record_session_outcome(accounting.recovery, host, entry, attempt_id, usage, None)
    attempt_id = "departure" if failing else "attempt"
    entry.active_attempt_id = attempt_id
    accounting.register(entry)
    payload: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": attempt_id,
        "outcome": "failed" if failing else "completed",
        "finalize": True,
    }
    if failing:
        payload["failure"] = {"failure_class": "transport", "safe_message": "synthetic failure"}
    else:
        payload["usage"] = usage.model_dump(mode="json")
    ledger.fail_finishes = 1
    clock.now = 1000
    with pytest.raises(NativeBridgeError):
        accounting.settle(json.dumps(payload))
    assert entry.pending_settlement == payload
    return accounting, ledger, clock, entry, payload


def test_delayed_sweep_cannot_clear_a_newer_attempts_observed_meter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sweep selected before a newer attempt cannot commit or clear its predecessor."""
    monkeypatch.setattr(NativeAttemptAccounting, "_sweep_loop", lambda self: None)
    accounting, ledger, entry = _registry()
    first = _start(accounting, ordinal=0)
    payload = {
        "request_id": "request-one",
        "attempt_id": first["attempt_id"],
        "outcome": "failed",
        "usage": {"input_tokens": 101, "output_tokens": 11},
        "failure": _retryable_failure(),
        "finalize": False,
    }
    ledger.fail_finishes = 1
    with pytest.raises(NativeBridgeError):
        accounting.settle(json.dumps(payload))
    selected = entry.pending_settlement
    assert selected is not None
    accounting.settle(json.dumps(payload))
    second = _start(accounting, ordinal=1, failure=_retryable_failure())
    newer = {
        **payload,
        "attempt_id": second["attempt_id"],
        "finalize": True,
        "usage": {"input_tokens": 303, "output_tokens": 33},
    }
    ledger.fail_finishes = 1
    with pytest.raises(NativeBridgeError):
        accounting.settle(json.dumps(newer))
    assert not settle_swept(accounting, "request-one", entry, selected)
    assert entry.pending_settlement == newer
    accounting.sweep_expired()
    assert entry.pending_settlement is None
    terminal = ledger.terminal_events[-1]
    assert terminal is not None and terminal.usage is not None
    assert terminal.usage.input_tokens == 303
    assert terminal.usage.output_tokens == 33


@pytest.mark.parametrize("failing", [False, True])
def test_concurrent_settle_and_sweep_observe_recovery_once(
    monkeypatch: pytest.MonkeyPatch, failing: bool
) -> None:
    """Serialized ledger retries cannot renew cache residency or duplicate a recovery failure."""
    accounting, ledger, clock, entry, payload = _retained_settlement(monkeypatch, failing=failing)
    original_key = native_recovery.session_cache_key
    paused, release = threading.Event(), threading.Event()
    finish = accounting._finish_attempt
    ledger_lock = threading.Lock()
    successful_writes: set[str] = set()
    calls: list[str] = []

    def observed_finish(
        *,
        attempt_id: str,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool = True,
        **metadata: object,
    ) -> None:
        """Observe which caller actually delivers the retained terminal write."""
        with ledger_lock:
            calls.append(threading.current_thread().name)
            if attempt_id not in successful_writes:
                finish(
                    attempt_id=attempt_id,
                    terminal_event=terminal_event,
                    failure=failure,
                    finalize_request=finalize_request,
                    **metadata,
                )
                successful_writes.add(attempt_id)

    monkeypatch.setattr(accounting, "_finish_attempt", observed_finish)
    derived: list[str] = []
    errors: list[BaseException] = []

    def gated_key(current: InflightRequest) -> SessionCacheKey | None:
        """Pause one observer without blocking a ledger write on another thread."""
        derived.append(threading.current_thread().name)
        if threading.current_thread().name == "direct-retry":
            paused.set()
            assert release.wait(5)
        return original_key(current)

    def retry() -> None:
        """Retry the original terminal payload through the direct accounting path."""
        try:
            accounting.settle(json.dumps(payload))
        except BaseException as error:  # noqa: BLE001 - propagate thread failures to the test.
            errors.append(error)

    def sweep() -> None:
        """Race the retained terminal write through the actual sweep path."""
        try:
            accounting.sweep_expired()
        except BaseException as error:  # noqa: BLE001 - propagate thread failures to the test.
            errors.append(error)

    monkeypatch.setattr(native_recovery, "session_cache_key", gated_key)
    direct = threading.Thread(target=retry, name="direct-retry")
    swept = threading.Thread(target=sweep, name="swept-retry")
    direct.start()
    try:
        assert paused.wait(5)
        swept.start()
        swept.join(5)
        assert not swept.is_alive()
        clock.now = 1010
    finally:
        release.set()
        direct.join(5)
        if swept.ident is not None:
            swept.join(5)
    assert not direct.is_alive() and not swept.is_alive() and not errors
    assert len(derived) == 1
    assert accounting.entry(entry.authorization.request_id) is None
    assert calls == ["direct-retry"]
    assert successful_writes == {str(payload["attempt_id"])}
    assert len(ledger.finished) == 1
    assert len(ledger.terminal_events) == 2  # Initial failed delivery and one durable terminal.
    key = original_key(entry)
    assert key is not None
    history = accounting.recovery._sessions[key]
    primary = entry.route.deployment.deployment_id
    if failing:
        departure = history.departures[primary]
        assert (departure.failed_at, departure.retry_at) == (1000, 1005)
    else:
        assert history.evidence[primary].expires_at == history.retained_until == 1100


def test_delayed_first_sweep_does_not_renew_expired_cache_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write received at 1000 cannot create fresh TTL100 warmth when retried at 1150."""
    accounting, ledger, clock, entry, _payload = _retained_settlement(monkeypatch)
    clock.now = 1150
    accounting.sweep_expired()
    key = session_cache_key(entry)
    assert key is not None
    deployment = entry.route.deployment
    scope = entry.recovery_bindings[deployment.deployment_id].scope
    decision = accounting.recovery.choose(
        key, ((deployment.deployment_id, scope),), eligible=eligible, snapshot=None
    )
    assert len(ledger.finished) == 1
    assert decision.deployment_id is None and decision.warm_remaining_seconds == 0


def test_recovery_shutdown_retains_transport_ownership_until_blocking_write_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A host cannot close the durable client while recovery still owns a write."""
    from exp.runtime.gateway import native_accounting

    entered, release = threading.Event(), threading.Event()
    ledger = _RecordingLedger()
    original_recover = native_accounting.recover_expired

    def recover(accounting: NativeAttemptAccounting) -> None:
        # Other tests may still own sweepers. Their callback cannot satisfy
        # this instance's synchronization or inherit its blocking transport.
        if accounting._write_ledger is not ledger:
            original_recover(accounting)
            return
        entered.set()
        assert release.wait(5)

    monkeypatch.setattr(native_accounting, "_SWEEP_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(native_accounting, "recover_expired", recover)
    accounting = NativeAttemptAccounting(ledger)
    try:
        assert entered.wait(5)
        assert not accounting.close(0)
        release.set()
        assert accounting.close(5)
        assert accounting.close(0)
    finally:
        release.set()
        accounting.close(5)


def test_idle_recovery_shutdown_flushes_retained_request_meter() -> None:
    """Close wakes an idle sweep and cannot discard a known failed-write meter."""
    ledger = _RecordingLedger()
    accounting = NativeAttemptAccounting(ledger)
    failure = GatewayFailure(failure_class=GatewayFailureClass.CANCELLED, safe_message="cancelled")
    ledger.fail_request_finishes = 1
    with pytest.raises(RuntimeError):
        accounting.request_settlements.finish(
            _authorization(_DIGEST), failure, certify_no_effects=False, web_search_requests=1
        )
    assert not accounting.accounting_healthy
    assert accounting.close(5)
    assert ledger.request_search_meters == [1]
    assert accounting.accounting_healthy


def test_observed_meter_owns_abandonment_before_waiting_for_execution_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cleanup winning the gate after observation cannot replace the exact meter."""
    accounting, ledger, entry = _registry()
    attempt_id = str(_start(accounting, ordinal=0)["attempt_id"])
    gate = entry.execution_lock
    cleanups: list[object] = []

    class InterceptGate:
        """Run competing cleanup exactly before the observed callback takes its gate."""

        def __enter__(self) -> None:
            accounting.require_clear("organization-one")
            assert accounting.accounting_healthy
            cleanups.append(
                json.loads(accounting.abandon(json.dumps({"request_id": "request-one"})))
            )
            gate.acquire()

        def __exit__(self, *_exception: object) -> None:
            gate.release()

        def acquire(self, *, blocking: bool) -> bool:
            return gate.acquire(blocking=blocking)

        def release(self) -> None:
            gate.release()

    monkeypatch.setattr(entry, "execution_lock", InterceptGate())
    accounting.settle(
        json.dumps(
            {
                "request_id": entry.authorization.request_id,
                "attempt_id": attempt_id,
                "outcome": "completed",
                "usage": {"input_tokens": 123, "output_tokens": 12},
                "finalize": True,
                "opened": True,
            }
        )
    )
    assert cleanups == [{"terminalized": False}]
    assert len(ledger.finished) == 1
    terminal = ledger.terminal_events[-1]
    assert terminal is not None and terminal.kind is GatewayEventKind.COMPLETED
    assert terminal.usage is not None
    assert (terminal.usage.input_tokens, terminal.usage.output_tokens) == (123, 12)
    assert accounting.close(5)


def test_shutdown_waits_for_an_admitted_attempt_before_its_terminal_callback() -> None:
    """A dropped data-plane task keeps recovery ownership until deadline abandonment."""
    accounting, ledger, entry = _registry()
    _start(accounting, ordinal=0)
    try:
        assert not accounting.close(0.01)
        assert not ledger.finished
        entry.deadline_monotonic = time.monotonic() - 10
        assert accounting.close(5)
        assert accounting.entry(entry.authorization.request_id) is None
        assert len(ledger.finished) == 1
        terminal = ledger.terminal_events[-1]
        assert terminal is not None and terminal.kind is GatewayEventKind.FAILED
        assert terminal.usage is None
    finally:
        entry.deadline_monotonic = time.monotonic() - 10
        accounting.close(5)


@pytest.mark.parametrize("request_only", [False, True])
def test_shutdown_keeps_recovery_alive_for_an_in_progress_terminal_write(
    monkeypatch: pytest.MonkeyPatch, request_only: bool
) -> None:
    """A first commit failing after close starts still has an owner to retry its meter."""
    from unittest.mock import DEFAULT, Mock

    # A request-only writer owns no data-plane entry waiting for a separate terminal callback.
    accounting, ledger, entry = _registry(register=not request_only)
    attempt_id = "" if request_only else str(_start(accounting, ordinal=0)["attempt_id"])
    entered, release = threading.Event(), threading.Event()
    failure = GatewayFailure(failure_class=GatewayFailureClass.CANCELLED, safe_message="cancelled")

    def delayed_first_write(*_args: object, **_kwargs: object) -> object:
        """Fail only the first commit, after shutdown has attempted a bounded join."""
        if not entered.is_set():
            entered.set()
            assert release.wait(5)
            raise RuntimeError("write failed after close began")
        return DEFAULT

    if request_only:
        monkeypatch.setattr(
            ledger,
            "finish_request",
            Mock(wraps=ledger.finish_request, side_effect=delayed_first_write),
        )
    else:
        monkeypatch.setattr(
            accounting,
            "_finish_attempt",
            Mock(wraps=ledger.finish_attempt, side_effect=delayed_first_write),
        )

    def finish() -> None:
        """Deliver one terminal callback and allow its failure to transfer to recovery."""
        with pytest.raises((RuntimeError, NativeBridgeError)):
            if request_only:
                accounting.request_settlements.finish(
                    entry.authorization, failure, web_search_requests=1
                )
            else:
                accounting.settle(
                    json.dumps(
                        {
                            "request_id": entry.authorization.request_id,
                            "attempt_id": attempt_id,
                            "outcome": "completed",
                            "usage": {"input_tokens": 123, "output_tokens": 12},
                            "finalize": True,
                            "opened": True,
                        }
                    )
                )

    writer = threading.Thread(target=finish)
    writer.start()
    try:
        assert entered.wait(5)
        assert accounting.accounting_healthy
        accounting.require_clear("organization-one")
        if not request_only:
            entry.deadline_monotonic = time.monotonic() - 10
            assert json.loads(
                accounting.abandon(json.dumps({"request_id": entry.authorization.request_id}))
            ) == {"terminalized": False}
        assert not accounting.close(0.01)
    finally:
        release.set()
        writer.join(5)
    assert accounting.close(5)
    assert ledger.request_search_meters == ([1] if request_only else [])
    assert len(ledger.finished) == (0 if request_only else 1)
    if not request_only:
        terminal = ledger.terminal_events[-1]
        assert terminal is not None and terminal.kind is GatewayEventKind.COMPLETED
        assert terminal.usage is not None
        assert (terminal.usage.input_tokens, terminal.usage.output_tokens) == (123, 12)


@pytest.mark.parametrize("fail_observed_write", [False, True])
def test_meter_arriving_during_abandonment_stays_owned_until_exact_ack(
    monkeypatch: pytest.MonkeyPatch, fail_observed_write: bool
) -> None:
    """An unknown write already in flight cannot erase a newly retained exact meter."""
    from unittest.mock import DEFAULT, Mock

    monkeypatch.setattr(NativeAttemptAccounting, "_sweep_loop", lambda self: None)
    accounting, ledger, entry = _registry()
    attempt_id = str(_start(accounting, ordinal=0)["attempt_id"])
    abandoned_write, release, observed_waiting = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    gate = entry.execution_lock

    class ObservedGate:
        """Signal after the observed callback retains its meter but before it gets the gate."""

        def __enter__(self) -> None:
            observed_waiting.set()
            gate.acquire()

        def __exit__(self, *_exception: object) -> None:
            gate.release()

        def acquire(self, *, blocking: bool) -> bool:
            return gate.acquire(blocking=blocking)

        def release(self) -> None:
            gate.release()

    fail_next_observed = fail_observed_write

    def delayed_abandonment(**fields: object) -> object:
        """Pause the unknown write, then optionally reject the first exact-meter delivery."""
        nonlocal fail_next_observed
        terminal = fields["terminal_event"]
        assert isinstance(terminal, GatewayEvent)
        if terminal.kind is GatewayEventKind.FAILED:
            abandoned_write.set()
            assert release.wait(5)
        elif fail_next_observed:
            fail_next_observed = False
            raise RuntimeError("exact write temporarily unavailable")
        return DEFAULT

    monkeypatch.setattr(entry, "execution_lock", ObservedGate())
    finish = Mock(wraps=ledger.finish_attempt, side_effect=delayed_abandonment)
    monkeypatch.setattr(accounting, "_finish_attempt", finish)
    payload = {
        "request_id": entry.authorization.request_id,
        "attempt_id": attempt_id,
        "outcome": "completed",
        "usage": {"input_tokens": 123, "output_tokens": 12},
        "finalize": True,
        "opened": True,
    }
    abandonment: list[object] = []
    failures: list[BaseException] = []

    def abandon() -> None:
        """Begin conservative cleanup before the observed callback arrives."""
        try:
            abandonment.append(
                json.loads(accounting.abandon(json.dumps({"request_id": "request-one"})))
            )
        except BaseException as error:  # noqa: BLE001 - propagate worker failures to the test.
            failures.append(error)

    def settle() -> None:
        """Deliver exact usage while the abandonment writer holds the execution gate."""
        try:
            accounting.settle(json.dumps(payload))
        except BaseException as error:  # noqa: BLE001 - propagate worker failures to the test.
            failures.append(error)

    cleanup = threading.Thread(target=abandon)
    observed = threading.Thread(target=settle)
    cleanup.start()
    try:
        assert abandoned_write.wait(5)
        observed.start()
        assert observed_waiting.wait(5)
        assert entry.pending_settlement == payload
    finally:
        release.set()
        cleanup.join(5)
        if observed.ident is not None:
            observed.join(5)
    assert not cleanup.is_alive() and not observed.is_alive()
    assert abandonment == [{"terminalized": False}]
    if fail_observed_write:
        assert len(failures) == 1 and isinstance(failures[0], NativeBridgeError)
        assert accounting.entry("request-one") is entry
        assert entry.pending_settlement == payload
        assert not accounting.close(0.01)
        first_observed = finish.call_args.kwargs
        accounting.sweep_expired()
        assert finish.call_args.kwargs == first_observed
    else:
        assert not failures
    assert finish.call_count == (3 if fail_observed_write else 2)
    assert accounting.entry("request-one") is None
    assert accounting.close(5)
    assert len(ledger.finished) == 2
    unknown, exact = ledger.terminal_events
    assert unknown is not None and unknown.kind is GatewayEventKind.FAILED
    assert unknown.usage is None
    assert exact is not None and exact.kind is GatewayEventKind.COMPLETED
    assert exact.usage is not None
    assert (exact.usage.input_tokens, exact.usage.output_tokens) == (123, 12)


def test_a_quote_prices_exactly_what_the_later_settlement_writes() -> None:
    """The host prices the normalized terminal the settlement then writes; nothing is retained."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    payload: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": started["attempt_id"],
        "outcome": "failed",
        "usage": {"input_tokens": 7, "output_tokens": 3},
        "failure": {"failure_class": "cancelled", "safe_message": "caller disconnected"},
        "finalize": True,
        "opened": True,
        "dispatched": True,
        "usage_incomplete_due_to_disconnect": True,
    }
    encoded = json.dumps(payload)
    assert registry.price(encoded) == "{}"
    assert ledger.finished == []
    # Priced means owned by recovery: the sweep replays it, never abandons it.
    assert entry.pending_settlement == payload
    assert registry.accounting_healthy
    assert registry.entry(entry.authorization.request_id) is entry
    registry.settle(encoded)
    assert len(ledger.priced) == 1
    priced = ledger.priced[0]
    assert priced["attempt_id"] == started["attempt_id"]
    assert priced["terminal_event"] == ledger.terminal_events[-1]
    assert priced["finalize_request"] is True
    assert ledger.finished[-1]["finalize"] is True
    assert registry.entry(entry.authorization.request_id) is None


def test_the_provider_reported_cost_reaches_the_price_and_settle_callbacks() -> None:
    """OpenRouter's reported charge rides the usage both host callbacks receive, unchanged."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    payload: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": started["attempt_id"],
        "outcome": "completed",
        "usage": {
            "input_tokens": 14,
            "output_tokens": 543,
            "provider_reported_cost_nano_usd": 1_600_000,
        },
        "upstream_provider": "Fireworks",
        "finalize": True,
        "opened": True,
    }
    encoded = json.dumps(payload)
    assert registry.price(encoded) == "{}"
    registry.settle(encoded)
    priced = ledger.priced[0]["terminal_event"]
    assert isinstance(priced, GatewayEvent) and priced.usage is not None
    assert priced.usage.provider_reported_cost_nano_usd == 1_600_000
    settled = ledger.terminal_events[-1]
    assert settled is not None and settled.usage is not None
    assert settled.usage.provider_reported_cost_nano_usd == 1_600_000
    assert ledger.upstream_providers[-1] == "Fireworks"


class _ExtendingLedger(_RecordingLedger):
    """Recording ledger that also hands the data plane response extensions."""

    def __init__(self, *, fail: bool = False) -> None:
        """Start with no extensions taken; ``fail`` makes every take raise."""
        super().__init__()
        self.fail = fail
        self.taken: list[str] = []

    def take_response_extensions(self, request_id: str) -> GatewayResponseExtensions | None:
        """Return one fixed extension per request, once."""
        if self.fail:
            raise RuntimeError("scripted extension failure")
        if request_id in self.taken:
            return None
        self.taken.append(request_id)
        return GatewayResponseExtensions(
            usage={"cost": 0.0016, "is_byok": False},
            body={"provider": "example"},
            headers=(("x-example-notice", "settled"),),
        )


def _extending_registry(
    ledger: _ExtendingLedger,
) -> tuple[NativeAttemptAccounting, InflightRequest]:
    """Compose a registry over ``ledger`` with the shared two-deployment route."""
    _, _, entry = _registry(register=False)
    registry = NativeAttemptAccounting(ledger)  # type: ignore[arg-type]
    registry.register(entry)
    return registry, entry


def _completed(entry: InflightRequest, attempt_id: object, *, finalize: bool) -> str:
    """Encode one completed settlement for ``entry``'s active attempt."""
    return json.dumps(
        {
            "request_id": entry.authorization.request_id,
            "attempt_id": attempt_id,
            "outcome": "completed",
            "usage": {"input_tokens": 5, "output_tokens": 2},
            "tool_names": [],
            "failure": None,
            "finalize": finalize,
            "opened": True,
        }
    )


def test_a_quote_reply_carries_the_hosts_response_extensions_once() -> None:
    """The priced reply hands the extension over; the later settle reply is plain."""
    ledger = _ExtendingLedger()
    registry, entry = _extending_registry(ledger)
    started = _start(registry, ordinal=0)
    encoded = _completed(entry, started["attempt_id"], finalize=True)
    reply = json.loads(registry.price(encoded))
    assert reply == {
        "response_extensions": {
            "usage": {"cost": 0.0016, "is_byok": False},
            "body": {"provider": "example"},
            "headers": [["x-example-notice", "settled"]],
        }
    }
    assert registry.settle(encoded) == "{}"
    assert ledger.taken == [entry.authorization.request_id]


def test_a_finalizing_settle_reply_carries_extensions_and_a_continuing_one_does_not() -> None:
    """Only the write that finalizes the request answers with the host's members."""
    ledger = _ExtendingLedger()
    registry, entry = _extending_registry(ledger)
    first = _start(registry, ordinal=0)
    assert registry.settle(_completed(entry, first["attempt_id"], finalize=False)) == "{}"
    second = _start(registry, ordinal=1, current_depth=0)
    reply = json.loads(registry.settle(_completed(entry, second["attempt_id"], finalize=True)))
    assert reply["response_extensions"]["usage"]["cost"] == 0.0016
    assert len(ledger.finished) == 2


def test_the_recovery_sweep_leaves_a_quoted_settlements_extensions_for_the_quote_reply() -> None:
    """A sweep that commits a just-quoted settlement does not consume the quote's extensions."""
    ledger = _ExtendingLedger()
    registry, entry = _extending_registry(ledger)
    started = _start(registry, ordinal=0)
    data = json.loads(_completed(entry, started["attempt_id"], finalize=True))
    request_id = entry.authorization.request_id
    entry.pending_settlement = data
    assert settle_swept(registry, request_id, entry, data)
    assert ledger.taken == []
    assert len(ledger.finished) == 1
    reply = json.loads(settlement_reply(ledger, data))
    assert reply["response_extensions"]["usage"]["cost"] == 0.0016


def test_a_settle_the_recovery_sweep_already_committed_still_replies_with_extensions() -> None:
    """When the sweep wins the gate first, the data plane's settle reply keeps the members."""
    ledger = _ExtendingLedger()
    registry, entry = _extending_registry(ledger)
    started = _start(registry, ordinal=0)
    encoded = _completed(entry, started["attempt_id"], finalize=True)
    data = json.loads(encoded)
    entry.pending_settlement = data
    assert settle_swept(registry, entry.authorization.request_id, entry, data)
    reply = json.loads(registry.settle(encoded))
    assert reply["response_extensions"]["usage"]["cost"] == 0.0016
    assert len(ledger.finished) == 1


def test_a_failing_extension_source_never_changes_the_settlement() -> None:
    """An extension failure answers the plain reply; the write already landed."""
    ledger = _ExtendingLedger(fail=True)
    registry, entry = _extending_registry(ledger)
    started = _start(registry, ordinal=0)
    assert registry.settle(_completed(entry, started["attempt_id"], finalize=True)) == "{}"
    assert len(ledger.finished) == 1
    assert registry.entry(entry.authorization.request_id) is None


def test_a_failed_quote_retains_nothing_and_the_settlement_still_lands() -> None:
    """A quote failure is the data plane's cue to settle first; it leaves no recovery state."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    encoded = json.dumps(
        {
            "request_id": entry.authorization.request_id,
            "attempt_id": started["attempt_id"],
            "outcome": "completed",
            "usage": {"input_tokens": 11, "output_tokens": 2},
            "tool_names": [],
            "failure": None,
            "finalize": True,
            "opened": True,
        }
    )
    ledger.fail_prices = 1
    with pytest.raises(NativeBridgeError):
        registry.price(encoded)
    assert entry.pending_settlement is None
    assert registry.accounting_healthy
    registry.settle(encoded)
    assert len(ledger.finished) == 1


def test_an_expired_priced_settlement_is_replayed_not_abandoned() -> None:
    """A stream still flushing its priced terminal past its deadline settles as priced."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    payload: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": started["attempt_id"],
        "outcome": "completed",
        "usage": {"input_tokens": 9, "output_tokens": 4},
        "tool_names": [],
        "failure": None,
        "finalize": True,
        "opened": True,
    }
    registry.price(json.dumps(payload))
    entry.deadline_monotonic = time.monotonic() - 60
    registry.sweep_expired()
    assert registry.entry(entry.authorization.request_id) is None
    assert ledger.finished == [
        {"attempt_id": started["attempt_id"], "failure_class": None, "finalize": True}
    ]
    assert ledger.priced[0]["terminal_event"] == ledger.terminal_events[-1]
    # The data plane's own delivery afterwards is a no-op, not a second write.
    assert registry.settle(json.dumps(payload)) == "{}"
    assert len(ledger.finished) == 1


class TestStrictLaneShare:
    """Strict per-organization lane share end to end through ``overflow_target`` (lane_share)."""

    @staticmethod
    def _flood_then_neighbor(
        strict: bool, *, priority_admission: int, dispatch: GatewayRungDispatchPolicy | None
    ) -> tuple[NativeAttemptAccounting, _RecordingLedger, JsonObject, JsonObject]:
        """Org A fills a bound of four alone, free org B arrives, then A sends one more.

        Returns:
            The accounting, its ledger, B's start answer, and A's fifth start answer.
        """
        ledger = _RecordingLedger()
        registry = NativeAttemptAccounting(
            ledger, default_lane_bound=4 if dispatch is None else None, strict_lane_share=strict
        )
        only = (_deployment("deployment-a", connection_sha256="b" * 64, dispatch=dispatch),)
        for index in range(5):
            _admit(
                registry,
                only,
                request_id=f"flood-{index}",
                organization_id="organization-flood",
                priority_admission=priority_admission,
            )
        _admit(registry, only, request_id="neighbor", organization_id="organization-neighbor")
        for index in range(4):
            assert _start(registry, ordinal=0, request_id=f"flood-{index}")["route_depth"] == 0
        neighbor = _start(registry, ordinal=0, request_id="neighbor")
        flood = _start(registry, ordinal=0, request_id="flood-4")
        return registry, ledger, neighbor, flood

    @pytest.mark.parametrize("strict", [False, True])
    def test_priority_over_share_flood_is_refused_and_the_neighbor_served(
        self, strict: bool
    ) -> None:
        """Default bound: off refuses the free neighbor and overflows the Pro flooder."""
        registry, ledger, neighbor, flood = self._flood_then_neighbor(
            strict, priority_admission=2, dispatch=None
        )
        if not strict:
            assert neighbor["exhausted"] is True
            assert cast("JsonObject", neighbor["failure"])["failure_class"] == "throttled"
            assert flood["route_depth"] == 0
            assert ledger.started[-1]["dispatch_reason"] == "saturated_overflow"
            assert registry.loads.share_counters() == []
            return
        # Borrow-back serves the neighbor past the full bound, and the over-share
        # Pro flooder gets the retryable lane_saturated 429, not an overflow.
        assert neighbor["route_depth"] == 0
        assert ledger.started[-1]["dispatch_reason"] != "saturated_overflow"
        assert flood["exhausted"] is True
        failure = cast("JsonObject", flood["failure"])
        assert failure["failure_class"] == "throttled"
        assert failure["retry_after_seconds"] == 5
        assert len(ledger.started) == 5
        assert registry.rung_admission_counters()[1:] == (0, 1)
        counts = {c.organization_id: c for c in registry.loads.share_counters()}
        assert counts["organization-flood"].share_refusals == 1
        assert counts["organization-neighbor"].share_borrows == 1

    @pytest.mark.parametrize("strict", [False, True])
    def test_free_over_share_flood_on_an_overflow_bound_is_refused(self, strict: bool) -> None:
        """An authored overflow bound: off force-admits the free flooder, on refuses it."""
        _registry, ledger, neighbor, flood = self._flood_then_neighbor(
            strict,
            priority_admission=0,
            dispatch=GatewayRungDispatchPolicy(concurrency_bound=4),
        )
        assert neighbor["route_depth"] == 0
        if not strict:
            assert ledger.started[4]["dispatch_reason"] == "saturated_overflow"
            assert flood["route_depth"] == 0
            assert ledger.started[-1]["dispatch_reason"] == "saturated_overflow"
            return
        assert ledger.started[4]["dispatch_reason"] != "saturated_overflow"
        assert flood["exhausted"] is True
        assert cast("JsonObject", flood["failure"])["failure_class"] == "throttled"
        assert len(ledger.started) == 5
