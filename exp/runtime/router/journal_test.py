"""Adversarial tests for the routed-interaction journal and idempotency service."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from exp.common.core.artifacts import (
    ArtifactInput,
    FailureAttribution,
    FailureCode,
    StructuredFailure,
    stable_id,
)
from exp.common.models import (
    AssistantAction,
    BillingSource,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelSnapshot,
    NumericMeasurement,
    OperationEconomics,
    RoutedCandidateSnapshot,
    ToolCall,
    Usage,
)
from exp.common.project import ProjectPaths
from exp.common.routing import RouterFeatureExtractor, RoutingDecision
from exp.runtime.router.economics import (
    RoutedProviderComponent,
    RoutedProviderOperation,
    RoutedSpendDisposition,
    routed_completion_economics,
)
from exp.runtime.router.journal import RuntimeInteractionJournal, RuntimeJournalError
from exp.runtime.router.journal_events import (
    JournalClaim,
    RuntimeAcceptance,
    RuntimeAcceptedEvent,
    RuntimeCompletedEvent,
    RuntimeIdempotencyConflictError,
    RuntimeInteractionIdentity,
    _completed_event,
    _interaction_identity,
)
from exp.runtime.router.journal_service import JournaledRouterRuntime
from exp.runtime.router.runtime import (
    BillingSourceEconomics,
    RoutedCompletionEconomics,
    RoutedModelResponse,
    RouterRuntime,
)

_DIGEST = "a" * 64
_TIME = datetime(2026, 8, 13, tzinfo=UTC)


def _snapshot() -> ModelSnapshot:
    """Create a frozen model identity for the journal fixture."""
    return ModelSnapshot(
        billing_source=BillingSource.CUSTOMER_MANAGED,
        provider="openai",
        model_id="gpt-test",
        capabilities_sha256=_DIGEST,
        connection_sha256="b" * 64,
    )


def _request(content: str = "Help me") -> ModelRequest:
    """Build a single-turn model request with controlled input text."""
    return ModelRequest(messages=(ModelMessage(role="user", content=content),))


def _response() -> ModelResponse:
    """Return a deterministic assistant completion for journal replay."""
    return ModelResponse(
        output=AssistantAction(content="Done"),
        model=_snapshot(),
        economics=OperationEconomics(),
    )


def _economics() -> RoutedCompletionEconomics:
    """Return deterministic alias-free economics for one fake routed response."""
    return routed_completion_economics(
        (
            _operation(
                ordinal=1,
                component=RoutedProviderComponent.ROUTER_EMBEDDING,
                source=BillingSource.HOST_MANAGED,
                disposition=RoutedSpendDisposition.LOCALLY_PRICED,
                input_tokens=5,
            ),
            _operation(
                ordinal=2,
                component=RoutedProviderComponent.SELECTED_CANDIDATE,
                source=BillingSource.CUSTOMER_MANAGED,
                disposition=RoutedSpendDisposition.OBSERVED,
                input_tokens=7,
            ),
        )
    )


def _operation(
    *,
    ordinal: int,
    component: RoutedProviderComponent,
    source: BillingSource,
    disposition: RoutedSpendDisposition,
    input_tokens: int,
) -> RoutedProviderOperation:
    """Build deterministic alias-free provider operation evidence for journal tests."""
    return RoutedProviderOperation(
        operation_id=f"routed-operation-{ordinal:020x}",
        operation_ordinal=ordinal,
        component=component,
        billing_source=source,
        disposition=disposition,
        operation_count=(0 if disposition == RoutedSpendDisposition.DEFINITELY_NOT_INCURRED else 1),
        economics=OperationEconomics(
            usage=Usage(input_tokens=input_tokens, output_tokens=0),
            cost_usd=NumericMeasurement(
                value=input_tokens / 1_000_000,
                provenance="estimated",
            ),
        ),
    )


def test_reloaded_claim_matches_request_after_raw_arguments_are_not_persisted(
    tmp_path: Path,
) -> None:
    """A reloaded retry compares durable semantics and retains fresh provider bytes.

    Args:
        tmp_path: Pytest-owned project root.
    """
    journal = RuntimeInteractionJournal(
        ProjectPaths(root=tmp_path / ".exp", project_id="support-agent")
    )
    request = ModelRequest(
        messages=(
            ModelMessage(role="user", content="Look up the ticket"),
            ModelMessage(
                role="assistant",
                assistant_action=AssistantAction(
                    tool_calls=(
                        ToolCall(
                            call_id="call-1",
                            name="lookup_ticket",
                            arguments={"priority": 1, "ticket_id": "42"},
                            raw_arguments='{ "ticket_id": "42", "priority": 1 }',
                        ),
                    )
                ),
            ),
        )
    )
    identity = _interaction_identity("support-agent", "raw-arguments-key", request, None)
    claim = _accept(journal, identity, now=_TIME)

    assert claim.status == "dispatch"
    assert claim.accepted is not None
    _reserve_candidate(journal, claim.accepted, now=_TIME)
    journal.record_failure(
        claim.accepted,
        StructuredFailure(
            code=FailureCode.TIMEOUT,
            message="provider timed out",
            retryable=True,
            attribution=FailureAttribution.MODEL,
        ),
        failed_at=_TIME + timedelta(seconds=1),
    )
    reloaded = RuntimeInteractionJournal(
        ProjectPaths(root=tmp_path / ".exp", project_id="support-agent")
    )
    retried = reloaded.claim(
        _interaction_identity("support-agent", "raw-arguments-key", request, None),
        now=_TIME + timedelta(seconds=2),
        stale_after=timedelta(seconds=30),
    )

    assert retried.status == "dispatch"
    assert retried.accepted is not None
    retried_call = retried.accepted.identity.request.messages[1].assistant_action
    assert retried_call is not None
    assert retried_call.tool_calls[0].raw_arguments == '{ "ticket_id": "42", "priority": 1 }'
    persisted = reloaded.read_events()
    persisted_action = (
        cast(RuntimeAcceptedEvent, persisted[-1]).identity.request.messages[1].assistant_action
    )
    assert persisted_action is not None
    assert persisted_action.tool_calls[0].raw_arguments is None
    _reserve_candidate(reloaded, retried.accepted, now=_TIME + timedelta(seconds=2))
    completed = reloaded.record_completed(
        retried.accepted,
        _response(),
        candidate_operation=_operation(
            ordinal=retried.accepted.spend.operation_count + 1,
            component=RoutedProviderComponent.SELECTED_CANDIDATE,
            source=BillingSource.CUSTOMER_MANAGED,
            disposition=RoutedSpendDisposition.OBSERVED,
            input_tokens=11,
        ),
        completed_at=_TIME + timedelta(seconds=3),
    )
    assert completed.event == "completed"
    with pytest.raises(RuntimeIdempotencyConflictError):
        reloaded.claim(
            _interaction_identity(
                "support-agent",
                "raw-arguments-key",
                request.model_copy(update={"maximum_output_tokens": 2}),
                None,
            ),
            now=_TIME + timedelta(seconds=4),
            stale_after=timedelta(seconds=30),
        )
    with pytest.raises(RuntimeIdempotencyConflictError):
        reloaded.claim(
            _interaction_identity(
                "support-agent",
                "raw-arguments-key",
                request,
                "different-caller-lineage",
            ),
            now=_TIME + timedelta(seconds=4),
            stale_after=timedelta(seconds=30),
        )


def _decision(lineage_id: str, request: ModelRequest | None = None) -> RoutingDecision:
    """Compute a routing decision bound to the supplied lineage."""
    episode_sha256 = hashlib.sha256(lineage_id.encode("utf-8"), usedforsecurity=False).hexdigest()
    feature = RouterFeatureExtractor().from_request(request or _request())
    material = {
        "policy_id": "router-policy-a",
        "policy_sha256": _DIGEST,
        "request_sha256": hashlib.sha256(
            feature.encode("utf-8"), usedforsecurity=False
        ).hexdigest(),
        "episode_id_sha256": episode_sha256,
        "selected_alias": "candidate-a",
        "baseline_alias": "candidate-a",
        "neighbor_count": 8,
        "paired_count": 8,
        "best_similarity": 1.0,
        "estimated_quality_difference": None,
        "uncertainty": None,
        "fallback_reason": None,
    }
    return RoutingDecision.model_validate(
        {"decision_id": stable_id("routing-decision", material), **material}
    )


def _acceptance(identity: RuntimeInteractionIdentity) -> RuntimeAcceptance:
    """Build deterministic mixed-source route pins for a journal interaction."""
    decision = _decision(identity.lineage_id, identity.request)
    return RuntimeAcceptance(
        decision=decision,
        selected_alias=decision.selected_alias,
        selected_model=_snapshot(),
        router_embedding_billing_source=BillingSource.HOST_MANAGED,
        policy_input=ArtifactInput(
            artifact_id=decision.policy_id,
            sha256=decision.policy_sha256,
        ),
    )


def _accept(
    journal: RuntimeInteractionJournal,
    identity: RuntimeInteractionIdentity,
    *,
    now: datetime,
) -> JournalClaim:
    """Reserve, settle, and durably accept one deterministic initial selection."""
    embedding = BillingSourceEconomics(
        billing_source=BillingSource.HOST_MANAGED,
        economics=_operation(
            ordinal=1,
            component=RoutedProviderComponent.ROUTER_EMBEDDING,
            source=BillingSource.HOST_MANAGED,
            disposition=RoutedSpendDisposition.LOCALLY_PRICED,
            input_tokens=5,
        ).economics,
    )
    reserved = journal.reserve_selection(
        identity,
        embedding,
        now=now,
        stale_after=timedelta(seconds=1),
    )
    assert reserved.reservation is not None
    return journal.record_acceptance(
        identity,
        _acceptance(identity),
        reserved.reservation,
        _operation(
            ordinal=1,
            component=RoutedProviderComponent.ROUTER_EMBEDDING,
            source=BillingSource.HOST_MANAGED,
            disposition=RoutedSpendDisposition.LOCALLY_PRICED,
            input_tokens=5,
        ),
        accepted_at=now,
    )


def _reserve_candidate(
    journal: RuntimeInteractionJournal,
    accepted: RuntimeAcceptedEvent,
    *,
    now: datetime,
) -> None:
    """Persist one deterministic candidate reservation for a low-level journal test."""
    claim = journal.reserve_candidate(
        accepted,
        BillingSourceEconomics(
            billing_source=BillingSource.CUSTOMER_MANAGED,
            economics=_operation(
                ordinal=accepted.spend.operation_count + 1,
                component=RoutedProviderComponent.SELECTED_CANDIDATE,
                source=BillingSource.CUSTOMER_MANAGED,
                disposition=RoutedSpendDisposition.RESERVED,
                input_tokens=11,
            ).economics,
        ),
        now=now,
    )
    assert claim.status == "dispatch"


class _FakeRuntime:
    """Small deterministic runtime with a shareable target-call counter."""

    def __init__(
        self,
        *,
        counter: Synchronized | None = None,
        delay: float = 0.0,
        selection_delay: float = 0.0,
        selection_hook: Callable[[], None] | None = None,
        completion_hook: Callable[[], None] | None = None,
        candidate_reservation_error: Exception | None = None,
        fail_once: bool = False,
    ) -> None:
        """Configure deterministic selection, completion, delay, and failure behavior.

        Args:
            counter: Optional process-shareable completion counter.
            delay: Seconds to pause each target completion.
            selection_delay: Seconds to pause each routing selection.
            selection_hook: Optional synchronous callback invoked during selection.
            completion_hook: Optional synchronous callback invoked at candidate dispatch.
            candidate_reservation_error: Optional provider-free predispatch validation failure.
            fail_once: Whether the first target completion raises a timeout.
        """
        self.policy = SimpleNamespace(
            candidates=(RoutedCandidateSnapshot(alias="candidate-a", model=_snapshot()),)
        )
        self.counter = counter
        self.delay = delay
        self.selection_delay = selection_delay
        self.selection_hook = selection_hook
        self.completion_hook = completion_hook
        self.candidate_reservation_error = candidate_reservation_error
        self.fail_once = fail_once
        self.select_calls = 0
        self.complete_calls = 0
        self.decisions: list[RoutingDecision] = []

    def embedding_reservation(self, request: ModelRequest) -> BillingSourceEconomics:
        """Return deterministic host-managed preselection economics."""
        del request
        return BillingSourceEconomics(
            billing_source=BillingSource.HOST_MANAGED,
            economics=_operation(
                ordinal=1,
                component=RoutedProviderComponent.ROUTER_EMBEDDING,
                source=BillingSource.HOST_MANAGED,
                disposition=RoutedSpendDisposition.LOCALLY_PRICED,
                input_tokens=5,
            ).economics,
        )

    def select(self, request: ModelRequest, *, episode_id: str | None = None) -> RoutingDecision:
        """Return a deterministic decision after the configured selection delay.

        Args:
            request: Canonical request accepted by the runtime seam.
            episode_id: Required journal-derived routing lineage.

        Returns:
            Deterministic routing decision for the requested lineage.
        """
        del request
        assert episode_id is not None
        self.select_calls += 1
        if self.selection_delay:
            time.sleep(self.selection_delay)
        if self.selection_hook is not None:
            self.selection_hook()
        decision = _decision(episode_id)
        self.decisions.append(decision)
        return decision

    def selection_operation(
        self,
        request: ModelRequest,
        *,
        episode_id: str,
        decision: RoutingDecision,
    ) -> RoutedProviderOperation:
        """Return deterministic successful embedding evidence for one selection."""
        del request, episode_id, decision
        return _operation(
            ordinal=1,
            component=RoutedProviderComponent.ROUTER_EMBEDDING,
            source=BillingSource.HOST_MANAGED,
            disposition=RoutedSpendDisposition.LOCALLY_PRICED,
            input_tokens=5,
        )

    def candidate_reservation(
        self,
        request: ModelRequest,
        *,
        episode_id: str,
        decision: RoutingDecision,
    ) -> BillingSourceEconomics:
        """Return deterministic customer-managed candidate reservation economics."""
        del request, episode_id, decision
        if self.candidate_reservation_error is not None:
            raise self.candidate_reservation_error
        return BillingSourceEconomics(
            billing_source=BillingSource.CUSTOMER_MANAGED,
            economics=_operation(
                ordinal=2,
                component=RoutedProviderComponent.SELECTED_CANDIDATE,
                source=BillingSource.CUSTOMER_MANAGED,
                disposition=RoutedSpendDisposition.RESERVED,
                input_tokens=11,
            ).economics,
        )

    def complete(
        self,
        request: ModelRequest,
        *,
        episode_id: str | None = None,
        decision: RoutingDecision | None = None,
        provider_idempotency_key: str | None = None,
    ) -> RoutedModelResponse:
        """Complete the already selected route while recording provider activity."""
        del request, episode_id
        assert decision is not None
        assert provider_idempotency_key is not None
        self.complete_calls += 1
        if self.completion_hook is not None:
            self.completion_hook()
        if self.counter is not None:
            with self.counter.get_lock():
                self.counter.value += 1
        if self.delay:
            time.sleep(self.delay)
        if self.fail_once:
            self.fail_once = False
            raise TimeoutError("secret provider detail")
        return RoutedModelResponse(
            decision=decision,
            response=_response(),
            economics=_economics(),
        )


def _service(
    root: Path,
    runtime: _FakeRuntime,
    *,
    wait_timeout_seconds: float = 2.0,
    stale_after_seconds: float = 30.0,
) -> JournaledRouterRuntime:
    """Wrap the simulated runtime in a project-scoped interaction journal."""
    journal = RuntimeInteractionJournal(ProjectPaths(root=root, project_id="support-agent"))
    return JournaledRouterRuntime(
        cast(RouterRuntime, runtime),
        journal,
        wait_timeout_seconds=wait_timeout_seconds,
        stale_after_seconds=stale_after_seconds,
    )


def test_stale_attempt_gets_failure_then_retry_with_original_route(tmp_path: Path) -> None:
    """A stale live attempt is closed explicitly before a pinned retry is dispatched."""
    journal = RuntimeInteractionJournal(
        ProjectPaths(root=tmp_path / ".exp", project_id="support-agent")
    )
    request = _request()
    identity = _interaction_identity("support-agent", "stale-key", request, None)
    first = _accept(journal, identity, now=_TIME)
    assert first.accepted is not None
    _reserve_candidate(journal, first.accepted, now=_TIME)
    retry = journal.claim(
        identity,
        now=_TIME + timedelta(seconds=2),
        stale_after=timedelta(seconds=1),
    )

    assert first.status == retry.status == "dispatch"
    assert retry.accepted is not None
    assert retry.accepted.attempt_ordinal == 2
    assert [event.event for event in journal.read_events()] == [
        "accepted",
        "attempt_failed",
        "accepted",
    ]


def test_original_provider_success_wins_after_concurrent_stale_takeover(tmp_path: Path) -> None:
    """A late original success commits once and prevents a replacement response."""
    journal = RuntimeInteractionJournal(
        ProjectPaths(root=tmp_path / ".exp", project_id="support-agent")
    )
    request = _request()
    identity = _interaction_identity("support-agent", "takeover-key", request, None)
    original = _accept(journal, identity, now=_TIME)
    assert original.accepted is not None
    _reserve_candidate(journal, original.accepted, now=_TIME)
    replacement = journal.claim(
        identity,
        now=_TIME + timedelta(seconds=2),
        stale_after=timedelta(seconds=1),
    )
    assert original.accepted is not None
    assert replacement.accepted is not None
    _reserve_candidate(
        journal,
        replacement.accepted,
        now=_TIME + timedelta(seconds=2),
    )

    winning = journal.record_completed(
        original.accepted,
        _response(),
        candidate_operation=_economics().operations[-1],
        completed_at=_TIME + timedelta(seconds=3),
    )
    replay = journal.claim(
        identity,
        now=_TIME + timedelta(seconds=4),
        stale_after=timedelta(seconds=1),
    )

    assert replay.status == "completed"
    assert replay.completed == winning
    assert isinstance(winning, RuntimeCompletedEvent)
    assert [item.disposition for item in winning.economics.operations] == [
        RoutedSpendDisposition.LOCALLY_PRICED,
        RoutedSpendDisposition.OBSERVED,
        RoutedSpendDisposition.RESERVED_AMBIGUOUS,
    ]
    assert winning.economics.operation_count == 3
    replacement_observed = journal.record_completed(
        replacement.accepted,
        _response().model_copy(update={"output": AssistantAction(content="replacement")}),
        candidate_operation=_economics().operations[-1],
        completed_at=_TIME + timedelta(seconds=5),
    )
    assert replacement_observed == winning
    assert [event.event for event in journal.read_events()] == [
        "accepted",
        "attempt_failed",
        "accepted",
        "completed",
    ]


def test_replacement_permanent_failure_wins_over_late_original_success(tmp_path: Path) -> None:
    """A replacement's permanent failure remains canonical after a late original success."""
    journal = RuntimeInteractionJournal(
        ProjectPaths(root=tmp_path / ".exp", project_id="support-agent")
    )
    request = _request()
    identity = _interaction_identity("support-agent", "permanent-key", request, None)
    original = _accept(journal, identity, now=_TIME)
    assert original.accepted is not None
    _reserve_candidate(journal, original.accepted, now=_TIME)
    replacement = journal.claim(
        identity,
        now=_TIME + timedelta(seconds=2),
        stale_after=timedelta(seconds=1),
    )
    assert original.accepted is not None
    assert replacement.accepted is not None
    _reserve_candidate(journal, replacement.accepted, now=_TIME + timedelta(seconds=2))
    permanent = StructuredFailure(
        code=FailureCode.PROVIDER,
        message="routed model provider attempt failed permanently",
        retryable=False,
        attribution=FailureAttribution.MODEL,
    )
    terminal = journal.record_failure(
        replacement.accepted,
        permanent,
        failed_at=_TIME + timedelta(seconds=3),
    )

    observed = journal.record_completed(
        original.accepted,
        _response(),
        candidate_operation=_economics().operations[-1],
        completed_at=_TIME + timedelta(seconds=4),
    )

    assert observed == terminal
    failed_claim = journal.claim(
        identity,
        now=_TIME + timedelta(seconds=5),
        stale_after=timedelta(seconds=1),
    )
    assert failed_claim.status == "failed"
    assert [event.event for event in journal.read_events()] == [
        "accepted",
        "attempt_failed",
        "accepted",
        "attempt_failed",
    ]

    corrupted_completion = _completed_event(
        original.accepted,
        _response(),
        routed_completion_economics(
            (*original.accepted.spend.operations, _economics().operations[-1])
        ),
        ordinal=5,
        completed_at=_TIME + timedelta(seconds=4),
    )
    journal._append_unlocked(corrupted_completion)
    with pytest.raises(RuntimeJournalError, match="permanent interaction failure"):
        journal.read_events()
