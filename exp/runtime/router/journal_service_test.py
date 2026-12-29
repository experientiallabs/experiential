"""Tests for idempotent completion, selection and recovery across router services."""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
from datetime import timedelta
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path
from typing import cast

import pytest

from exp.common.core.artifacts import (
    FailureCode,
)
from exp.common.models import (
    BillingSource,
    ModelRequest,
    Usage,
)
from exp.common.project import ProjectPaths
from exp.runtime.router.economics import (
    RoutedProviderComponent,
    RoutedSpendDisposition,
)
from exp.runtime.router.journal import RuntimeInteractionJournal
from exp.runtime.router.journal_events import (
    RuntimeAcceptedEvent,
    RuntimeAttemptFailedEvent,
    RuntimeIdempotencyConflictError,
    RuntimeInteractionFailedError,
    RuntimeInteractionInProgressError,
    _interaction_identity,
)
from exp.runtime.router.journal_service import JournaledRouterRuntime
from exp.runtime.router.journal_test import (
    _TIME,
    _accept,
    _FakeRuntime,
    _request,
    _reserve_candidate,
    _response,
    _service,
)
from exp.runtime.router.runtime import (
    RoutedModelResponse,
    RouterModelCapabilityError,
    RouterRuntime,
)


def _find_colliding_key(
    reference_key: str,
    reference_request: ModelRequest,
    candidate_request: ModelRequest,
) -> str:
    """Find a distinct key mapped to the same bounded selection-lock stripe.

    Args:
        reference_key: Key whose process-local lock stripe must be matched.
        reference_request: Request paired with the reference key.
        candidate_request: Request paired with generated candidate keys.

    Returns:
        Deterministic candidate key using the same selection-lock stripe.

    Raises:
        AssertionError: No collision is found within the bounded search.
    """
    reference_identity = _interaction_identity(
        "support-agent", reference_key, reference_request, None
    )
    reference_stripe = int(reference_identity.interaction_id.rsplit("-", maxsplit=1)[-1], 16) % 64
    for index in range(1_000):
        candidate = f"colliding-key-{index}"
        candidate_identity = _interaction_identity(
            "support-agent",
            candidate,
            candidate_request,
            None,
        )
        candidate_stripe = (
            int(candidate_identity.interaction_id.rsplit("-", maxsplit=1)[-1], 16) % 64
        )
        if candidate_stripe == reference_stripe:
            return candidate
    raise AssertionError("bounded key search did not find a selection-lock collision")


def test_completed_interaction_replays_after_restart_without_provider_or_selection(
    tmp_path: Path,
) -> None:
    """A completed key returns its canonical response without any new runtime work."""
    first_runtime = _FakeRuntime()
    first = _service(tmp_path / ".exp", first_runtime)
    raw_key = "sk-this-is-a-fake-key-material-123456789"
    initial = first.complete(_request(), idempotency_key=raw_key)

    restarted_runtime = _FakeRuntime()
    restarted = _service(tmp_path / ".exp", restarted_runtime)
    replayed = restarted.complete(_request(), idempotency_key=raw_key)

    assert replayed == initial
    assert first_runtime.select_calls == first_runtime.complete_calls == 1
    assert restarted_runtime.select_calls == restarted_runtime.complete_calls == 0
    payload = restarted.journal.path.read_text(encoding="utf-8")
    assert raw_key not in payload
    assert [event.event for event in restarted.journal.read_events()] == [
        "accepted",
        "completed",
    ]


def test_embedding_and_candidate_reservations_are_durable_before_provider_calls(
    tmp_path: Path,
) -> None:
    """Persist exact mixed-source reservations before either provider-backed operation."""
    root = tmp_path / ".exp"
    journal = RuntimeInteractionJournal(ProjectPaths(root=root, project_id="support-agent"))
    observed: list[tuple[RoutedProviderComponent, BillingSource, RoutedSpendDisposition]] = []

    def inspect_embedding_reservation() -> None:
        """Capture the checkpoint already durable when selection enters the embedder."""
        event = journal.read_spend_events()[-1]
        observed.append(
            (event.operation.component, event.operation.billing_source, event.operation.disposition)
        )

    def inspect_candidate_reservation() -> None:
        """Capture the checkpoint already durable when candidate dispatch begins."""
        event = journal.read_spend_events()[-1]
        observed.append(
            (event.operation.component, event.operation.billing_source, event.operation.disposition)
        )

    runtime = _FakeRuntime(
        selection_hook=inspect_embedding_reservation,
        completion_hook=inspect_candidate_reservation,
    )
    result = JournaledRouterRuntime(cast(RouterRuntime, runtime), journal).complete(
        _request(), idempotency_key="reservation-order-key"
    )

    assert observed == [
        (
            RoutedProviderComponent.ROUTER_EMBEDDING,
            BillingSource.HOST_MANAGED,
            RoutedSpendDisposition.RESERVED,
        ),
        (
            RoutedProviderComponent.SELECTED_CANDIDATE,
            BillingSource.CUSTOMER_MANAGED,
            RoutedSpendDisposition.RESERVED,
        ),
    ]
    assert result.economics.operation_count == 2
    assert tuple(item.billing_source for item in result.economics.by_billing_source) == (
        BillingSource.CUSTOMER_MANAGED,
        BillingSource.HOST_MANAGED,
    )
    durable_payload = journal.spend_path.read_text(encoding="utf-8")
    assert "reservation-order-key" not in durable_payload
    assert "candidate-a" not in durable_payload
    assert "host-model" not in durable_payload
    assert '"host_managed"' in durable_payload
    assert '"customer_managed"' in durable_payload


def test_stale_preselection_reservation_survives_new_process_replay(tmp_path: Path) -> None:
    """Count an abandoned embedding reservation as ambiguous before selecting again."""
    root = tmp_path / ".exp"
    journal = RuntimeInteractionJournal(ProjectPaths(root=root, project_id="support-agent"))
    request = _request()
    identity = _interaction_identity("support-agent", "embedding-crash-key", request, None)
    initial_runtime = _FakeRuntime()
    initial = journal.reserve_selection(
        identity,
        initial_runtime.embedding_reservation(request),
        now=_TIME,
        stale_after=timedelta(seconds=1),
    )
    assert initial.status == "dispatch"

    restarted_runtime = _FakeRuntime()
    restarted = JournaledRouterRuntime(
        cast(RouterRuntime, restarted_runtime),
        RuntimeInteractionJournal(ProjectPaths(root=root, project_id="support-agent")),
        clock=lambda: _TIME + timedelta(seconds=2),
        stale_after_seconds=1,
    )
    result = restarted.complete(request, idempotency_key="embedding-crash-key")

    assert restarted_runtime.select_calls == restarted_runtime.complete_calls == 1
    assert [item.disposition for item in result.economics.operations] == [
        RoutedSpendDisposition.RESERVED_AMBIGUOUS,
        RoutedSpendDisposition.LOCALLY_PRICED,
        RoutedSpendDisposition.OBSERVED,
    ]
    assert result.economics.operation_count == 3
    assert result.economics.router_embedding.economics.usage == Usage(
        input_tokens=10,
        output_tokens=0,
    )


def test_stale_candidate_reservation_survives_new_process_replay(tmp_path: Path) -> None:
    """Carry possible candidate spend through stale reclaim without re-embedding."""
    root = tmp_path / ".exp"
    journal = RuntimeInteractionJournal(ProjectPaths(root=root, project_id="support-agent"))
    request = _request()
    identity = _interaction_identity("support-agent", "candidate-crash-key", request, None)
    accepted_claim = _accept(journal, identity, now=_TIME)
    assert accepted_claim.accepted is not None
    _reserve_candidate(journal, accepted_claim.accepted, now=_TIME)

    restarted_runtime = _FakeRuntime()
    restarted = JournaledRouterRuntime(
        cast(RouterRuntime, restarted_runtime),
        RuntimeInteractionJournal(ProjectPaths(root=root, project_id="support-agent")),
        clock=lambda: _TIME + timedelta(seconds=2),
        stale_after_seconds=1,
    )
    result = restarted.complete(request, idempotency_key="candidate-crash-key")

    assert restarted_runtime.select_calls == 0
    assert restarted_runtime.complete_calls == 1
    assert [item.disposition for item in result.economics.operations] == [
        RoutedSpendDisposition.LOCALLY_PRICED,
        RoutedSpendDisposition.RESERVED_AMBIGUOUS,
        RoutedSpendDisposition.OBSERVED,
    ]
    assert result.economics.operation_count == 3
    assert result.economics.router_embedding.economics.usage == Usage(
        input_tokens=5,
        output_tokens=0,
    )


def test_candidate_predispatch_failure_is_durably_not_incurred(tmp_path: Path) -> None:
    """Expose permanent failure spend while proving candidate dispatch never occurred."""
    runtime = _FakeRuntime(
        candidate_reservation_error=RouterModelCapabilityError("unsupported candidate")
    )
    service = _service(tmp_path / ".exp", runtime)

    with pytest.raises(RuntimeInteractionFailedError) as initial:
        service.complete(_request(), idempotency_key="predispatch-failure-key")

    failed = cast(RuntimeAttemptFailedEvent, service.journal.read_events()[-1])
    with pytest.raises(RuntimeInteractionFailedError) as replayed:
        service.complete(_request(), idempotency_key="predispatch-failure-key")

    assert failed.failure.code == FailureCode.UNSUPPORTED
    assert initial.value.failure == replayed.value.failure == failed.failure
    assert initial.value.spend == replayed.value.spend == failed.spend
    assert not initial.value.retryable
    assert failed.spend.operation_count == 1
    assert [item.disposition for item in failed.spend.operations] == [
        RoutedSpendDisposition.LOCALLY_PRICED,
        RoutedSpendDisposition.DEFINITELY_NOT_INCURRED,
    ]
    assert runtime.complete_calls == 0
    assert runtime.select_calls == 1
    assert "candidate-a" not in failed.spend.model_dump_json()


def test_settled_selection_history_rejects_changed_identity_before_dispatch(
    tmp_path: Path,
) -> None:
    """Reject same-key request drift before a new reservation or selection provider call."""
    paths = ProjectPaths(root=tmp_path / ".exp", project_id="support-agent")
    journal = RuntimeInteractionJournal(paths)
    first_request = _request("Original")
    identity = _interaction_identity("support-agent", "settled-selection-key", first_request, None)
    runtime = _FakeRuntime()
    reservation = journal.reserve_selection(
        identity,
        runtime.embedding_reservation(first_request),
        now=_TIME,
        stale_after=timedelta(seconds=1),
    )
    assert reservation.reservation is not None
    journal.record_selection_failure(
        identity,
        reservation.reservation,
        failed_at=_TIME + timedelta(seconds=1),
    )
    restarted = JournaledRouterRuntime(
        cast(RouterRuntime, runtime),
        RuntimeInteractionJournal(paths),
        clock=lambda: _TIME + timedelta(seconds=2),
        stale_after_seconds=1,
    )

    with pytest.raises(RuntimeIdempotencyConflictError):
        restarted.complete(
            _request("Changed"),
            idempotency_key="settled-selection-key",
        )

    assert runtime.select_calls == runtime.complete_calls == 0
    assert len(restarted.journal.read_spend_events()) == 2


def test_concurrent_runtime_instances_select_and_dispatch_once(tmp_path: Path) -> None:
    """Serialize initial route selection across services sharing one project journal.

    Args:
        tmp_path: Pytest-owned local project root.
    """
    first_runtime = _FakeRuntime(selection_delay=0.05, delay=0.05)
    second_runtime = _FakeRuntime(selection_delay=0.05, delay=0.05)
    services = (
        _service(tmp_path / ".exp", first_runtime),
        _service(tmp_path / ".exp", second_runtime),
    )
    barrier = threading.Barrier(3)
    responses: list[RoutedModelResponse] = []
    errors: list[Exception] = []

    def complete(service: JournaledRouterRuntime) -> None:
        """Start together and capture one shared-key completion result.

        Args:
            service: Independently composed runtime over the shared journal.
        """
        try:
            barrier.wait()
            responses.append(service.complete(_request(), idempotency_key="shared-key"))
        except Exception as exc:  # noqa: BLE001 - capture thread failures for the main assertion
            errors.append(exc)

    threads = tuple(threading.Thread(target=complete, args=(service,)) for service in services)
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=2.0)

    assert all(not thread.is_alive() for thread in threads), "shared-key handshake deadlocked"
    assert errors == []
    assert len(responses) == 2 and responses[0] == responses[1]
    assert first_runtime.select_calls + second_runtime.select_calls == 1
    assert first_runtime.complete_calls + second_runtime.complete_calls == 1
    assert [event.event for event in services[0].journal.read_events()] == [
        "accepted",
        "completed",
    ]


def test_colliding_selection_stripe_allows_nested_independent_runtime(tmp_path: Path) -> None:
    """Allow same-thread selection reentry for an unrelated colliding interaction.

    Args:
        tmp_path: Pytest-owned local project root.
    """
    root = tmp_path / ".exp"
    outer_key = "outer-key"
    nested_key = _find_colliding_key(outer_key, _request(), _request("Nested"))
    nested_runtime = _FakeRuntime()
    nested_service = _service(root, nested_runtime)

    def complete_nested() -> None:
        """Complete one unrelated interaction through the second local service."""
        nested_service.complete(_request("Nested"), idempotency_key=nested_key)

    outer_runtime = _FakeRuntime(selection_hook=complete_nested)
    outer_service = _service(root, outer_runtime)
    errors: list[Exception] = []

    def complete_outer() -> None:
        """Capture a nested-selection failure without blocking the test process."""
        try:
            outer_service.complete(_request(), idempotency_key=outer_key)
        except Exception as exc:  # noqa: BLE001 - capture thread failures for the main assertion
            errors.append(exc)

    thread = threading.Thread(target=complete_outer, daemon=True)
    thread.start()
    thread.join(timeout=2.0)

    assert not thread.is_alive(), "colliding selection stripe deadlocked on same-thread reentry"
    assert errors == []
    assert outer_runtime.select_calls == outer_runtime.complete_calls == 1
    assert nested_runtime.select_calls == nested_runtime.complete_calls == 1


def test_colliding_selection_stripe_obeys_bounded_wait(tmp_path: Path) -> None:
    """Bound another thread's wait for a busy selection-lock stripe.

    Args:
        tmp_path: Pytest-owned local project root.
    """
    root = tmp_path / ".exp"
    held_key = "held-key"
    waiting_key = _find_colliding_key(held_key, _request("Held"), _request("Waiting"))
    selection_started = threading.Event()
    release_selection = threading.Event()

    def hold_selection() -> None:
        """Signal lock ownership and wait until the bounded-wait assertion finishes."""
        selection_started.set()
        assert release_selection.wait(timeout=2.0)

    held_runtime = _FakeRuntime(selection_hook=hold_selection)
    held_service = _service(root, held_runtime)
    waiting_service = _service(root, _FakeRuntime(), wait_timeout_seconds=0.05)
    errors: list[Exception] = []

    def complete_held() -> None:
        """Run the selector that temporarily owns the shared lock stripe."""
        try:
            held_service.complete(_request("Held"), idempotency_key=held_key)
        except Exception as exc:  # noqa: BLE001 - capture thread failures for the main assertion
            errors.append(exc)

    thread = threading.Thread(target=complete_held, daemon=True)
    thread.start()
    assert selection_started.wait(timeout=1.0)
    started_at = time.monotonic()
    with pytest.raises(RuntimeInteractionInProgressError, match="selecting"):
        waiting_service.complete(_request("Waiting"), idempotency_key=waiting_key)
    elapsed = time.monotonic() - started_at
    release_selection.set()
    thread.join(timeout=1.0)

    assert elapsed < 0.5
    assert not thread.is_alive()
    assert errors == []


def test_same_key_with_different_request_or_lineage_conflicts(tmp_path: Path) -> None:
    """One key cannot silently change its canonical request or conversation lineage."""
    service = _service(tmp_path / ".exp", _FakeRuntime())
    service.complete(_request(), idempotency_key="same-key", conversation_id="conversation-a")

    with pytest.raises(RuntimeIdempotencyConflictError):
        service.complete(
            _request("Different"),
            idempotency_key="same-key",
            conversation_id="conversation-a",
        )
    with pytest.raises(RuntimeIdempotencyConflictError):
        service.complete(
            _request(),
            idempotency_key="same-key",
            conversation_id="conversation-b",
        )


def test_provider_failure_has_no_target_and_retry_reuses_pinned_decision(tmp_path: Path) -> None:
    """Retryable failures are durable and never trigger a second routing selection."""
    runtime = _FakeRuntime(fail_once=True)
    service = _service(tmp_path / ".exp", runtime)

    with pytest.raises(RuntimeInteractionFailedError) as initial:
        service.complete(_request(), idempotency_key="retry-key")
    events = service.journal.read_events()
    assert [event.event for event in events] == ["accepted", "attempt_failed"]
    failed = cast(RuntimeAttemptFailedEvent, events[-1])
    assert failed.retryable
    assert initial.value.failure == failed.failure
    assert initial.value.spend == failed.spend
    assert initial.value.retryable
    assert failed.failure.message == "routed model provider attempt failed"
    assert "response" not in failed.model_dump(mode="json")
    assert "secret provider detail" not in service.journal.path.read_text(encoding="utf-8")
    assert failed.spend.operation_count == 2
    assert [item.disposition for item in failed.spend.operations] == [
        RoutedSpendDisposition.LOCALLY_PRICED,
        RoutedSpendDisposition.RESERVED_AMBIGUOUS,
    ]

    result = service.complete(_request(), idempotency_key="retry-key")
    retried = service.journal.read_events()
    assert result.response == _response()
    assert [event.event for event in retried] == [
        "accepted",
        "attempt_failed",
        "accepted",
        "completed",
    ]
    assert runtime.select_calls == 1
    assert result.economics.operation_count == 3
    assert [item.disposition for item in result.economics.operations] == [
        RoutedSpendDisposition.LOCALLY_PRICED,
        RoutedSpendDisposition.RESERVED_AMBIGUOUS,
        RoutedSpendDisposition.OBSERVED,
    ]
    assert tuple(item.billing_source for item in result.economics.by_billing_source) == (
        BillingSource.CUSTOMER_MANAGED,
        BillingSource.HOST_MANAGED,
    )
    assert (
        cast(RuntimeAcceptedEvent, retried[0]).acceptance.decision
        == cast(RuntimeAcceptedEvent, retried[2]).acceptance.decision
    )


def test_two_threads_with_one_key_dispatch_target_once(tmp_path: Path) -> None:
    """The journal serializes same-key threads while provider work runs outside the lock."""
    runtime = _FakeRuntime(delay=0.15)
    service = _service(tmp_path / ".exp", runtime)
    barrier = threading.Barrier(3)
    results: list[RoutedModelResponse] = []

    def call() -> None:
        """Submit an identical operation from each waiting thread."""
        barrier.wait()
        results.append(service.complete(_request(), idempotency_key="thread-key"))

    threads = (threading.Thread(target=call), threading.Thread(target=call))
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join()

    assert len(results) == 2
    assert results[0] == results[1]
    assert runtime.complete_calls == 1


def _process_call(root: str, counter: Synchronized) -> None:
    """Complete one shared-key request in a separate process."""
    runtime = _FakeRuntime(counter=counter, delay=0.2)
    _service(Path(root), runtime, wait_timeout_seconds=3.0).complete(
        _request(), idempotency_key="process-key"
    )


@pytest.mark.skipif(not hasattr(os, "fork"), reason="cross-process lock probe needs fork")
def test_two_processes_with_one_key_dispatch_target_once(tmp_path: Path) -> None:
    """Independent processes observe one accepted attempt and one completed response."""
    context = multiprocessing.get_context("fork")
    counter = context.Value("i", 0)
    root = tmp_path / ".exp"
    processes = (
        context.Process(target=_process_call, args=(str(root), counter)),
        context.Process(target=_process_call, args=(str(root), counter)),
    )
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=10)

    assert [process.exitcode for process in processes] == [0, 0]
    assert counter.value == 1


def test_live_attempt_wait_is_bounded_and_retryable(tmp_path: Path) -> None:
    """A live attempt produces a bounded retryable conflict instead of hanging."""
    journal = RuntimeInteractionJournal(
        ProjectPaths(root=tmp_path / ".exp", project_id="support-agent")
    )
    request = _request()
    identity = _interaction_identity("support-agent", "live-key", request, None)
    accepted_claim = _accept(journal, identity, now=_TIME)
    assert accepted_claim.accepted is not None
    _reserve_candidate(journal, accepted_claim.accepted, now=_TIME)
    service = JournaledRouterRuntime(
        cast(RouterRuntime, _FakeRuntime()),
        journal,
        clock=lambda: _TIME,
        wait_timeout_seconds=0,
        stale_after_seconds=3600,
    )

    with pytest.raises(RuntimeInteractionInProgressError) as caught:
        service.complete(request, idempotency_key="live-key")
    assert caught.value.retryable
