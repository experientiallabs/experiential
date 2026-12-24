"""Tests for candidate reservations and settlement attempt ordinals."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from exp.common.core.artifacts import (
    FailureAttribution,
    FailureCode,
    StructuredFailure,
    canonical_json_bytes,
)
from exp.common.models import (
    BillingSource,
    OperationEconomics,
)
from exp.common.project import ProjectPaths
from exp.runtime.router.economics import (
    RoutedProviderComponent,
    RoutedSpendDisposition,
    routed_spend_ledger,
)
from exp.runtime.router.journal import RuntimeInteractionJournal, RuntimeJournalError
from exp.runtime.router.journal_events import (
    RuntimeAttemptFailedEvent,
    RuntimeCompletedEvent,
    _failed_event,
    _interaction_identity,
)
from exp.runtime.router.journal_spend import direct_not_incurred_operation
from exp.runtime.router.journal_test import (
    _TIME,
    _accept,
    _economics,
    _request,
    _reserve_candidate,
    _response,
)
from exp.runtime.router.runtime import (
    BillingSourceEconomics,
)


def test_candidate_reservation_cannot_be_rewritten_as_not_incurred(tmp_path: Path) -> None:
    """Reject a recomputed main event that erases a durable candidate dispatch hazard."""
    journal = RuntimeInteractionJournal(
        ProjectPaths(root=tmp_path / ".exp", project_id="support-agent")
    )
    identity = _interaction_identity("support-agent", "reserved-candidate-key", _request(), None)
    claim = _accept(journal, identity, now=_TIME)
    assert claim.accepted is not None
    _reserve_candidate(journal, claim.accepted, now=_TIME)
    not_incurred = direct_not_incurred_operation(
        interaction_id=claim.accepted.interaction_id,
        operation_ordinal=2,
        component=RoutedProviderComponent.SELECTED_CANDIDATE,
        billing=BillingSourceEconomics(
            billing_source=BillingSource.CUSTOMER_MANAGED,
            economics=OperationEconomics(),
        ),
    )
    forged = _failed_event(
        claim.accepted,
        StructuredFailure(
            code=FailureCode.UNSUPPORTED,
            message="forged pre-dispatch failure",
            retryable=False,
            attribution=FailureAttribution.MODEL,
        ),
        spend=routed_spend_ledger((*claim.accepted.spend.operations, not_incurred)),
        ordinal=2,
        failed_at=_TIME + timedelta(seconds=1),
    )
    journal.path.write_bytes(
        canonical_json_bytes(claim.accepted) + b"\n" + canonical_json_bytes(forged) + b"\n"
    )

    with pytest.raises(RuntimeJournalError, match="not-incurred candidate"):
        journal.read_events()


@pytest.mark.parametrize("reopen", [False, True])
def test_retryable_candidate_predispatch_failure_advances_operation_ordinal(
    tmp_path: Path,
    *,
    reopen: bool,
) -> None:
    """Allocate retry spend after a proven non-dispatch in one or a restarted process."""
    paths = ProjectPaths(root=tmp_path / ".exp", project_id="support-agent")
    journal = RuntimeInteractionJournal(paths)
    identity = _interaction_identity("support-agent", "predispatch-retry-key", _request(), None)
    first = _accept(journal, identity, now=_TIME)
    assert first.accepted is not None
    failed = journal.record_failure(
        first.accepted,
        StructuredFailure(
            code=FailureCode.TIMEOUT,
            message="provider-free predispatch timeout",
            retryable=True,
            attribution=FailureAttribution.MODEL,
        ),
        failed_at=_TIME + timedelta(seconds=1),
    )
    assert isinstance(failed, RuntimeAttemptFailedEvent)
    if reopen:
        journal = RuntimeInteractionJournal(paths)
    retry = journal.claim(
        identity,
        now=_TIME + timedelta(seconds=2),
        stale_after=timedelta(seconds=1),
    )
    assert retry.accepted is not None
    reservation = journal.reserve_candidate(
        retry.accepted,
        BillingSourceEconomics(
            billing_source=BillingSource.CUSTOMER_MANAGED,
            economics=_economics().selected_candidate.economics,
        ),
        now=_TIME + timedelta(seconds=2),
    )
    assert reservation.reservation is not None
    assert reservation.reservation.operation.operation_ordinal == 3
    assert (
        reservation.reservation.operation.operation_id != failed.spend.operations[-1].operation_id
    )
    completed = journal.record_completed(
        retry.accepted,
        _response(),
        candidate_operation=_economics().operations[-1],
        completed_at=_TIME + timedelta(seconds=3),
    )
    assert isinstance(completed, RuntimeCompletedEvent)
    assert [item.disposition for item in completed.economics.operations] == [
        RoutedSpendDisposition.LOCALLY_PRICED,
        RoutedSpendDisposition.DEFINITELY_NOT_INCURRED,
        RoutedSpendDisposition.OBSERVED,
    ]
