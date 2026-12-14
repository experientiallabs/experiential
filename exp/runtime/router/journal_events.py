"""Immutable interaction identities, claim results and content-addressed journal events."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, TypeAdapter, model_validator

from exp.common.core.artifacts import (
    ArtifactInput,
    ContractModel,
    Sha256,
    StructuredFailure,
    sha256_json,
    stable_id,
)
from exp.common.models import BillingSource, ModelRequest, ModelResponse, ModelSnapshot
from exp.common.routing import RoutingDecision
from exp.runtime.router.economics import RoutedCompletionEconomics, RoutedSpendLedger
from exp.runtime.router.journal_spend import RuntimeSpendCheckpointEvent


class RuntimeIdempotencyConflictError(ValueError):
    """An idempotency key was reused for different request or lineage content."""


class RuntimeInteractionInProgressError(RuntimeError):
    """Another process still owns the live provider attempt for this interaction."""

    retryable = True


class RuntimeInteractionFailedError(RuntimeError):
    """A durable provider attempt ended without a completed response."""

    def __init__(self, failure: StructuredFailure, spend: RoutedSpendLedger) -> None:
        """Retain safe failure meaning and exact alias-free cumulative spend.

        Args:
            failure: Durable redacted provider failure.
            spend: Source-attributed cumulative accounting through the failed attempt.
        """
        super().__init__(failure.message)
        self.failure = failure
        self.spend = spend
        self.retryable = failure.retryable


class RuntimeInteractionIdentity(ContractModel):
    """Secret-free identity used to find and compare one logical interaction.

    Attributes:
        interaction_id: Content identity of the logical interaction.
        project_id: Project owning the stored state.
        idempotency_key_sha256: Digest of the caller key used to detect replays.
        request: Canonical input bound to this interaction.
        request_sha256: Digest of that canonical input.
        lineage_id: Identity shared by related interaction history.
    """

    interaction_id: str = Field(pattern=r"^interaction-[0-9a-f]{20}$")
    project_id: str = Field(pattern=r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$")
    idempotency_key_sha256: Sha256
    request: ModelRequest
    request_sha256: Sha256
    lineage_id: str = Field(pattern=r"^lineage-[0-9a-f]{20}$")

    @model_validator(mode="after")
    def _require_request_digest(self) -> RuntimeInteractionIdentity:
        """Recompute the request digest before accepting the stored interaction identity."""
        if self.request_sha256 != sha256_json(self.request):
            raise ValueError("interaction request digest differs from canonical request")
        return self


class RuntimeAcceptance(ContractModel):
    """Immutable route pins proposed before the first target dispatch.

    Attributes:
        decision: Frozen model selection for this request.
        selected_alias: Alias selected for the current interaction. Minimum length 1, maximum
            length 128.
        selected_model: Snapshot of the chosen provider model.
        router_embedding_billing_source: Billing source for the routing embedding.
        policy_input: Pinned reference to the selection policy.
    """

    decision: RoutingDecision
    selected_alias: str = Field(min_length=1, max_length=128)
    selected_model: ModelSnapshot
    router_embedding_billing_source: BillingSource
    policy_input: ArtifactInput

    @model_validator(mode="after")
    def _require_matching_route_pins(self) -> RuntimeAcceptance:
        """Verify the selected alias and policy reference against the routing decision."""
        if self.selected_alias != self.decision.selected_alias:
            raise ValueError("accepted selected alias differs from the routing decision")
        if (
            self.policy_input.artifact_id != self.decision.policy_id
            or self.policy_input.sha256 != self.decision.policy_sha256
        ):
            raise ValueError("accepted policy input differs from the routing decision")
        return self


class RuntimeAcceptedEvent(ContractModel):
    """One initial or retry attempt accepted against immutable request and route pins.

    Attributes:
        event: Fixed discriminator 'accepted'.
        event_id: Content identity of the journal event.
        ordinal: Position of this record in the append-only journal. Above 0.
        attempt_ordinal: Attempt number within the logical request. Above 0.
        identity: Logical request and lineage bound to this attempt.
        acceptance: Selected route and immutable model references.
        spend: Cumulative provider usage and costs.
        received_at: Time the interaction first reached the journal.
        attempt_started_at: Time this dispatch attempt began.
    """

    event: Literal["accepted"] = "accepted"
    event_id: str = Field(pattern=r"^runtime-event-[0-9a-f]{20}$")
    ordinal: int = Field(gt=0)
    attempt_ordinal: int = Field(gt=0)
    identity: RuntimeInteractionIdentity
    acceptance: RuntimeAcceptance
    spend: RoutedSpendLedger
    received_at: AwareDatetime
    attempt_started_at: AwareDatetime

    @model_validator(mode="after")
    def _require_matching_pins(self) -> RuntimeAcceptedEvent:
        """Reject an attempt timestamp earlier than receipt."""
        if self.attempt_started_at < self.received_at:
            raise ValueError("accepted attempt start precedes request receipt")
        return self

    @property
    def interaction_id(self) -> str:
        """Content identity of the logical interaction this attempt belongs to."""
        return self.identity.interaction_id


class RuntimeAttemptFailedEvent(ContractModel):
    """One completion attempt that ended without a response target.

    Attributes:
        event: Fixed discriminator 'attempt_failed'.
        event_id: Content identity of the journal event.
        ordinal: Position of this record in the append-only journal. Above 0.
        attempt_ordinal: Attempt number within the logical request. Above 0.
        interaction_id: Content identity of the logical interaction.
        failure: Failure evidence for an unsuccessful operation.
        retryable: Whether the caller may retry the operation.
        spend: Cumulative provider usage and costs.
        spend_sha256: Digest of the cumulative spend record.
        attempt_started_at: Time this dispatch attempt began.
        failed_at: Time this attempt failed.
    """

    event: Literal["attempt_failed"] = "attempt_failed"
    event_id: str = Field(pattern=r"^runtime-event-[0-9a-f]{20}$")
    ordinal: int = Field(gt=0)
    attempt_ordinal: int = Field(gt=0)
    interaction_id: str = Field(pattern=r"^interaction-[0-9a-f]{20}$")
    failure: StructuredFailure
    retryable: bool
    spend: RoutedSpendLedger
    spend_sha256: Sha256
    attempt_started_at: AwareDatetime
    failed_at: AwareDatetime

    @model_validator(mode="after")
    def _require_matching_failure(self) -> RuntimeAttemptFailedEvent:
        """Bind retry eligibility, time and spend to the recorded failure."""
        if self.retryable != self.failure.retryable:
            raise ValueError("attempt retryability differs from its structured failure")
        if self.failed_at < self.attempt_started_at:
            raise ValueError("attempt failure precedes its start")
        if self.spend_sha256 != sha256_json(self.spend):
            raise ValueError("attempt failure spend digest differs from canonical spend")
        return self


class RuntimeCompletedEvent(ContractModel):
    """One completed canonical response committed after provider success.

    Attributes:
        event: Fixed discriminator 'completed'.
        event_id: Content identity of the journal event.
        ordinal: Position of this record in the append-only journal. Above 0.
        attempt_ordinal: Attempt number within the logical request. Above 0.
        interaction_id: Content identity of the logical interaction.
        response: Canonical response returned by the selected model.
        response_sha256: Digest of the completed response.
        economics: Usage, charge and latency for the operation.
        economics_sha256: Digest of the final usage and cost data.
        completed_at: Time this response became durable.
    """

    event: Literal["completed"] = "completed"
    event_id: str = Field(pattern=r"^runtime-event-[0-9a-f]{20}$")
    ordinal: int = Field(gt=0)
    attempt_ordinal: int = Field(gt=0)
    interaction_id: str = Field(pattern=r"^interaction-[0-9a-f]{20}$")
    response: ModelResponse
    response_sha256: Sha256
    economics: RoutedCompletionEconomics
    economics_sha256: Sha256
    completed_at: AwareDatetime

    @model_validator(mode="after")
    def _require_response_digest(self) -> RuntimeCompletedEvent:
        """Verify the response and economics digests before replay."""
        if self.response_sha256 != sha256_json(self.response):
            raise ValueError("completed response digest differs from canonical response")
        if self.economics_sha256 != sha256_json(self.economics):
            raise ValueError("completed economics digest differs from canonical economics")
        return self


RuntimeJournalEvent = Annotated[
    RuntimeAcceptedEvent | RuntimeAttemptFailedEvent | RuntimeCompletedEvent,
    Field(discriminator="event"),
]
_EVENT_ADAPTER: TypeAdapter[RuntimeJournalEvent] = TypeAdapter(RuntimeJournalEvent)


@dataclass(frozen=True)
class _InteractionState:
    """Validated latest state for one interaction.

    Attributes:
        accepted: Accepted attempt associated with this claim.
        terminal: Terminal event for the attempt, when present.
    """

    accepted: RuntimeAcceptedEvent
    terminal: RuntimeAttemptFailedEvent | RuntimeCompletedEvent | None


@dataclass(frozen=True)
class JournalClaim:
    """Result of one atomic attempt to claim an interaction.

    Attributes:
        status: Action or existing outcome observed by the claiming worker.
        accepted: Accepted attempt associated with this claim.
        completed: Completed response available for replay.
        failure: Recorded terminal failure for this interaction.
    """

    status: Literal["needs_selection", "dispatch", "live", "completed", "failed"]
    accepted: RuntimeAcceptedEvent | None = None
    completed: RuntimeCompletedEvent | None = None
    failure: RuntimeAttemptFailedEvent | None = None


@dataclass(frozen=True)
class SpendReservationClaim:
    """Result of atomically reserving one provider-backed runtime operation.

    Attributes:
        status: Outcome of the attempt to reserve provider spend.
        reservation: Provider operation checkpoint acquired by this claim.
    """

    status: Literal["dispatch", "live", "superseded"]
    reservation: RuntimeSpendCheckpointEvent | None = None


def _interaction_identity(
    project_id: str,
    idempotency_key: str,
    request: ModelRequest,
    conversation_id: str | None,
) -> RuntimeInteractionIdentity:
    """Derive request and conversation identities without retaining the raw caller key.

    Args:
        project_id: Local project that owns the journal.
        idempotency_key: Caller key identifying this operation within the project.
        request: Canonical input retained with its content digest.
        conversation_id: Shared lineage key, defaulting to the operation key when absent.

    Returns:
        The interaction identity with digests for the caller key, input and lineage.
    """
    key_sha256 = hashlib.sha256(idempotency_key.encode("utf-8"), usedforsecurity=False).hexdigest()
    lineage_value = conversation_id or idempotency_key
    lineage_sha256 = hashlib.sha256(
        lineage_value.encode("utf-8"), usedforsecurity=False
    ).hexdigest()
    lineage_id = stable_id("lineage", {"project_id": project_id, "lineage_sha256": lineage_sha256})
    interaction_id = stable_id(
        "interaction", {"project_id": project_id, "idempotency_key_sha256": key_sha256}
    )
    return RuntimeInteractionIdentity(
        interaction_id=interaction_id,
        project_id=project_id,
        idempotency_key_sha256=key_sha256,
        request=request,
        request_sha256=sha256_json(request),
        lineage_id=lineage_id,
    )


def _accepted_event(
    identity: RuntimeInteractionIdentity,
    acceptance: RuntimeAcceptance,
    *,
    spend: RoutedSpendLedger,
    ordinal: int,
    attempt_ordinal: int,
    received_at: datetime,
    attempt_started_at: datetime,
) -> RuntimeAcceptedEvent:
    """Create one content-addressed accepted attempt with exact immutable pins."""
    provisional = RuntimeAcceptedEvent(
        event_id="runtime-event-00000000000000000000",
        ordinal=ordinal,
        attempt_ordinal=attempt_ordinal,
        identity=identity,
        acceptance=acceptance,
        spend=spend,
        received_at=received_at,
        attempt_started_at=attempt_started_at,
    )
    return provisional.model_copy(update={"event_id": _event_content_id(provisional)})


def _failed_event(
    accepted: RuntimeAcceptedEvent,
    failure: StructuredFailure,
    *,
    spend: RoutedSpendLedger,
    ordinal: int,
    failed_at: datetime,
) -> RuntimeAttemptFailedEvent:
    """Create one content-addressed terminal record for a failed attempt."""
    provisional = RuntimeAttemptFailedEvent(
        event_id="runtime-event-00000000000000000000",
        ordinal=ordinal,
        attempt_ordinal=accepted.attempt_ordinal,
        interaction_id=accepted.interaction_id,
        failure=failure,
        retryable=failure.retryable,
        spend=spend,
        spend_sha256=sha256_json(spend),
        attempt_started_at=accepted.attempt_started_at,
        failed_at=failed_at,
    )
    return provisional.model_copy(update={"event_id": _event_content_id(provisional)})


def _completed_event(
    accepted: RuntimeAcceptedEvent,
    response: ModelResponse,
    economics: RoutedCompletionEconomics,
    *,
    ordinal: int,
    completed_at: datetime,
) -> RuntimeCompletedEvent:
    """Create one content-addressed completed response record."""
    provisional = RuntimeCompletedEvent(
        event_id="runtime-event-00000000000000000000",
        ordinal=ordinal,
        attempt_ordinal=accepted.attempt_ordinal,
        interaction_id=accepted.interaction_id,
        response=response,
        response_sha256=sha256_json(response),
        economics=economics,
        economics_sha256=sha256_json(economics),
        completed_at=completed_at,
    )
    return provisional.model_copy(update={"event_id": _event_content_id(provisional)})


def _event_content_id(event: RuntimeJournalEvent) -> str:
    """Return the stable content identity for one event, excluding its own ID."""
    material = event.model_dump(mode="json")
    del material["event_id"]
    return stable_id("runtime-event", material)
