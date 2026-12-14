"""Attempt reservation, terminal settlement and usage attribution contracts."""

from __future__ import annotations

from enum import StrEnum

from pydantic import AwareDatetime, Field, model_validator

from exp.common.core.artifacts import ArtifactId, ContractModel, Sha256
from exp.common.models.catalog import BillingSource
from exp.common.models.gateway_catalog import (
    DeploymentId,
    ExactModelDeployment,
    ExactModelId,
    ExactModelPoolId,
)
from exp.runtime.gateway.contracts import (
    AttemptId,
    GatewayEvent,
    GatewayEventKind,
    GatewayFailure,
    GatewayFailureClass,
    GatewayUsage,
    IdentityId,
    OrganizationId,
)
from exp.runtime.gateway.execution_snapshot import ExecutionSnapshot


class AttemptReservationRequest(ContractModel):
    """A trusted route-bound request to atomically reserve and persist one dispatch.

    The gateway constructs this callback input only after authorization and catalog
    selection. An accounting adapter records that frozen decision, it does not
    independently authorize provider or pricing metadata.
    """

    organization_id: OrganizationId
    snapshot: ExecutionSnapshot
    deployment: ExactModelDeployment
    attempt_ordinal: int = Field(ge=0)
    route_depth: int = Field(ge=0)
    maximum_cost_nano_usd: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _require_matching_route(self) -> AttemptReservationRequest:
        """Reject tenant, stage-cursor, or destination exact-model drift."""
        if self.organization_id != self.snapshot.authorization.organization_id:
            raise ValueError("attempt reservation organization differs from its snapshot")
        if self.deployment.deployment_id not in self.snapshot.deployment_ids:
            raise ValueError("attempt deployment is absent from its execution snapshot")
        stage = self.snapshot.stage_for_depth(self.route_depth)
        if (
            self.deployment.deployment_id != self.snapshot.deployment_ids[self.route_depth]
            or self.deployment.deployment_id not in stage.deployment_ids
        ):
            raise ValueError("attempt deployment differs from its authorized stage cursor")
        if self.deployment.exact_model_id != stage.exact_model_id:
            raise ValueError("attempt deployment changes the selected stage exact model")
        return self


class AttemptReservationRecord(ContractModel):
    """One durable physical-attempt reservation created before provider dispatch."""

    organization_id: OrganizationId
    attempt_id: AttemptId
    request_id: ArtifactId
    identity_id: IdentityId
    alias_id: ArtifactId
    alias_revision_id: ArtifactId
    catalog_sha256: Sha256
    pool_id: ExactModelPoolId
    exact_model_id: ExactModelId
    deployment_id: DeploymentId
    provider: str = Field(min_length=1, max_length=128)
    billing_source: BillingSource
    input_rate: int | None = Field(default=None, ge=0)
    cached_input_rate: int | None = Field(default=None, ge=0)
    cache_creation_input_rate: int | None = Field(default=None, ge=0)
    cache_creation_1h_input_rate: int | None = Field(default=None, ge=0)
    output_rate: int | None = Field(default=None, ge=0)
    reasoning_rate: int | None = Field(default=None, ge=0)
    long_context_threshold_tokens: int | None = Field(default=None, gt=0)
    """Frozen whole-request repricing threshold, when the deployment had one.

    When provider-reported input tokens reach it, the ``long_context_*``
    rates below replace the base rates for the entire attempt.
    """
    long_context_input_rate: int | None = Field(default=None, ge=0)
    long_context_cached_input_rate: int | None = Field(default=None, ge=0)
    long_context_cache_creation_input_rate: int | None = Field(default=None, ge=0)
    long_context_cache_creation_1h_input_rate: int | None = Field(default=None, ge=0)
    long_context_output_rate: int | None = Field(default=None, ge=0)
    long_context_reasoning_rate: int | None = Field(default=None, ge=0)
    attempt_ordinal: int = Field(ge=0)
    route_depth: int = Field(ge=0)
    period: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    reserved_nano_usd: int | None = Field(default=None, ge=0)
    started_at: AwareDatetime


class AttemptSettlementRequest(ContractModel):
    """A tenant-scoped request to settle one reserved attempt exactly once."""

    organization_id: OrganizationId
    attempt_id: AttemptId
    terminal_event: GatewayEvent | None = None
    failure: GatewayFailure | None = None
    finalize_request: bool = True
    first_token_at: AwareDatetime | None = None
    """Wall-clock time the winning attempt streamed its first token, or ``None``."""

    @model_validator(mode="after")
    def _require_terminal_input(self) -> AttemptSettlementRequest:
        """Require a terminal event or sanitized failure with coherent failure fields."""
        if self.terminal_event is None and self.failure is None:
            raise ValueError("attempt settlement needs a terminal event or failure")
        if self.terminal_event is not None and self.terminal_event.kind not in {
            GatewayEventKind.COMPLETED,
            GatewayEventKind.INCOMPLETE,
            GatewayEventKind.FAILED,
        }:
            raise ValueError("attempt settlement event must be terminal")
        if (
            self.terminal_event is not None
            and self.terminal_event.failure is not None
            and self.failure is not None
            and self.terminal_event.failure != self.failure
        ):
            raise ValueError("attempt settlement failures disagree")
        return self


class AttemptTerminalState(StrEnum):
    """Closed durable terminal states for physical attempts."""

    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    INCOMPLETE = "incomplete"
    UNKNOWN_AFTER_CRASH = "unknown_after_crash"


class AttemptUsageSource(StrEnum):
    """Closed provenance values for attempt usage."""

    OBSERVED = "observed"
    ESTIMATED = "estimated"
    UNKNOWN = "unknown"


class AttemptSettlementRecord(ContractModel):
    """One precise durable attempt settlement and attributed usage."""

    reservation: AttemptReservationRecord
    state: AttemptTerminalState
    terminal_at: AwareDatetime
    failure_class: GatewayFailureClass | None = None
    usage: GatewayUsage | None = None
    usage_source: AttemptUsageSource
    estimated_cost_nano_usd: int | None = Field(default=None, ge=0)
    settled_nano_usd: int | None = Field(default=None, ge=0)
    first_token_at: AwareDatetime | None = None
    """Wall-clock time this attempt streamed its first token, or ``None`` when it never did.

    The platform stores this alongside ``terminal_at`` to derive time-to-first-token relative
    to the parent request's ``accepted_at`` and to narrow generation duration to the streaming
    window. It is absent for attempts that failed before any token or crashed unobserved.
    """

    @model_validator(mode="after")
    def _require_settlement_coherence(self) -> AttemptSettlementRecord:
        """Require terminal state, failure, and usage provenance to agree."""
        if self.state in {AttemptTerminalState.COMPLETED, AttemptTerminalState.INCOMPLETE}:
            if self.failure_class is not None:
                raise ValueError("successful attempt states cannot carry a failure class")
        elif (
            self.failure_class is None
            and self.state is not AttemptTerminalState.UNKNOWN_AFTER_CRASH
        ):
            raise ValueError("failed and cancelled attempts require a failure class")
        if self.state is AttemptTerminalState.CANCELLED:
            if self.failure_class is not GatewayFailureClass.CANCELLED:
                raise ValueError("cancelled attempts require the cancelled failure class")
        elif self.failure_class is GatewayFailureClass.CANCELLED:
            raise ValueError("cancelled failure class requires cancelled attempt state")
        if self.state is AttemptTerminalState.UNKNOWN_AFTER_CRASH and (
            self.failure_class is not None
            or self.usage is not None
            or self.usage_source is not AttemptUsageSource.UNKNOWN
            or self.first_token_at is not None
        ):
            raise ValueError("unknown crash settlement cannot claim failure or usage evidence")
        if self.usage is None and self.usage_source is AttemptUsageSource.OBSERVED:
            raise ValueError("observed usage source requires usage")
        if self.usage is not None and self.usage_source is AttemptUsageSource.UNKNOWN:
            raise ValueError("unknown usage source cannot carry usage")
        return self


class UsageTerminalCount(ContractModel):
    """Count of physical attempts in one terminal state."""

    state: AttemptTerminalState
    attempts: int = Field(ge=0)


class IdentityUsageAttribution(ContractModel):
    """Content-free request, attempt, token, cost, and latency attribution."""

    organization_id: OrganizationId
    identity_id: IdentityId
    requests: int = Field(ge=0)
    attempts: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    cached_input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(ge=0)
    known_estimated_cost_nano_usd: int = Field(ge=0)
    unknown_cost_attempts: int = Field(ge=0)
    total_latency_ms: int = Field(ge=0)
    average_latency_ms: float | None = Field(default=None, ge=0)
    terminal_counts: tuple[UsageTerminalCount, ...]


class BillingSourceUsageAttribution(ContractModel):
    """Physical-attempt attribution by frozen credential ownership."""

    billing_source: BillingSource
    attempts: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    cached_input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(ge=0)
    known_estimated_cost_nano_usd: int = Field(ge=0)
    unknown_cost_attempts: int = Field(ge=0)
    terminal_counts: tuple[UsageTerminalCount, ...]


class UsageAttribution(ContractModel):
    """One tenant-scoped usage snapshot across logical and billing ownership."""

    organization_id: OrganizationId
    identities: tuple[IdentityUsageAttribution, ...]
    by_billing_source: tuple[BillingSourceUsageAttribution, ...]
