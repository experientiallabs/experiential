"""Gateway authority and accounting protocols implemented by storage adapters."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from exp.runtime.gateway.platform.accounting import (
    AttemptReservationRecord,
    AttemptReservationRequest,
    AttemptSettlementRecord,
    AttemptSettlementRequest,
    UsageAttribution,
)
from exp.runtime.gateway.platform.commands import (
    AliasMutationCommand,
    CreateIdentityCommand,
    GrantMutationCommand,
    IssueVirtualKeyCommand,
    ManagementReceipt,
    NaturalMutationOutcome,
    OneTimeVirtualKeyResult,
    ProviderConnectionMutationCommand,
    SetMonthlyBudgetCommand,
)
from exp.runtime.gateway.platform.records import (
    AliasRevisionRecord,
    ExactPoolRevision,
    GrantRecord,
    IdentityRecord,
    MonthlyBudgetRecord,
    OrganizationRecord,
    ProviderConnectionRevision,
    VirtualKeyRecord,
)


@runtime_checkable
class ManagementCommandAuthority(Protocol):
    """Idempotent management mutation seam."""

    def execute(self, command: CreateIdentityCommand) -> ManagementReceipt:
        """Execute or replay one secret-free management command."""
        ...

    def issue_key(self, command: IssueVirtualKeyCommand) -> OneTimeVirtualKeyResult:
        """Issue one virtual key and return its raw value exactly once."""
        ...


@runtime_checkable
class OrganizationIdentityKeyAuthority(Protocol):
    """Tenant, principal, and non-secret key metadata read seam."""

    def organization(self, *, organization_id: str) -> OrganizationRecord | None:
        """Read one explicitly selected organization."""
        ...

    def identities(self, *, organization_id: str) -> tuple[IdentityRecord, ...]:
        """List identities owned by one tenant."""
        ...

    def keys(self, *, organization_id: str) -> tuple[VirtualKeyRecord, ...]:
        """List non-secret key metadata owned by one tenant."""
        ...


@runtime_checkable
class GrantAuthority(Protocol):
    """Explicit tenant-scoped grant read seam."""

    def grants(self, *, organization_id: str) -> tuple[GrantRecord, ...]:
        """List grants owned by one tenant."""
        ...


@runtime_checkable
class GrantMutationAuthority(Protocol):
    """Naturally idempotent grant mutation seam."""

    def mutate_grant(self, command: GrantMutationCommand) -> NaturalMutationOutcome:
        """Add or remove one tenant-owned grant without claiming a receipt."""
        ...


@runtime_checkable
class ProviderConnectionRevisionAuthority(Protocol):
    """Immutable provider connection revision read seam."""

    def provider_connection_revisions(
        self, *, organization_id: str
    ) -> tuple[ProviderConnectionRevision, ...]:
        """List all exact provider revisions with current activity marked."""
        ...


@runtime_checkable
class ProviderConnectionMutationAuthority(Protocol):
    """Naturally idempotent provider connection mutation seam."""

    def mutate_provider_connection(
        self,
        command: ProviderConnectionMutationCommand,
    ) -> NaturalMutationOutcome:
        """Upsert or disable one tenant-owned provider connection."""
        ...


@runtime_checkable
class RoutingRevisionAuthority(Protocol):
    """Immutable alias revision read seam."""

    def alias_revisions(self, *, organization_id: str) -> tuple[AliasRevisionRecord, ...]:
        """List immutable alias revisions for one tenant."""
        ...


@runtime_checkable
class ExactPoolRevisionAuthority(Protocol):
    """Complete catalog-backed exact-pool revision read seam."""

    def exact_pool_revisions(self, *, organization_id: str) -> tuple[ExactPoolRevision, ...]:
        """List complete exact-pool revisions for one tenant."""
        ...


@runtime_checkable
class RoutingMutationAuthority(Protocol):
    """Naturally idempotent alias revision mutation seam."""

    def mutate_alias(self, command: AliasMutationCommand) -> NaturalMutationOutcome:
        """Activate or disable one tenant-owned alias."""
        ...


@runtime_checkable
class MonthlyBudgetAuthority(Protocol):
    """Monthly hard-limit balance read seam."""

    def monthly_budgets(
        self, *, organization_id: str, period: str
    ) -> tuple[MonthlyBudgetRecord, ...]:
        """List monthly limits and materialized balances for one tenant."""
        ...


@runtime_checkable
class MonthlyBudgetMutationAuthority(Protocol):
    """Naturally idempotent monthly budget mutation seam."""

    def set_monthly_budget(self, command: SetMonthlyBudgetCommand) -> NaturalMutationOutcome:
        """Create, replay, or explicitly replace one monthly hard limit."""
        ...


@runtime_checkable
class AttemptAccountingAuthority(Protocol):
    """Atomic physical-attempt reservation and settlement seam."""

    def reserve_attempt(self, request: AttemptReservationRequest) -> AttemptReservationRecord:
        """Atomically reserve budget and persist one attempt before dispatch."""
        ...

    def settle_attempt(self, request: AttemptSettlementRequest) -> AttemptSettlementRecord:
        """Atomically settle usage and budget for one tenant-owned attempt."""
        ...


@runtime_checkable
class UsageAttributionAuthority(Protocol):
    """Tenant-scoped content-free usage attribution seam."""

    def usage_attribution(
        self, *, organization_id: str, identity_id: str | None = None
    ) -> UsageAttribution:
        """Read one tenant-scoped content-free usage snapshot."""
        ...


@runtime_checkable
class GatewayPlatform(
    ManagementCommandAuthority,
    OrganizationIdentityKeyAuthority,
    GrantAuthority,
    GrantMutationAuthority,
    ProviderConnectionRevisionAuthority,
    ProviderConnectionMutationAuthority,
    RoutingRevisionAuthority,
    ExactPoolRevisionAuthority,
    MonthlyBudgetAuthority,
    MonthlyBudgetMutationAuthority,
    RoutingMutationAuthority,
    AttemptAccountingAuthority,
    UsageAttributionAuthority,
    Protocol,
):
    """Cohesive composition of the narrow storage-neutral platform seams."""
