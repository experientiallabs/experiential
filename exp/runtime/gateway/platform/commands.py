"""Management commands, mutation outcomes and one-time key delivery."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, model_validator

from exp.common.core.artifacts import ArtifactId, ContractModel, Sha256
from exp.common.models.azure_endpoints import AzureApiSurface
from exp.common.models.catalog import SubscriptionKind
from exp.runtime.gateway.contracts import GatewayTarget, IdentityId, OrganizationId, VirtualKeyId
from exp.runtime.gateway.platform.records import (
    ConnectionId,
    MonthlyBudgetScope,
    OpaqueSecretReference,
    ProviderConnectionRevisionId,
    VirtualKeyRecord,
)

ManagementOperationId = ArtifactId


class ManagementAction(StrEnum):
    """Idempotent management mutations supported by the initial contract."""

    CREATE_IDENTITY = "create_identity"
    ISSUE_VIRTUAL_KEY = "issue_virtual_key"


class CreateIdentityCommand(ContractModel):
    """Idempotently create one organization-owned identity.

    Attributes:
        kind: Fixed discriminator 'create_identity'.
        operation_id: Caller operation identifier used for idempotent retries.
        organization_id: Organization owning the resource.
        identity_id: Identity granted access to the gateway.
        display_name: Human-readable label for the resource. Minimum length 1, maximum length 256.
        description: Optional operator description of this identity. Maximum length 2048.
    """

    kind: Literal["create_identity"] = "create_identity"
    operation_id: ManagementOperationId
    organization_id: OrganizationId
    identity_id: IdentityId
    display_name: str = Field(min_length=1, max_length=256)
    description: str | None = Field(default=None, max_length=2_048)


class IssueVirtualKeyCommand(ContractModel):
    """Idempotently issue one key whose raw value may be returned only once.

    Attributes:
        kind: Fixed discriminator 'issue_virtual_key'.
        operation_id: Caller operation identifier used for idempotent retries.
        organization_id: Organization owning the resource.
        identity_id: Identity granted access to the gateway.
        key_id: Identifier of the issued virtual key.
        expires_at: Time after which the credential is invalid, if limited.
    """

    kind: Literal["issue_virtual_key"] = "issue_virtual_key"
    operation_id: ManagementOperationId
    organization_id: OrganizationId
    identity_id: IdentityId
    key_id: VirtualKeyId
    expires_at: AwareDatetime | None = None


class ManagementReceipt(ContractModel):
    """Durable secret-free proof of one atomic management mutation.

    Attributes:
        schema_version: Serialized format version, fixed at 1.
        organization_id: Organization owning the resource.
        operation_id: Caller operation identifier used for idempotent retries.
        action: Operation requested by the selection.
        command_sha256: Canonical command digest used to reject conflicting retries.
        resource_kind: Type of managed resource. Minimum length 1, maximum length 128.
        resource_id: Stable identifier of the affected resource.
        created_at: Creation time recorded by the producer.
    """

    schema_version: Literal[1] = 1
    organization_id: OrganizationId
    operation_id: ManagementOperationId
    action: ManagementAction
    command_sha256: Sha256
    resource_kind: str = Field(min_length=1, max_length=128)
    resource_id: ArtifactId
    created_at: AwareDatetime


class OneTimeVirtualKeyResult(ContractModel):
    """Dedicated one-time result carrying newly generated raw key material.

    Attributes:
        receipt: Recorded result of the management operation.
        key: Public metadata for the newly issued key.
        raw_key: One-time key material to deliver to the authorized caller. Minimum length 1.
    """

    receipt: ManagementReceipt
    key: VirtualKeyRecord
    raw_key: str = Field(min_length=1)


class NaturalMutationAction(StrEnum):
    """Naturally idempotent mutations without durable operation receipts."""

    GRANT_ALIAS = "grant_alias"
    REVOKE_ALIAS_GRANT = "revoke_alias_grant"
    UPSERT_PROVIDER_CONNECTION = "upsert_provider_connection"
    DISABLE_PROVIDER_CONNECTION = "disable_provider_connection"
    ACTIVATE_ALIAS_REVISION = "activate_alias_revision"
    DISABLE_ALIAS = "disable_alias"
    SET_MONTHLY_BUDGET = "set_monthly_budget"


class NaturalMutationOutcome(ContractModel):
    """Typed result for a naturally idempotent non-receipted mutation.

    Attributes:
        organization_id: Organization owning the resource.
        action: Operation requested by the selection.
        resource_id: Stable identifier of the affected resource.
        changed: Whether applying the operation modified stored state.
    """

    organization_id: OrganizationId
    action: NaturalMutationAction
    resource_id: ArtifactId
    changed: bool


class GrantAliasCommand(ContractModel):
    """Naturally idempotently add one identity-to-alias grant.

    Attributes:
        kind: Fixed discriminator 'grant_alias'.
        organization_id: Organization owning the resource.
        identity_id: Identity granted access to the gateway.
        alias_id: Stable identity of the configured alias.
    """

    kind: Literal["grant_alias"] = "grant_alias"
    organization_id: OrganizationId
    identity_id: IdentityId
    alias_id: ArtifactId


class RevokeAliasGrantCommand(ContractModel):
    """Naturally idempotently remove one identity-to-alias grant.

    Attributes:
        kind: Fixed discriminator 'revoke_alias_grant'.
        organization_id: Organization owning the resource.
        identity_id: Identity granted access to the gateway.
        alias_id: Stable identity of the configured alias.
    """

    kind: Literal["revoke_alias_grant"] = "revoke_alias_grant"
    organization_id: OrganizationId
    identity_id: IdentityId
    alias_id: ArtifactId


GrantMutationCommand = Annotated[
    GrantAliasCommand | RevokeAliasGrantCommand,
    Field(discriminator="kind"),
]


class UpsertProviderConnectionCommand(ContractModel):
    """Create or explicitly revise one provider connection.

    Attributes:
        subscription: A plan connection's kind (``None`` for a key connection); dispatch mints a
            per-request bearer from the plan sign-in the runtime's token source holds, so no
            secret reference is carried. The remaining fields mirror ``ConnectionConfig``.
        kind: Fixed discriminator 'upsert_provider_connection'.
        organization_id: Organization owning the resource.
        connection_id: Stable identifier of the provider connection.
        revision_id: Identifier of the selected immutable revision.
        provider: Provider identifier selecting the protocol and credentials. Minimum length 1,
            maximum length 128.
        base_url: Provider endpoint override, if configured. Maximum length 2048.
        api_version: Provider API version sent with requests. Maximum length 256.
        azure_api_surface: Azure API family selected for this endpoint.
        region: Cloud deployment region. Maximum length 256.
        secret_reference: Locator for resolving the credential at dispatch.
        access_key_id_reference: Locator for the AWS access key ID.
        bedrock_auth_mode: Bedrock credential mode for this connection.
        trusted_custom_origin: Whether this custom endpoint is trusted for native requests.
            Defaults to False.
        replace: Whether an existing binding may be replaced. Defaults to False.
    """

    kind: Literal["upsert_provider_connection"] = "upsert_provider_connection"
    organization_id: OrganizationId
    connection_id: ConnectionId
    revision_id: ProviderConnectionRevisionId
    provider: str = Field(min_length=1, max_length=128)
    base_url: str | None = Field(default=None, max_length=2_048)
    api_version: str | None = Field(default=None, max_length=256)
    azure_api_surface: AzureApiSurface | None = None
    region: str | None = Field(default=None, max_length=256)
    secret_reference: OpaqueSecretReference | None = None
    access_key_id_reference: OpaqueSecretReference | None = None
    bedrock_auth_mode: Literal["access_key_pair", "api_key"] | None = None
    trusted_custom_origin: bool = False
    subscription: SubscriptionKind | None = None
    replace: bool = False


class DisableProviderConnectionCommand(ContractModel):
    """Naturally idempotently disable one unreferenced provider connection.

    Attributes:
        kind: Fixed discriminator 'disable_provider_connection'.
        organization_id: Organization owning the resource.
        connection_id: Stable identifier of the provider connection.
    """

    kind: Literal["disable_provider_connection"] = "disable_provider_connection"
    organization_id: OrganizationId
    connection_id: ConnectionId


ProviderConnectionMutationCommand = Annotated[
    UpsertProviderConnectionCommand | DisableProviderConnectionCommand,
    Field(discriminator="kind"),
]


class ProviderRevisionBinding(ContractModel):
    """One alias binding to an exact provider connection revision.

    Attributes:
        connection_id: Stable identifier of the provider connection.
        connection_revision_id: Revision of the frozen provider connection.
        connection_sha256: Digest of the connection configuration.
    """

    connection_id: ConnectionId
    connection_revision_id: ProviderConnectionRevisionId
    connection_sha256: Sha256


class ActivateAliasRevisionCommand(ContractModel):
    """Naturally idempotently activate one immutable alias revision.

    Attributes:
        kind: Fixed discriminator 'activate_alias_revision'.
        organization_id: Organization owning the resource.
        alias_id: Stable identity of the configured alias.
        alias_name: Public model name exposed to callers.
        revision_id: Identifier of the selected immutable revision.
        target: Frozen destination for requests on this revision.
        snapshot_ref: Reference to the pinned catalog snapshot. Minimum length 1, maximum length
            2048.
        catalog_sha256: Digest of the catalog used to resolve this revision.
        provider_connections: Provider connection revisions bound to the alias. Empty by default.
        refusal_failover: Whether an eligible refusal may advance to another provider. Defaults to
            False.
    """

    kind: Literal["activate_alias_revision"] = "activate_alias_revision"
    organization_id: OrganizationId
    alias_id: ArtifactId
    alias_name: ArtifactId
    revision_id: ArtifactId
    target: GatewayTarget
    snapshot_ref: str = Field(min_length=1, max_length=2_048)
    catalog_sha256: Sha256
    provider_connections: tuple[ProviderRevisionBinding, ...] = ()
    refusal_failover: bool = False

    @model_validator(mode="after")
    def _require_target_catalog(self) -> ActivateAliasRevisionCommand:
        """Require project target and activation catalog identity to match."""
        target_digest = getattr(self.target, "catalog_sha256", self.catalog_sha256)
        if target_digest != self.catalog_sha256:
            raise ValueError("alias activation target catalog differs from its command")
        names = tuple(item.connection_id for item in self.provider_connections)
        if len(set(names)) != len(names):
            raise ValueError("alias provider connection bindings must not repeat")
        return self


class DisableAliasCommand(ContractModel):
    """Naturally idempotently disable one alias.

    Attributes:
        kind: Fixed discriminator 'disable_alias'.
        organization_id: Organization owning the resource.
        alias_id: Stable identity of the configured alias.
    """

    kind: Literal["disable_alias"] = "disable_alias"
    organization_id: OrganizationId
    alias_id: ArtifactId


AliasMutationCommand = Annotated[
    ActivateAliasRevisionCommand | DisableAliasCommand,
    Field(discriminator="kind"),
]


class SetMonthlyBudgetCommand(ContractModel):
    """Create or explicitly replace one monthly budget.

    Attributes:
        kind: Fixed discriminator 'set_monthly_budget'.
        organization_id: Organization owning the resource.
        period: Calendar month to which the budget applies.
        scope: Resource to which the monthly limit applies.
        limit_nano_usd: Monthly ceiling in nano-USD. At least 0.
        replace: Whether an existing binding may be replaced. Defaults to False.
    """

    kind: Literal["set_monthly_budget"] = "set_monthly_budget"
    organization_id: OrganizationId
    period: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    scope: MonthlyBudgetScope
    limit_nano_usd: int = Field(ge=0)
    replace: bool = False
