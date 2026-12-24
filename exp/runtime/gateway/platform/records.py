"""Storage-neutral identity, provider, routing and budget records."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AwareDatetime, Field, model_validator

from exp.common.core.artifacts import ArtifactId, ContractModel, Sha256
from exp.common.models.azure_endpoints import AzureApiSurface
from exp.common.models.catalog import SubscriptionKind
from exp.common.models.gateway_catalog import DeploymentId, ExactModelId, ExactModelPoolId
from exp.common.models.gateway_pools import GatewayEquivalenceCertification
from exp.runtime.gateway.contracts import GatewayTarget, IdentityId, OrganizationId, VirtualKeyId

ConnectionId = ArtifactId
ProviderConnectionRevisionId = ArtifactId
ExactPoolRevisionId = ArtifactId


class OpaqueSecretScheme(StrEnum):
    """Supported non-secret locator schemes."""

    ENVIRONMENT = "environment"
    EXTERNAL_STORE = "external_store"
    PROVIDER_MANAGED = "provider_managed"


class OpaqueSecretReference(ContractModel):
    """A locator that identifies secret material without containing its value.

    Attributes:
        scheme: Scheme used to resolve the opaque reference.
        reference: Non-secret value interpreted by the selected scheme. Minimum length 1, maximum
            length 1024.
    """

    scheme: OpaqueSecretScheme
    reference: str = Field(min_length=1, max_length=1_024)

    @model_validator(mode="after")
    def _require_locator_syntax(self) -> OpaqueSecretReference:
        """Require scheme-specific locator syntax that cannot be a bare credential."""
        if any(ord(character) < 32 or ord(character) == 127 for character in self.reference):
            raise ValueError("secret references must not contain control characters")
        lowered = self.reference.lower()
        if lowered.startswith(("exp_vk_", "sk-")):
            raise ValueError("secret references must identify a locator, not raw key material")
        if self.scheme is OpaqueSecretScheme.ENVIRONMENT:
            if re.fullmatch(r"[A-Z_][A-Z0-9_]*", self.reference) is None:
                raise ValueError("environment secret references must name one variable")
            return self
        if self.scheme is OpaqueSecretScheme.EXTERNAL_STORE:
            parsed = urlsplit(self.reference)
            if (
                not parsed.scheme
                or not parsed.netloc
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError("external secret references must be credential-free locator URIs")
            return self
        if (
            re.fullmatch(
                r"[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*",
                self.reference,
            )
            is None
        ):
            raise ValueError("provider-managed secret references must use an opaque identifier")
        return self


class OrganizationRecord(ContractModel):
    """One tenant organization and its lifecycle state.

    Attributes:
        organization_id: Organization owning the resource.
        slug: Short organization name used for lookup.
        display_name: Human-readable label for the resource. Minimum length 1, maximum length 256.
        active: Whether the resource is available for use.
        created_at: Creation time recorded by the producer.
        updated_at: Time of the most recent change.
    """

    organization_id: OrganizationId
    slug: ArtifactId
    display_name: str = Field(min_length=1, max_length=256)
    active: bool
    created_at: AwareDatetime
    updated_at: AwareDatetime


class IdentityRecord(ContractModel):
    """One non-secret principal owned by an organization.

    Attributes:
        organization_id: Organization owning the resource.
        identity_id: Identity granted access to the gateway.
        display_name: Human-readable label for the resource. Minimum length 1, maximum length 256.
        description: Optional operator description of this identity. Maximum length 2048.
        active: Whether the resource is available for use.
        created_at: Creation time recorded by the producer.
        updated_at: Time of the most recent change.
    """

    organization_id: OrganizationId
    identity_id: IdentityId
    display_name: str = Field(min_length=1, max_length=256)
    description: str | None = Field(default=None, max_length=2_048)
    active: bool
    created_at: AwareDatetime
    updated_at: AwareDatetime


class VirtualKeyRecord(ContractModel):
    """Durable virtual-key metadata that never contains raw key material.

    Attributes:
        organization_id: Organization owning the resource.
        identity_id: Identity granted access to the gateway.
        key_id: Identifier of the issued virtual key.
        prefix: Non-secret key prefix for identifying the credential. Minimum length 1, maximum
            length 64.
        active: Whether the resource is available for use.
        expires_at: Time after which the credential is invalid, if limited.
        revoked_at: Time the key was disabled, if revoked.
        created_at: Creation time recorded by the producer.
        last_used_at: Timestamp of the most recent use, if observed.
    """

    organization_id: OrganizationId
    identity_id: IdentityId
    key_id: VirtualKeyId
    prefix: str = Field(min_length=1, max_length=64)
    active: bool
    expires_at: AwareDatetime | None = None
    revoked_at: AwareDatetime | None = None
    created_at: AwareDatetime
    last_used_at: AwareDatetime | None = None


class GrantRecord(ContractModel):
    """One explicit identity-to-alias authorization.

    Attributes:
        organization_id: Organization owning the resource.
        identity_id: Identity granted access to the gateway.
        alias_id: Stable identity of the configured alias.
        alias_name: Public model name exposed to callers.
        created_at: Creation time recorded by the producer.
    """

    organization_id: OrganizationId
    identity_id: IdentityId
    alias_id: ArtifactId
    alias_name: ArtifactId
    created_at: AwareDatetime


class ProviderConnectionRevision(ContractModel):
    """One immutable provider endpoint revision with only an opaque secret locator.

    Attributes:
        organization_id: Organization owning the resource.
        connection_id: Stable identifier of the provider connection.
        revision_id: Identifier of the selected immutable revision.
        revision_number: Monotonic revision number within this resource. At least 1.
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
        subscription: Subscription type when using plan authentication.
        connection_sha256: Digest of the connection configuration.
        active: Whether the resource is available for use. Defaults to True.
        created_at: Creation time recorded by the producer.
    """

    organization_id: OrganizationId
    connection_id: ConnectionId
    revision_id: ProviderConnectionRevisionId
    revision_number: int = Field(ge=1)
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
    connection_sha256: Sha256
    active: bool = True
    created_at: AwareDatetime


class AliasRevisionRecord(ContractModel):
    """One immutable alias target revision.

    Attributes:
        organization_id: Organization owning the resource.
        alias_id: Stable identity of the configured alias.
        alias_name: Public model name exposed to callers.
        revision_id: Identifier of the selected immutable revision.
        revision_number: Monotonic revision number within this resource. At least 1.
        target: Frozen destination for requests on this revision.
        snapshot_ref: Reference to the pinned catalog snapshot. Minimum length 1, maximum length
            2048.
        catalog_sha256: Digest of the catalog used to resolve this revision.
        refusal_failover: Whether an eligible refusal may advance to another provider. Defaults to
            False.
        active: Whether the resource is available for use.
        created_at: Creation time recorded by the producer.
    """

    organization_id: OrganizationId
    alias_id: ArtifactId
    alias_name: ArtifactId
    revision_id: ArtifactId
    revision_number: int = Field(ge=1)
    target: GatewayTarget
    snapshot_ref: str = Field(min_length=1, max_length=2_048)
    catalog_sha256: Sha256
    refusal_failover: bool = False
    active: bool
    created_at: AwareDatetime

    @model_validator(mode="after")
    def _require_target_catalog(self) -> AliasRevisionRecord:
        """Require project targets to carry the alias revision catalog digest."""
        target_digest = getattr(self.target, "catalog_sha256", self.catalog_sha256)
        if target_digest != self.catalog_sha256:
            raise ValueError("alias target catalog differs from its revision")
        return self


class ExactPoolRevision(ContractModel):
    """One complete ordered exact-model pool from an immutable catalog snapshot.

    Attributes:
        organization_id: Organization owning the resource.
        revision_id: Identifier of the selected immutable revision.
        pool_id: Identifier of the exact-model pool.
        exact_model_id: Exact model identity shared by equivalent deployments.
        deployment_ids: Deployment identifiers in dispatch order. Minimum length 1.
        equivalence: Evidence certifying that the deployments are interchangeable.
        snapshot_ref: Reference to the pinned catalog snapshot. Minimum length 1, maximum length
            2048.
        catalog_sha256: Digest of the catalog used to resolve this revision.
        created_at: Creation time recorded by the producer.
    """

    organization_id: OrganizationId
    revision_id: ExactPoolRevisionId
    pool_id: ExactModelPoolId
    exact_model_id: ExactModelId
    deployment_ids: tuple[DeploymentId, ...] = Field(min_length=1)
    equivalence: GatewayEquivalenceCertification | None = None
    snapshot_ref: str = Field(min_length=1, max_length=2_048)
    catalog_sha256: Sha256
    created_at: AwareDatetime

    @model_validator(mode="after")
    def _require_pool_coherence(self) -> ExactPoolRevision:
        """Require unique routes and explicit equivalence for multi-route pools."""
        if len(set(self.deployment_ids)) != len(self.deployment_ids):
            raise ValueError("exact pool revision deployments must not repeat")
        if len(self.deployment_ids) > 1 and self.equivalence is None:
            raise ValueError("multi-deployment pool revisions require equivalence evidence")
        if len(self.deployment_ids) == 1 and self.equivalence is not None:
            raise ValueError("singleton pool revisions must not assert equivalence evidence")
        return self


class MonthlyBudgetScopeKind(StrEnum):
    """Supported hard-limit scope categories."""

    TEAM = "team"
    IDENTITY = "identity"
    POOL = "pool"
    DEPLOYMENT = "deployment"


class MonthlyBudgetScope(ContractModel):
    """One precise organization-relative monthly budget scope.

    Attributes:
        kind: Resource category that determines which scope identifier is required.
        identity_id: Identity granted access to the gateway.
        alias_id: Stable identity of the configured alias.
        pool_id: Identifier of the exact-model pool.
        deployment_id: Identifier of a concrete serving deployment.
    """

    kind: MonthlyBudgetScopeKind
    identity_id: IdentityId | None = None
    alias_id: ArtifactId | None = None
    pool_id: ExactModelPoolId | None = None
    deployment_id: DeploymentId | None = None

    @model_validator(mode="after")
    def _require_scope_shape(self) -> MonthlyBudgetScope:
        """Require exactly the identifiers owned by the selected scope."""
        present = (
            self.identity_id is not None,
            self.alias_id is not None,
            self.pool_id is not None,
            self.deployment_id is not None,
        )
        expected = {
            MonthlyBudgetScopeKind.TEAM: (False, False, False, False),
            MonthlyBudgetScopeKind.IDENTITY: (True, False, False, False),
            MonthlyBudgetScopeKind.POOL: (False, True, True, False),
            MonthlyBudgetScopeKind.DEPLOYMENT: (False, True, True, True),
        }[self.kind]
        if present != expected:
            raise ValueError(f"{self.kind.value} budget scope has invalid identifiers")
        return self


class MonthlyBudgetRecord(ContractModel):
    """One organization-owned hard monthly allocation and materialized balance.

    Attributes:
        budget_id: Identifier of the applicable spending limit.
        organization_id: Organization owning the resource.
        period: Calendar month to which the budget applies.
        scope: Resource to which the monthly limit applies.
        limit_nano_usd: Monthly ceiling in nano-USD. At least 0.
        reserved_nano_usd: Upper bound held for this work in nano-USD. At least 0.
        settled_nano_usd: Amount charged at settlement in nano-USD. At least 0.
        remaining_nano_usd: Unused allowance after charges and reservations in nano-USD. At least
            0.
        unknown_cost_attempts: Attempts for which the charge could not be established. At least 0.
        exhausted: Whether the current budget prevents additional work.
        created_at: Creation time recorded by the producer.
        updated_at: Time of the most recent change.
    """

    budget_id: ArtifactId
    organization_id: OrganizationId
    period: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    scope: MonthlyBudgetScope
    limit_nano_usd: int = Field(ge=0)
    reserved_nano_usd: int = Field(ge=0)
    settled_nano_usd: int = Field(ge=0)
    remaining_nano_usd: int = Field(ge=0)
    unknown_cost_attempts: int = Field(ge=0)
    exhausted: bool
    created_at: AwareDatetime
    updated_at: AwareDatetime
