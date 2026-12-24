"""Content-free views of local gateway management records."""

from __future__ import annotations

import sqlite3
from datetime import datetime

from pydantic import Field

from exp.common.core.artifacts import ContractModel
from exp.runtime.gateway.store_errors import GatewayStoreError


class GatewayIdentityView(ContractModel):
    """One content-free local identity.

    Attributes:
        identity_id: Identity granted access to the gateway.
        display_name: Human-readable label for the resource.
        description: Optional operator description of this identity.
        active: Whether the resource is available for use.
    """

    identity_id: str
    display_name: str
    description: str | None = None
    active: bool


class GatewayKeyView(ContractModel):
    """One virtual-key record without secret material or fingerprints.

    Attributes:
        key_id: Identifier of the issued virtual key.
        identity_id: Identity granted access to the gateway.
        prefix: Non-secret key prefix for identifying the credential.
        active: Whether the key is unrevoked and has not expired.
        expires_at: Time after which the credential is invalid, if limited.
        created_at: Creation time recorded by the producer.
        last_used_at: Timestamp of the most recent use, if observed.
    """

    key_id: str
    identity_id: str
    prefix: str
    active: bool
    expires_at: datetime | None = None
    created_at: datetime
    last_used_at: datetime | None = None


class GatewayAliasView(ContractModel):
    """One public alias and its active immutable revision.

    Attributes:
        alias_id: Stable identity of the configured alias.
        alias_name: Public model name exposed to callers.
        active: Whether the resource is available for use.
        revision_id: Current alias revision, if active.
        target_kind: Type of serving destination bound to the alias.
        pool_id: Identifier of the exact-model pool.
        project_ref: Local project bound to the target.
        activation_ref: Immutable activation selected for the project.
        snapshot_ref: Reference to the pinned catalog snapshot.
        catalog_sha256: Digest of the catalog used to resolve this revision.
        refusal_failover: Whether an eligible refusal may advance to another provider. Defaults to
            False.
    """

    alias_id: str
    alias_name: str
    active: bool
    revision_id: str | None = None
    target_kind: str | None = None
    pool_id: str | None = None
    project_ref: str | None = None
    activation_ref: str | None = None
    snapshot_ref: str | None = None
    catalog_sha256: str | None = None
    refusal_failover: bool = False


class GatewayGrantView(ContractModel):
    """One deny-by-default identity-to-alias grant.

    Attributes:
        identity_id: Identity granted access to the gateway.
        alias_id: Stable identity of the configured alias.
        alias_name: Public model name exposed to callers.
    """

    identity_id: str
    alias_id: str
    alias_name: str


class GatewayStatus(ContractModel):
    """Content-free summary of initialized local gateway state.

    Attributes:
        initialized: Whether persistent gateway authority has been created.
        organization_id: Organization owning the resource.
        active_identities: Number of enabled identities. At least 0. Defaults to 0.
        active_keys: Number of usable virtual keys. At least 0. Defaults to 0.
        active_aliases: Number of enabled aliases. At least 0. Defaults to 0.
        active_provider_connections: Number of enabled provider connections. At least 0. Defaults
            to 0.
        grants: Number of identity-to-alias grants. At least 0. Defaults to 0.
    """

    initialized: bool
    organization_id: str
    active_identities: int = Field(default=0, ge=0)
    active_keys: int = Field(default=0, ge=0)
    active_aliases: int = Field(default=0, ge=0)
    active_provider_connections: int = Field(default=0, ge=0)
    grants: int = Field(default=0, ge=0)


def _datetime(value: object) -> datetime | None:
    """Parse one optional stored UTC timestamp."""
    return None if value is None else datetime.fromisoformat(str(value))


def _required_datetime(value: object) -> datetime:
    """Parse one required stored UTC timestamp."""
    parsed = _datetime(value)
    if parsed is None:
        raise GatewayStoreError("gateway timestamp is missing")
    return parsed


def identity_views(rows: tuple[sqlite3.Row, ...]) -> tuple[GatewayIdentityView, ...]:
    """Return public identity details in the database order.

    Args:
        rows: Rows returned by the organization-scoped management query.

    Returns:
        A view for each row, preserving query order.
    """
    return tuple(
        GatewayIdentityView(
            identity_id=str(row["identity_id"]),
            display_name=str(row["display_name"]),
            description=None if row["description"] is None else str(row["description"]),
            active=bool(row["active"]),
        )
        for row in rows
    )


def key_views(rows: tuple[sqlite3.Row, ...], *, now: datetime) -> tuple[GatewayKeyView, ...]:
    """Report active keys at a single instant without exposing key material.

    Args:
        rows: Rows returned by the organization-scoped management query.
        now: Time used to evaluate expiry for every key.

    Returns:
        A view for each row, preserving query order.
    """
    views: list[GatewayKeyView] = []
    for row in rows:
        expires_at = _datetime(row["expires_at"])
        views.append(
            GatewayKeyView(
                key_id=str(row["key_id"]),
                identity_id=str(row["identity_id"]),
                prefix=str(row["prefix"]),
                active=row["revoked_at"] is None and (expires_at is None or expires_at > now),
                expires_at=expires_at,
                created_at=_required_datetime(row["created_at"]),
                last_used_at=_datetime(row["last_used_at"]),
            )
        )
    return tuple(views)


def alias_views(rows: tuple[sqlite3.Row, ...]) -> tuple[GatewayAliasView, ...]:
    """Render aliases with their currently selected revisions.

    Args:
        rows: Rows returned by the organization-scoped management query.

    Returns:
        A view for each row, preserving query order.
    """
    return tuple(
        GatewayAliasView(
            alias_id=str(row["alias_id"]),
            alias_name=str(row["alias_name"]),
            active=bool(row["active"]),
            revision_id=(
                None if row["active_revision_id"] is None else str(row["active_revision_id"])
            ),
            target_kind=None if row["target_kind"] is None else str(row["target_kind"]),
            pool_id=None if row["pool_id"] is None else str(row["pool_id"]),
            project_ref=None if row["project_ref"] is None else str(row["project_ref"]),
            activation_ref=(None if row["activation_ref"] is None else str(row["activation_ref"])),
            snapshot_ref=(None if row["snapshot_ref"] is None else str(row["snapshot_ref"])),
            catalog_sha256=(None if row["catalog_sha256"] is None else str(row["catalog_sha256"])),
            refusal_failover=bool(row["refusal_failover"]),
        )
        for row in rows
    )


def prior_alias_views(
    rows: tuple[sqlite3.Row, ...], *, alias: GatewayAliasView
) -> tuple[GatewayAliasView, ...]:
    """Keep the alias identity and project each historical target in order.

    Args:
        rows: Rows returned by the organization-scoped management query.
        alias: Active alias whose revisions were queried.

    Returns:
        A view for each row, preserving query order.
    """
    return tuple(
        alias.model_copy(
            update={
                "revision_id": str(row["revision_id"]),
                "target_kind": str(row["target_kind"]),
                "pool_id": None if row["pool_id"] is None else str(row["pool_id"]),
                "project_ref": None if row["project_ref"] is None else str(row["project_ref"]),
                "activation_ref": (
                    None if row["activation_ref"] is None else str(row["activation_ref"])
                ),
                "snapshot_ref": str(row["snapshot_ref"]),
                "catalog_sha256": str(row["catalog_sha256"]),
                "refusal_failover": bool(row["refusal_failover"]),
            }
        )
        for row in rows
    )


def grant_views(rows: tuple[sqlite3.Row, ...]) -> tuple[GatewayGrantView, ...]:
    """Render just the identity and alias named by each grant.

    Args:
        rows: Rows returned by the organization-scoped management query.

    Returns:
        A view for each row, preserving query order.
    """
    return tuple(
        GatewayGrantView(
            identity_id=str(row["identity_id"]),
            alias_id=str(row["alias_id"]),
            alias_name=str(row["alias_name"]),
        )
        for row in rows
    )
