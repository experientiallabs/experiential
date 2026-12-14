"""Secret-free gateway deployment views derived from the authored model catalog."""

from __future__ import annotations

import json
from typing import cast

from pydantic import BaseModel, Field, ValidationError, model_validator

from exp.common.core.artifacts import ArtifactId, ContractModel, Sha256, sha256_json
from exp.common.models.catalog import BillingSource, GatewayDeploymentMetadata, ModelCatalog
from exp.common.models.dispatch_policy import FailoverMode, GatewayThrottleRedialPolicy
from exp.common.models.gateway_chains import (
    GatewayDeploymentRung,
    GatewayModelChain,
    expand_model_chain,
)
from exp.common.models.gateway_pools import GatewayEquivalenceCertification
from exp.common.models.model import ModelAlias, ModelCapabilities
from exp.common.models.nano_usd_upgrade import (
    CatalogSnapshotUnitError,
    decode_document,
    upgrade_model_catalog_document,
    upgrade_normalized_snapshot_document,
)

ExactModelId = ArtifactId
DeploymentId = ArtifactId
ExactModelPoolId = ArtifactId

GATEWAY_EXCLUDED_PROVIDERS = frozenset({"tinker"})
"""Runtime-resolvable providers whose records never become gateway deployments."""

SNAPSHOT_SCHEMA_VERSION = 5
"""Normalized-catalog schema version this engine build reads and writes.

Version 5 identifies populated cache-write capability and 5-minute/1-hour
pricing fields, allowing workers with older pricing contracts to detect skew.
Version 4 moved every catalog price from integer micro-USD to integer nano-USD
(``*_nano_usd_per_million_tokens``); see ``FIRST_NANO_USD_SNAPSHOT_SCHEMA_VERSION``
for why documents below it are refused rather than served tolerantly.

Every change that alters the IDENTITY serialization of the normalized catalog
MUST bump this in the same PR (the pinned-digest change-detector test enforces
it). Since version 3 the identity serialization excludes every field that holds
its declared default, so ADDING a defaulted field to any model in the catalog
graph does not alter identity and needs no bump; changing a default, renaming
or removing a field, or changing normalization output still does. A rolling
deploy runs two builds at once; a stored snapshot whose ``schema_version``
differs from this constant is a cross-version skew that the reader serves
through the tolerant path (its own leniently parsed view keyed by the pinned
digest) instead of a digest rejection, so no request ever hard-fails mid-roll.
When the versions match, the byte-exact digest checks stay strict, preserving
corruption detection.
"""

FIRST_NANO_USD_SNAPSHOT_SCHEMA_VERSION = 4
"""First schema version whose catalog prices are integer nano-USD.

Every earlier version keyed prices as ``*_micro_usd_per_million_tokens``. The
tolerant cross-version reader would drop those keys as unknown and serve the
deployments UNPRICED, so every snapshot read goes through
:func:`read_normalized_snapshot_document`: the one known micro-USD schema (3,
the previous build's) is upgraded explicitly at read time (each price key
renamed to its nano twin, x1000 exactly), and anything else that is not
nano-USD is refused by name with ``CatalogSnapshotUnitError``. There is no
generic coercion path.
"""

__all__ = ["CatalogSnapshotUnitError"]

SANE_MAX_SNAPSHOT_SCHEMA_VERSION = 10_000
"""Upper bound on a schema version this reader will trust as a real cross-build skew.

No engine will ever ship this many normalized-catalog schema versions, so a value
beyond it is corruption, not a legitimate other build. A snapshot whose
``schema_version`` is outside ``[1, SANE_MAX_SNAPSHOT_SCHEMA_VERSION]`` is NOT
treated as foreign, so it takes the strict same-version digest path and fails
closed instead of being served unverified.
"""


class ExactModelDeployment(ContractModel):
    """One callable catalog model with explicit provider and exact-model identity.

    Attributes:
        deployment_id: Identifier of a concrete serving deployment.
        source_alias: Catalog alias from which this deployment was derived.
        exact_model_id: Exact model identity shared by equivalent deployments.
        connection: Name of the provider connection.
        provider: Provider identifier selecting the protocol and credentials. Minimum length 1,
            maximum length 128.
        provider_model: Model name sent to the upstream endpoint. Minimum length 1, maximum length
            2048.
        revision: Provider revision recorded for this model, if available. Maximum length 256.
        billing_source: Party responsible for the provider charge. Defaults to
            BillingSource.CUSTOMER_MANAGED.
        connection_sha256: Digest of the connection configuration.
        capabilities_sha256: Frozen identity of the model capability contract.
        capabilities: Declared features and limits for this model.
        gateway: Serving configuration for this model.
    """

    deployment_id: DeploymentId
    source_alias: ModelAlias
    exact_model_id: ExactModelId
    connection: ArtifactId
    provider: str = Field(min_length=1, max_length=128)
    provider_model: str = Field(min_length=1, max_length=2_048)
    revision: str | None = Field(default=None, max_length=256)
    billing_source: BillingSource = BillingSource.CUSTOMER_MANAGED
    connection_sha256: Sha256
    capabilities_sha256: Sha256
    capabilities: ModelCapabilities | None = None
    gateway: GatewayDeploymentMetadata = Field(default_factory=GatewayDeploymentMetadata)

    @model_validator(mode="after")
    def _require_consistent_reasoning_contract(self) -> ExactModelDeployment:
        """Reject a gateway reasoning override that the frozen model cannot support."""
        if self.gateway.capabilities.declares_reasoning_contract and (
            self.capabilities is None or not self.capabilities.supports_reasoning
        ):
            raise ValueError(
                "gateway reasoning metadata requires model capabilities.supports_reasoning=true"
            )
        return self


class ExactModelPool(ContractModel):
    """An ordered set of deployments certified as one exact logical model.

    Attributes:
        pool_id: Identifier of the exact-model pool.
        exact_model_id: Exact model identity shared by equivalent deployments.
        deployment_ids: Deployment identifiers in dispatch order. Minimum length 1.
        equivalence: Evidence certifying that the deployments are interchangeable.
        failover_mode: Policy for advancing to another deployment after failure. Defaults to
            'maximize_availability'.
        throttle_cache_threshold: Cache-hit fraction at which a throttle preserves affinity. At
            least 0, at most 1.
        throttle_redial: Bounded schedule for retrying a throttled deployment.
    """

    pool_id: ExactModelPoolId
    exact_model_id: ExactModelId
    deployment_ids: tuple[DeploymentId, ...] = Field(min_length=1)
    equivalence: GatewayEquivalenceCertification | None = None
    # Per-model failover policy for this pool's waterfall. Defaults to the
    # historical maximize_availability so an unset pool behaves exactly as before.
    failover_mode: FailoverMode = "maximize_availability"
    # The authored pool's per-request cache-stakes throttle control (see
    # ``GatewayPoolRecord.throttle_cache_threshold``); ``None`` keeps each
    # failover mode's own throttle rule and contributes no identity bytes.
    throttle_cache_threshold: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    # The authored pool's backoff-and-redial schedule for throttled rungs (see
    # ``GatewayPoolRecord.throttle_redial``); ``None`` keeps throttles
    # failover-only and contributes no identity bytes.
    throttle_redial: GatewayThrottleRedialPolicy | None = None

    @model_validator(mode="after")
    def _require_unique_deployments(self) -> ExactModelPool:
        """Reject repeated routes inside one operational pool.

        Returns:
            The validated exact-model pool.

        Raises:
            ValueError: A deployment appears more than once.
        """
        if len(set(self.deployment_ids)) != len(self.deployment_ids):
            raise ValueError("exact-model pool deployments must not repeat")
        if len(self.deployment_ids) > 1 and self.equivalence is None:
            raise ValueError("multi-deployment pools require operator equivalence certification")
        if len(self.deployment_ids) == 1 and self.equivalence is not None:
            raise ValueError("singleton pools must not assert equivalence certification")
        return self


class NormalizedGatewayCatalog(ContractModel):
    """Immutable gateway deployment and singleton-pool view of one model catalog.

    Attributes:
        model_chains: Validated ordered canonical-model chains; empty for plain catalogs.
        schema_version: Version of the serialized record format. At least 1. Defaults to
            SNAPSHOT_SCHEMA_VERSION.
        deployments: Serving deployments included in this snapshot. Empty by default.
        pools: Groups of deployments serving the same exact model. Empty by default.
    """

    schema_version: int = Field(default=SNAPSHOT_SCHEMA_VERSION, ge=1)
    deployments: tuple[ExactModelDeployment, ...] = ()
    pools: tuple[ExactModelPool, ...] = ()
    model_chains: tuple[GatewayModelChain, ...] = ()

    @model_validator(mode="after")
    def _require_closed_pool_references(self) -> NormalizedGatewayCatalog:
        """Require unique records and pool references to matching exact models.

        Returns:
            The validated normalized catalog.

        Raises:
            ValueError: Deployment or pool identifiers repeat, or a pool reference is invalid.
        """
        by_id = {item.deployment_id: item for item in self.deployments}
        if len(by_id) != len(self.deployments):
            raise ValueError("gateway deployment IDs must be unique")
        pool_ids = tuple(item.pool_id for item in self.pools)
        if len(set(pool_ids)) != len(pool_ids):
            raise ValueError("exact-model pool IDs must be unique")
        for pool in self.pools:
            for deployment_id in pool.deployment_ids:
                deployment = by_id.get(deployment_id)
                if deployment is None:
                    raise ValueError(
                        f"exact-model pool {pool.pool_id!r} names unknown deployment "
                        f"{deployment_id!r}"
                    )
                if deployment.exact_model_id != pool.exact_model_id:
                    raise ValueError(
                        f"exact-model pool {pool.pool_id!r} contains deployment "
                        f"{deployment_id!r} for another exact model"
                    )
        chains = {chain.model_id: chain for chain in self.model_chains}
        if len(chains) != len(self.model_chains):
            raise ValueError("model chain canonical IDs must be unique")
        pools = {pool.pool_id: pool for pool in self.pools}
        for chain in self.model_chains:
            pool = pools.get(chain.pool_id)
            if pool is None and not chain.available and not chain.rungs:
                continue
            if pool is None or pool.exact_model_id != chain.model_id:
                raise ValueError("model chain must name its same-exact certified pool")
            for rung in chain.rungs:
                if rung.kind == "deployment" and rung.deployment_id not in pool.deployment_ids:
                    raise ValueError("model chain deployment must belong to its certified pool")
        if chains:
            complete = self.chains_by_model()
            for model_id in chains:
                expand_model_chain(model_id, complete)
        return self

    def requires_model_chain_authority(self, *, pool_id: str) -> bool:
        """Classify one authoritative selected pool, including explicitly unavailable chains.

        Unrelated chains in a shared document do not change this pool's serving
        semantics. Hosts separately enforce the selected alias's retained floor.
        Unknown pools and a chain attached to another same-model pool are errors,
        never evidence of an independently plain route.
        """
        pool = next((item for item in self.pools if item.pool_id == pool_id), None)
        if pool is None:
            raise ValueError("authorized pool is absent from the exact catalog")
        chain = next(
            (item for item in self.model_chains if item.model_id == pool.exact_model_id), None
        )
        if chain is None:
            return False
        if chain.pool_id != pool.pool_id:
            raise ValueError("authorized chain root does not match its exact pool")
        return True

    def chains_by_model(self) -> dict[str, GatewayModelChain]:
        """Index authored chains, filling unambiguous direct-only model defaults."""
        chains = {chain.model_id: chain for chain in self.model_chains}
        by_model: dict[str, list[ExactModelPool]] = {}
        for pool in self.pools:
            by_model.setdefault(pool.exact_model_id, []).append(pool)
        for model_id, pools in by_model.items():
            if model_id not in chains and len(pools) == 1:
                pool = pools[0]
                chains[model_id] = GatewayModelChain(
                    model_id=model_id,
                    pool_id=pool.pool_id,
                    revision="direct",
                    rungs=tuple(
                        GatewayDeploymentRung(deployment_id=d) for d in pool.deployment_ids
                    ),
                )
        return chains

    def identity_sha256(self) -> Sha256:
        """Return the deterministic digest pinned by a later gateway activation.

        The digest covers only fields that differ from their declared defaults,
        recursively, so an engine release that ADDS a defaulted field anywhere
        in the catalog graph reproduces every existing digest unchanged (three
        consecutive releases perturbing every published digest through additive
        capability flags is the incident this exclusion ends). A field set
        explicitly to its default is identical to leaving it unset, which is
        the contract-equivalence identity wants. ``schema_version`` itself is
        default-excluded too: cross-build reproducibility of the digest is the
        point, while roll skew stays detectable from the STORED serialization,
        which remains a full dump.
        """
        return sha256_json(self.model_dump(mode="json", by_alias=True, exclude_defaults=True))


def normalize_gateway_catalog(catalog: ModelCatalog) -> NormalizedGatewayCatalog:
    """Derive safe deployments and explicitly certified exact-model pools.

    Unclaimed eligible aliases remain singleton pools. Multi-deployment pools exist only when the
    authored catalog names their exact ordered aliases and carries operator equivalence evidence.
    Unsupported upstreams are excluded from the serving catalog.

    Args:
        catalog: Validated authored provider and model catalog.

    Returns:
        Deterministically ordered deployment and singleton-pool records.
    """
    deployments: list[ExactModelDeployment] = []
    for alias, record in sorted(catalog.models.items()):
        connection = catalog.connections[record.connection]
        if connection.provider in GATEWAY_EXCLUDED_PROVIDERS:
            continue
        capabilities_sha256 = _capability_declaration_sha256(record.capabilities)
        exact_model_id = (
            record.gateway.exact_model_id
            if record.gateway is not None and record.gateway.exact_model_id is not None
            else _singleton_exact_model_id(
                connection_sha256=connection.identity_sha256(),
                provider_model=record.model,
                revision=record.revision,
                capabilities_sha256=capabilities_sha256,
            )
        )
        deployment = ExactModelDeployment(
            deployment_id=alias,
            source_alias=alias,
            exact_model_id=exact_model_id,
            connection=record.connection,
            provider=connection.provider,
            provider_model=record.model,
            revision=record.revision,
            billing_source=record.billing_source,
            connection_sha256=connection.identity_sha256(),
            capabilities_sha256=capabilities_sha256,
            capabilities=record.capabilities,
            gateway=record.gateway or GatewayDeploymentMetadata(),
        )
        deployments.append(deployment)
    by_alias = {deployment.source_alias: deployment for deployment in deployments}
    pools: list[ExactModelPool] = []
    claimed_aliases: set[str] = set()
    for pool_id, authored in sorted(catalog.gateway_pools.items()):
        deployment_ids = tuple(
            by_alias[alias].deployment_id for alias in authored.deployment_aliases
        )
        pools.append(
            ExactModelPool(
                pool_id=pool_id,
                exact_model_id=authored.exact_model_id,
                deployment_ids=deployment_ids,
                equivalence=authored.equivalence,
                failover_mode=authored.failover_mode,
                throttle_cache_threshold=authored.throttle_cache_threshold,
                throttle_redial=authored.throttle_redial,
            )
        )
        claimed_aliases.update(authored.deployment_aliases)
    for deployment in deployments:
        if deployment.source_alias in claimed_aliases:
            continue
        pools.append(
            ExactModelPool(
                pool_id=deployment.source_alias,
                exact_model_id=deployment.exact_model_id,
                deployment_ids=(deployment.deployment_id,),
            )
        )
    return NormalizedGatewayCatalog(
        deployments=tuple(deployments),
        pools=tuple(pools),
        model_chains=tuple(
            catalog.gateway_model_chains[key] for key in sorted(catalog.gateway_model_chains)
        ),
    )


def is_foreign_snapshot(catalog: NormalizedGatewayCatalog) -> bool:
    """Whether a stored snapshot is a real cross-build skew this reader serves.

    A skew means this build's normalizer cannot be expected to reproduce the
    snapshot byte-for-byte, so its digest checks are relaxed and the pod serves
    its own tolerant view keyed by the pinned digest. When the versions agree
    the digest checks stay strict, so same-version corruption still fails closed.

    Serving a foreign snapshot is unverified by construction: this build cannot
    recompute another build's normalizer digest, so a version-skew snapshot
    cannot be byte-checked against its pinned ``catalog_sha256`` at all. That is
    an accepted, owner-approved trade-off of roll-safety — the only alternative
    is the hard-fail that took the fleet down during the last schema roll. It is
    NOT a boundary against a local attacker: the stored snapshot files and the
    SQLite ``catalog_sha256`` authority share one local trust domain (both
    platform-authored, both on this pod's disk), so anyone able to rewrite the
    snapshot file can already rewrite the authority. The residual it accepts is
    narrow: a corruption that flips ``schema_version`` to another value inside
    the sane range AND leaves a fully valid catalog would be served rather than
    rejected. Wild out-of-range versions are excluded below so garbage still
    fails closed; identity/attribution stay keyed to ``catalog_sha256`` and a
    cross-version serve is logged loudly by the hydration path.

    Args:
        catalog: Parsed normalized catalog from a stored snapshot.

    Returns:
        ``True`` when the snapshot's schema version differs from this build's and
        is within the sane range; a version outside ``[1, SANE_MAX]`` is treated
        as corruption (not foreign) so it takes the strict digest path.
    """
    return (
        catalog.schema_version != SNAPSHOT_SCHEMA_VERSION
        and 1 <= catalog.schema_version <= SANE_MAX_SNAPSHOT_SCHEMA_VERSION
    )


class CatalogSnapshotDigestError(ValueError):
    """A same-version stored snapshot's content does not match its pinned digest.

    Distinct from a parse failure so callers can surface content tampering with
    its own fail-closed message instead of masking it as an unreadable file.
    """


def read_pinned_normalized_snapshot(data: bytes, catalog_sha256: str) -> NormalizedGatewayCatalog:
    """Parse a pinned normalized catalog snapshot with rolling-deploy tolerance.

    Unknown fields from a newer engine build are dropped; a same-version
    snapshot must reproduce its pinned digest (corruption still raises), while a
    cross-version snapshot is trusted under its pinned digest so a rolling
    deploy never hard-fails a reader.

    Args:
        data: Raw JSON bytes of the stored ``<sha>.json`` normalized snapshot.
        catalog_sha256: The digest the SQLite authority pinned for it.

    Returns:
        The parsed normalized catalog, keyed downstream by ``catalog_sha256``.

    Raises:
        CatalogSnapshotUnitError: The snapshot's money unit cannot be read (see
            ``read_normalized_snapshot_document``).
        CatalogSnapshotDigestError: A same-version snapshot's digest does not
            match its pinned authority.
        ValueError: The document is unreadable or malformed.
    """
    catalog, _dropped = read_normalized_snapshot_document(data)
    # A real cross-build skew cannot be byte-verified here and is served under
    # its pinned digest (see is_foreign_snapshot for the accepted trade-off and
    # the shared-trust-domain rationale); every same-version or wild-version
    # snapshot must reproduce the pinned digest or it fails closed as corruption.
    if not is_foreign_snapshot(catalog) and catalog.identity_sha256() != catalog_sha256:
        raise CatalogSnapshotDigestError(
            "catalog snapshot digest does not match its pinned authority"
        )
    return catalog


def read_normalized_snapshot_document(
    data: bytes | str,
) -> tuple[NormalizedGatewayCatalog, tuple[tuple[str | int, ...], ...]]:
    """Parse a stored normalized snapshot, upgrading the one known micro-USD schema.

    A schema-3 document (the previous build's, priced in micro-USD) is upgraded
    at read time by ``upgrade_normalized_snapshot_document`` — every known price
    key renamed to its nano twin and multiplied by exactly 1000 — BEFORE the
    forward-compatible parse, which would otherwise drop those keys as unknown
    and serve the deployments unpriced. Anything else that is not nano-USD is
    refused by name.

    Raises:
        CatalogSnapshotUnitError: The snapshot predates schema 3, mixes money
            units, or carries a micro key under a nano schema.
        ValidationError, ValueError: As ``load_forward_compatible``.
    """
    raw = upgrade_normalized_snapshot_document(decode_document(data, what="catalog snapshot"))
    return load_forward_compatible(NormalizedGatewayCatalog, json.dumps(raw))


def read_model_catalog_document(
    data: bytes | str,
) -> tuple[ModelCatalog, tuple[tuple[str | int, ...], ...]]:
    """Parse a stored authored catalog, upgrading the one known micro-USD schema.

    The published authored document a platform pod hydrates at boot is the
    previous build's schema-2 (micro-USD) catalog during a roll; it is upgraded
    by ``upgrade_model_catalog_document`` before the forward-compatible parse.

    Raises:
        CatalogSnapshotUnitError: The catalog predates schema 2, mixes money
            units, or carries a micro key under a nano schema.
        ValidationError, ValueError: As ``load_forward_compatible``.
    """
    raw = upgrade_model_catalog_document(decode_document(data, what="authored catalog"))
    return load_forward_compatible(ModelCatalog, json.dumps(raw))


def load_forward_compatible[ForwardModelT: BaseModel](
    model_cls: type[ForwardModelT],
    data: bytes | str,
) -> tuple[ForwardModelT, tuple[tuple[str | int, ...], ...]]:
    """Parse a stored contract document, ignoring only unknown extra fields.

    The persisted contract models forbid extra fields so the AUTHOR path catches
    typos, but a rolling deploy must let a pod READ a snapshot authored by a
    newer build that added fields this build does not know. This drops exactly
    the fields pydantic reports as unexpected (at any depth) and then validates
    strictly, so every required field, type, and cross-field invariant is still
    enforced: a genuinely malformed document still raises. It never mutates the
    model definitions, so the author path keeps its strict ``extra="forbid"``.

    Args:
        model_cls: The contract model to parse the document into.
        data: Raw JSON bytes or text of the stored document.

    Returns:
        The validated model and the tuple of dropped unknown field paths (empty
        when the document parsed strictly), so callers can log a forward-compat
        drop for operators.

    Raises:
        ValidationError: The document is malformed for a reason other than
            unknown extra fields (missing/invalid field or a broken invariant).
        ValueError: The document is not valid JSON.
    """
    raw = json.loads(data)
    dropped: list[tuple[str | int, ...]] = []
    while True:
        try:
            return model_cls.model_validate(raw), tuple(dropped)
        except ValidationError as exc:
            offenders = [
                tuple(error["loc"]) for error in exc.errors() if error["type"] == "extra_forbidden"
            ]
            removed_any = False
            for location in offenders:
                if _pop_location(raw, location):
                    dropped.append(location)
                    removed_any = True
            # No unknown-field cause we can prune (a real validation failure), or
            # every offending path was already removed by a parent drop: stop so a
            # genuine malformation surfaces instead of looping forever.
            if not removed_any:
                raise


def _pop_location(root: object, location: tuple[str | int, ...]) -> bool:
    """Remove one nested field named by a pydantic error ``loc``, if still present.

    Args:
        root: The mutable decoded JSON document.
        location: The ``loc`` path to the offending field.

    Returns:
        ``True`` when a field was removed, ``False`` when the path no longer
        resolves (a parent drop already pruned it).
    """
    parent: object = root
    for step in location[:-1]:
        # The decoded document is untyped by construction (it is pruned before
        # being validated into a model), so it is navigated as plain JSON
        # containers; the casts sit only at that raw boundary.
        if isinstance(parent, dict) and step in parent:
            parent = cast("dict[object, object]", parent)[step]
        elif isinstance(parent, list) and isinstance(step, int) and 0 <= step < len(parent):
            parent = parent[step]
        else:
            return False
    key = location[-1]
    if isinstance(parent, dict) and key in parent:
        del cast("dict[object, object]", parent)[key]
        return True
    return False


def _capability_declaration_sha256(capabilities: ModelCapabilities | None) -> Sha256:
    """Hash the authored catalog declaration without changing frozen capability identity.

    Default-holding fields are excluded so an engine release that adds a
    defaulted capability flag reproduces every existing declaration digest
    (and therefore every singleton ``exact_model_id``) unchanged. ``None``
    stays distinct from an all-default declaration.

    Args:
        capabilities: Existing authored capabilities, or ``None`` when undeclared.

    Returns:
        Digest used only by singleton gateway migration identity.
    """
    return sha256_json(
        None
        if capabilities is None
        else capabilities.model_dump(mode="json", by_alias=True, exclude_defaults=True)
    )


def _singleton_exact_model_id(
    *,
    connection_sha256: Sha256,
    provider_model: str,
    revision: str | None,
    capabilities_sha256: Sha256,
) -> ExactModelId:
    """Derive one conservative exact-model ID for a legacy catalog record.

    Args:
        connection_sha256: Normalized secret-free provider endpoint identity.
        provider_model: Exact provider model or deployment spelling.
        revision: Explicit provider revision when authored.
        capabilities_sha256: Full authored capability declaration digest.

    Returns:
        Content-addressed exact-model identifier.
    """
    digest = sha256_json(
        {
            "version": "gateway-singleton-exact-model-v1",
            "connection_sha256": connection_sha256,
            "provider_model": provider_model,
            "revision": revision,
            "capabilities_sha256": capabilities_sha256,
        }
    )
    return f"exact-{digest}"
