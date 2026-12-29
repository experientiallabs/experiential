# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Narrow one verified catalog to the pools a pinned alias revision can route to.

A hosted gateway serves alias revisions that pin an older whole-catalog
snapshot (a frozen named alias pins the snapshot that was current at its last
repoint). Serving such a revision used to keep the WHOLE old catalog (every
model, deployment and connection) alive to route one model, so each old
snapshot a worker was asked for cost a full catalog of memory.

:func:`narrow_normalized_catalog` keeps only what the requested pools can
reach: those pools, every model chain their models enter (through model
reference rungs, transitively), the pools of those chains, and the
deployments the kept pools name. The narrowed catalog keeps the FULL
catalog's identity: the full catalog is verified against the pinned digest
first (the same check the route index makes), and the narrowed catalog
answers :meth:`identity_sha256` with that verified digest, so the route index
accepts it under the pinned revision without re-deriving anything.

:func:`narrow_model_catalog` narrows the authored catalog the same way (the
runtime dispatch catalog reads deployment records and connections from it).
"""

from __future__ import annotations

from collections.abc import Collection
from typing import NoReturn

from pydantic import PrivateAttr

from exp.common.models.catalog import ModelCatalog
from exp.common.models.catalog_roles import ModelRoles
from exp.common.models.gateway_catalog import NormalizedGatewayCatalog, is_foreign_snapshot

_NOT_A_SNAPSHOT = "a narrowed gateway catalog is never serialized or stored as a snapshot"


class PinnedIdentityGatewayCatalog(NormalizedGatewayCatalog):
    """A narrowed catalog that answers with the verified identity of its full source.

    Built only by :func:`narrow_normalized_catalog`, which verifies the full
    catalog before attaching the identity. It refuses to serialize: its fields
    re-derive another digest, so a stored narrowed catalog would be a different
    snapshot published under this one's identity.
    """

    _pinned_identity: str = PrivateAttr()

    def identity_sha256(self) -> str:
        """Return the verified identity of the full catalog this was narrowed from."""
        return self._pinned_identity

    def model_dump(self, *args: object, **kwargs: object) -> NoReturn:
        """Refuse: a narrowed catalog is never a snapshot document."""
        raise TypeError(_NOT_A_SNAPSHOT)

    def model_dump_json(self, *args: object, **kwargs: object) -> NoReturn:
        """Refuse: a narrowed catalog is never a snapshot document."""
        raise TypeError(_NOT_A_SNAPSHOT)


def reachable_pools(
    catalog: NormalizedGatewayCatalog, pool_ids: Collection[str]
) -> tuple[frozenset[str], frozenset[str]]:
    """The pools and models a route through ``pool_ids`` can reach.

    A kept model keeps EVERY one of its pools, not only the one a route names,
    so ``chains_by_model`` over the narrowed catalog synthesizes exactly the
    default chains the full catalog does (a model with two pools and no
    authored chain stays unroutable rather than gaining a default).

    Args:
        catalog: The full normalized catalog.
        pool_ids: The pools the served alias revisions target.

    Returns:
        The reachable pool ids and the chain model ids they enter.

    Raises:
        ValueError: A requested pool is absent from the catalog.
    """
    pools = {pool.pool_id: pool for pool in catalog.pools}
    missing = sorted(set(pool_ids) - pools.keys())
    if missing:
        raise ValueError(f"requested pools are absent from the catalog: {missing}")
    chains = catalog.chains_by_model()
    pools_of: dict[str, list[str]] = {}
    for pool in catalog.pools:
        pools_of.setdefault(pool.exact_model_id, []).append(pool.pool_id)
    kept_pools = set(pool_ids)
    kept_models: set[str] = set()
    pending = [pools[pool_id].exact_model_id for pool_id in pool_ids]
    while pending:
        model_id = pending.pop()
        if model_id in kept_models:
            continue
        kept_models.add(model_id)
        kept_pools.update(pools_of.get(model_id, ()))
        chain = chains.get(model_id)
        if chain is None:
            continue
        if chain.pool_id in pools:
            kept_pools.add(chain.pool_id)
        pending.extend(rung.model_id for rung in chain.rungs if rung.kind == "model")
    return frozenset(kept_pools), frozenset(kept_models)


def narrow_normalized_catalog(
    catalog: NormalizedGatewayCatalog,
    *,
    pool_ids: Collection[str],
    pinned_sha256: str,
) -> PinnedIdentityGatewayCatalog:
    """Verify ``catalog`` against its pinned digest, then keep only what ``pool_ids`` reach.

    A same-version catalog must reproduce ``pinned_sha256`` exactly, as the
    route index requires; a cross-version (foreign) snapshot is accepted under
    its pinned digest, as the route index accepts it. The result keeps the
    source's ``schema_version``, so a foreign snapshot stays foreign.

    Args:
        catalog: The full normalized catalog read for one pinned revision.
        pool_ids: The pools the served alias revisions on this digest target.
        pinned_sha256: The digest the alias revisions pin.

    Returns:
        The narrowed catalog, answering with ``pinned_sha256`` as its identity.

    Raises:
        ValueError: A same-version catalog does not match ``pinned_sha256``, or
            a requested pool is absent.
    """
    if not is_foreign_snapshot(catalog) and catalog.identity_sha256() != pinned_sha256:
        raise ValueError("catalog does not match its pinned digest")
    kept_pools, kept_models = reachable_pools(catalog, pool_ids)
    pools = tuple(pool for pool in catalog.pools if pool.pool_id in kept_pools)
    deployment_ids = {deployment_id for pool in pools for deployment_id in pool.deployment_ids}
    narrowed = PinnedIdentityGatewayCatalog(
        schema_version=catalog.schema_version,
        deployments=tuple(
            deployment
            for deployment in catalog.deployments
            if deployment.deployment_id in deployment_ids
        ),
        pools=pools,
        model_chains=tuple(
            chain for chain in catalog.model_chains if chain.model_id in kept_models
        ),
    )
    narrowed._pinned_identity = pinned_sha256
    return narrowed


def narrow_model_catalog(
    authored: ModelCatalog, *, narrowed: NormalizedGatewayCatalog
) -> ModelCatalog:
    """Keep the authored records and connections a narrowed catalog's deployments use.

    Roles are dropped: they name local project assignments, never a gateway
    route, and their candidates may name aliases outside the narrowed set.

    Args:
        authored: The full authored catalog the normalized catalog was derived from.
        narrowed: The result of :func:`narrow_normalized_catalog` for it.

    Returns:
        A validated authored catalog holding only the narrowed deployments' aliases.
    """
    aliases = {deployment.source_alias for deployment in narrowed.deployments}
    models = {alias: record for alias, record in authored.models.items() if alias in aliases}
    connections = {record.connection for record in models.values()}
    pool_ids = {pool.pool_id for pool in narrowed.pools}
    chain_models = {chain.model_id for chain in narrowed.model_chains}
    return ModelCatalog(
        schema_version=authored.schema_version,
        connections={
            name: config for name, config in authored.connections.items() if name in connections
        },
        models=models,
        gateway_pools={
            pool_id: record
            for pool_id, record in authored.gateway_pools.items()
            if pool_id in pool_ids
        },
        gateway_model_chains={
            model_id: chain
            for model_id, chain in authored.gateway_model_chains.items()
            if model_id in chain_models
        },
        roles=ModelRoles(),
    )
