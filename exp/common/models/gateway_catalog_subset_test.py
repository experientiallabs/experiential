# Copyright (c) 2026 Experiential Labs. All rights reserved.
"""Narrowing a verified catalog to the pools a pinned revision routes to."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from exp.common.models.catalog import (
    BillingSource,
    ConnectionConfig,
    GatewayDeploymentMetadata,
    ModelCatalog,
    ModelRecord,
)
from exp.common.models.gateway_catalog import (
    SNAPSHOT_SCHEMA_VERSION,
    NormalizedGatewayCatalog,
    normalize_gateway_catalog,
)
from exp.common.models.gateway_catalog_subset import (
    narrow_model_catalog,
    narrow_normalized_catalog,
    reachable_pools,
)
from exp.common.models.gateway_chains import (
    GatewayDeploymentRung,
    GatewayModelChain,
    GatewayModelReferenceRung,
)
from exp.common.models.gateway_pools import GatewayEquivalenceCertification, GatewayPoolRecord
from exp.runtime.gateway.model_plan import _index_catalogs

_DIGEST = "a" * 64


def _certification(name: str) -> GatewayEquivalenceCertification:
    """A test equivalence certification named ``name``."""
    return GatewayEquivalenceCertification(
        certification_id=name,
        provenance="test exact-model evidence",
        evidence_sha256=_DIGEST,
        certified_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


def _authored() -> ModelCatalog:
    """Model a chains to c, c chains to a retired b; x and y are unrelated."""
    records = {
        "a1": ("p1", "a"),
        "a2": ("p1", "a"),
        "c1": ("p2", "c"),
        "x1": ("p3", "x"),
        "y1": ("p3", "y"),
    }
    return ModelCatalog(
        connections={
            "p1": ConnectionConfig(provider="openai"),
            "p2": ConnectionConfig(provider="anthropic"),
            "p3": ConnectionConfig(provider="openai"),
        },
        models={
            alias: ModelRecord(
                connection=connection,
                model=f"provider-{alias}",
                billing_source=BillingSource.CUSTOMER_MANAGED,
                gateway=GatewayDeploymentMetadata(exact_model_id=model),
            )
            for alias, (connection, model) in records.items()
        },
        gateway_pools={
            "pool-a": GatewayPoolRecord(
                exact_model_id="a", deployment_aliases=("a1", "a2"), equivalence=_certification("a")
            ),
        },
        gateway_model_chains={
            "a": GatewayModelChain(
                model_id="a",
                pool_id="pool-a",
                revision="parent",
                rungs=(
                    GatewayDeploymentRung(deployment_id="a1"),
                    GatewayModelReferenceRung(model_id="c"),
                    GatewayDeploymentRung(deployment_id="a2"),
                ),
            ),
            # c enters the retired b in turn, so the closure is transitive.
            "c": GatewayModelChain(
                model_id="c",
                pool_id="c1",
                revision="child",
                rungs=(
                    GatewayDeploymentRung(deployment_id="c1"),
                    GatewayModelReferenceRung(model_id="b"),
                ),
            ),
            "b": GatewayModelChain(
                model_id="b", pool_id="retired-b", revision="retired", available=False
            ),
        },
    )


def _pool_of(catalog: NormalizedGatewayCatalog, model_id: str) -> str:
    """The id of the one pool serving ``model_id``."""
    return next(pool.pool_id for pool in catalog.pools if pool.exact_model_id == model_id)


def test_narrowing_keeps_only_what_the_pool_reaches_under_the_full_identity() -> None:
    """A pool keeps its chain closure and answers with the full catalog's verified digest."""
    authored = _authored()
    full = normalize_gateway_catalog(authored)
    digest = full.identity_sha256()
    narrowed = narrow_normalized_catalog(full, pool_ids=("pool-a",), pinned_sha256=digest)

    assert {pool.pool_id for pool in narrowed.pools} == {"pool-a", _pool_of(full, "c")}
    assert {d.deployment_id for d in narrowed.deployments} == {"a1", "a2", "c1"}
    assert {chain.model_id for chain in narrowed.model_chains} == {"a", "b", "c"}
    assert narrowed.identity_sha256() == digest
    assert narrowed.schema_version == full.schema_version
    # The route index accepts it under the pinned revision without re-deriving.
    view = _index_catalogs({("rev-1", digest): narrowed})[("rev-1", digest)]
    assert set(view.pools) == {"pool-a", _pool_of(full, "c")}


def test_an_unrelated_singleton_keeps_only_itself() -> None:
    """A model with no chain reaches only its own pool."""
    full = normalize_gateway_catalog(_authored())
    pool_x = _pool_of(full, "x")
    pools, models = reachable_pools(full, (pool_x,))
    assert pools == {pool_x}
    assert models == {"x"}


def test_a_same_version_digest_mismatch_fails_closed() -> None:
    """A same-version catalog that does not reproduce its pin is refused."""
    full = normalize_gateway_catalog(_authored())
    with pytest.raises(ValueError, match="pinned digest"):
        narrow_normalized_catalog(full, pool_ids=("pool-a",), pinned_sha256="b" * 64)


def test_a_foreign_snapshot_is_narrowed_under_its_pinned_digest() -> None:
    """A cross-version snapshot is accepted under its pin and stays foreign."""
    full = normalize_gateway_catalog(_authored())
    foreign = full.model_copy(update={"schema_version": SNAPSHOT_SCHEMA_VERSION - 1})
    narrowed = narrow_normalized_catalog(foreign, pool_ids=("pool-a",), pinned_sha256="c" * 64)
    assert narrowed.schema_version == SNAPSHOT_SCHEMA_VERSION - 1
    assert narrowed.identity_sha256() == "c" * 64


def test_an_absent_pool_is_refused() -> None:
    """Narrowing to a pool the catalog lacks is refused."""
    full = normalize_gateway_catalog(_authored())
    with pytest.raises(ValueError, match="absent"):
        narrow_normalized_catalog(full, pool_ids=("missing",), pinned_sha256=full.identity_sha256())


def test_the_pinned_identity_never_serializes() -> None:
    """A narrowed catalog serializes as itself, so it can never be stored as the snapshot."""
    full = normalize_gateway_catalog(_authored())
    narrowed = narrow_normalized_catalog(
        full, pool_ids=("pool-a",), pinned_sha256=full.identity_sha256()
    )
    with pytest.raises(TypeError, match="never serialized"):
        narrowed.model_dump(mode="json")
    with pytest.raises(TypeError, match="never serialized"):
        narrowed.model_dump_json()


def test_the_authored_narrowing_matches_the_normalized_one() -> None:
    """The narrowed authored catalog normalizes to exactly the narrowed serving catalog."""
    authored = _authored()
    full = normalize_gateway_catalog(authored)
    narrowed = narrow_normalized_catalog(
        full, pool_ids=("pool-a",), pinned_sha256=full.identity_sha256()
    )
    narrowed_authored = narrow_model_catalog(authored, narrowed=narrowed)

    assert set(narrowed_authored.models) == {"a1", "a2", "c1"}
    assert set(narrowed_authored.connections) == {"p1", "p2"}
    assert set(narrowed_authored.gateway_model_chains) == {"a", "b", "c"}
    # Normalizing the narrowed authored catalog yields the same deployments,
    # pools and chains the narrowed normalized catalog serves.
    renormalized = normalize_gateway_catalog(narrowed_authored)
    assert renormalized.deployments == narrowed.deployments
    assert renormalized.pools == narrowed.pools
    assert renormalized.model_chains == narrowed.model_chains


def test_narrowed_chains_are_the_full_catalogs_restricted_to_kept_models() -> None:
    """Narrowing never invents a default chain the full catalog does not synthesize."""
    authored = _authored()
    full = normalize_gateway_catalog(authored)
    narrowed = narrow_normalized_catalog(
        full, pool_ids=("pool-a",), pinned_sha256=full.identity_sha256()
    )
    kept = {pool.exact_model_id for pool in narrowed.pools} | {
        chain.model_id for chain in narrowed.model_chains
    }
    full_chains = full.chains_by_model()
    assert narrowed.chains_by_model() == {m: full_chains[m] for m in kept if m in full_chains}


def test_a_model_with_two_pools_stays_unrouted_when_one_is_requested() -> None:
    """Two uncertified pools of one model have no default chain in full, nor narrowed."""
    authored = ModelCatalog(
        connections={"p": ConnectionConfig(provider="openai")},
        models={
            alias: ModelRecord(
                connection="p",
                model=f"provider-{alias}",
                billing_source=BillingSource.CUSTOMER_MANAGED,
                gateway=GatewayDeploymentMetadata(exact_model_id="twin"),
            )
            for alias in ("t1", "t2")
        },
    )
    full = normalize_gateway_catalog(authored)
    assert len(full.pools) == 2
    assert "twin" not in full.chains_by_model()
    narrowed = narrow_normalized_catalog(
        full, pool_ids=("t1",), pinned_sha256=full.identity_sha256()
    )
    assert {pool.pool_id for pool in narrowed.pools} == {"t1", "t2"}
    assert "twin" not in narrowed.chains_by_model()
