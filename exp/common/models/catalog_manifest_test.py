"""Tests for the per-model catalog artifact and manifest reader."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from exp.common.core.artifacts import ArtifactInput, canonical_json_bytes, sha256_json
from exp.common.models import catalog_manifest
from exp.common.models.artifact_error_display import fingerprint
from exp.common.models.catalog import (
    BillingSource,
    ConnectionConfig,
    GatewayDeploymentMetadata,
    GatewayTokenPrices,
    ModelCatalog,
    ModelRecord,
    SFTModelProvenance,
)
from exp.common.models.catalog_manifest import (
    MANIFEST_READER_VERSION,
    ArtifactDependency,
    CatalogManifest,
    LoadedModelArtifact,
    ManifestEntry,
    ModelArtifact,
    ModelArtifactError,
    ParsedArtifactCache,
    assemble_manifest_catalog,
    model_artifact_sha256,
    read_catalog_manifest,
    read_model_artifact,
)
from exp.common.models.gateway_catalog import SNAPSHOT_SCHEMA_VERSION, normalize_gateway_catalog
from exp.common.models.gateway_chains import (
    GatewayDeploymentRung,
    GatewayModelChain,
    GatewayModelReferenceRung,
)
from exp.common.models.gateway_pools import GatewayEquivalenceCertification, GatewayPoolRecord
from exp.common.models.model import ModelCapabilities, ModelSnapshot

_DIGEST = "a" * 64


def _catalog() -> ModelCatalog:
    """Two connections, a certified two-lane pool chained into a singleton model."""
    certification = GatewayEquivalenceCertification(
        certification_id="cert",
        provenance="operator comparison",
        evidence_sha256=_DIGEST,
        certified_at=datetime(2026, 9, 1, tzinfo=UTC),
    )
    return ModelCatalog(
        connections={
            "openai": ConnectionConfig(provider="openai"),
            "local": ConnectionConfig(
                provider="openai-compatible", base_url="https://local.example.test/v1"
            ),
        },
        models={
            "big-1": ModelRecord(
                connection="openai",
                model="big",
                billing_source=BillingSource.HOST_MANAGED,
                gateway=GatewayDeploymentMetadata(
                    exact_model_id="big",
                    prices=GatewayTokenPrices(
                        input_nano_usd_per_million_tokens=100,
                        output_nano_usd_per_million_tokens=400,
                    ),
                ),
            ),
            "big-2": ModelRecord(
                connection="local",
                model="big-local",
                billing_source=BillingSource.CUSTOMER_MANAGED,
                capabilities=ModelCapabilities(),
                gateway=GatewayDeploymentMetadata(exact_model_id="big"),
            ),
            "small-1": ModelRecord(
                connection="openai",
                model="small",
                billing_source=BillingSource.CUSTOMER_MANAGED,
                gateway=GatewayDeploymentMetadata(exact_model_id="small"),
            ),
        },
        gateway_pools={
            "pool-big": GatewayPoolRecord(
                exact_model_id="big",
                deployment_aliases=("big-1", "big-2"),
                equivalence=certification,
            ),
        },
        gateway_model_chains={
            "big": GatewayModelChain(
                model_id="big",
                pool_id="pool-big",
                revision="r1",
                rungs=(
                    GatewayDeploymentRung(deployment_id="big-1"),
                    GatewayModelReferenceRung(model_id="small"),
                    GatewayDeploymentRung(deployment_id="big-2"),
                ),
            ),
            "small": GatewayModelChain(
                model_id="small",
                pool_id="small-1",
                revision="r1",
                rungs=(GatewayDeploymentRung(deployment_id="small-1"),),
            ),
        },
    )


def _split(catalog: ModelCatalog) -> tuple[CatalogManifest, dict[str, bytes]]:
    """Test-local writer: one artifact per model, dependencies in topological order."""
    document = catalog.model_dump(mode="json", by_alias=True)
    slices: dict[str, dict[str, Any]] = {}

    def slice_for(model_id: str) -> dict[str, Any]:
        return slices.setdefault(
            model_id,
            {"connections": {}, "models": {}, "gateway_pools": {}, "gateway_model_chains": {}},
        )

    for pool_id, pool in document["gateway_pools"].items():
        part = slice_for(pool["exact_model_id"])
        part["gateway_pools"][pool_id] = pool
        for alias in pool["deployment_aliases"]:
            record = document["models"][alias]
            part["models"][alias] = record
            connection = record["connection"]
            part["connections"][connection] = document["connections"][connection]
    pooled = {a for p in document["gateway_pools"].values() for a in p["deployment_aliases"]}
    for alias, record in document["models"].items():
        if alias in pooled:
            continue
        gateway = record.get("gateway") or {}
        part = slice_for(gateway.get("exact_model_id") or alias)
        part["models"][alias] = record
        part["connections"][record["connection"]] = document["connections"][record["connection"]]
    for chain_id, chain in document["gateway_model_chains"].items():
        slice_for(chain_id)["gateway_model_chains"][chain_id] = chain
    references = {
        model_id: sorted(
            rung["model_id"]
            for chain in part["gateway_model_chains"].values()
            for rung in chain["rungs"]
            if rung["kind"] == "model"
        )
        for model_id, part in slices.items()
    }
    hashes: dict[str, str] = {}
    blobs: dict[str, bytes] = {}
    while len(hashes) < len(slices):
        for model_id in sorted(slices):
            if model_id in hashes or any(dep not in hashes for dep in references[model_id]):
                continue
            body = {
                "artifact_schema_version": 1,
                "model_id": model_id,
                "required_to_serve": ["model_chains"] if references[model_id] else [],
                "dependencies": [
                    {"kind": "model", "key": dep, "sha256": hashes[dep]}
                    for dep in references[model_id]
                ],
                **slices[model_id],
            }
            data = canonical_json_bytes(body)
            hashes[model_id] = model_artifact_sha256(data)
            blobs[hashes[model_id]] = data
    manifest = CatalogManifest(
        manifest_version=1,
        catalog_schema_version=catalog.schema_version,
        snapshot_schema_version=SNAPSHOT_SCHEMA_VERSION,
        catalog_sha256=normalize_gateway_catalog(catalog).identity_sha256(),
        entries=tuple(
            ManifestEntry(model_id=model_id, artifact_sha256=sha)
            for model_id, sha in sorted(hashes.items())
        ),
    )
    return manifest, blobs


def _load_all(blobs: dict[str, bytes]) -> dict[str, LoadedModelArtifact]:
    return {sha: read_model_artifact(data, artifact_sha256=sha) for sha, data in blobs.items()}


def _rewrite(data: bytes, **changes: object) -> tuple[str, bytes]:
    body = json.loads(data)
    body.update(changes)
    rewritten = canonical_json_bytes(body)
    return model_artifact_sha256(rewritten), rewritten


def test_reader_capability_is_advertised() -> None:
    assert MANIFEST_READER_VERSION == 1


def test_manifest_serves_identically_to_the_whole_document() -> None:
    whole = _catalog()
    manifest, blobs = _split(whole)
    assembled = assemble_manifest_catalog(manifest, _load_all(blobs))
    assert assembled.refusals == ()
    assert assembled.served_model_ids == ("big", "small")
    assert assembled.manifest_version == 1
    assert assembled.catalog == whole
    assert assembled.catalog is not None
    identity = normalize_gateway_catalog(assembled.catalog).identity_sha256()
    assert identity == normalize_gateway_catalog(whole).identity_sha256()
    assert identity == manifest.catalog_sha256


def test_manifest_round_trips_through_the_reader() -> None:
    manifest, _ = _split(_catalog())
    data = canonical_json_bytes(manifest)
    assert read_catalog_manifest(data) == manifest
    extended = json.loads(data)
    extended["future_field"] = 1
    assert read_catalog_manifest(json.dumps(extended)) == manifest
    extended["manifest_schema_version"] = 2
    with pytest.raises(ValueError, match="schema 2"):
        read_catalog_manifest(json.dumps(extended))


def test_digest_is_checked_on_the_stored_bytes_before_anything_else() -> None:
    _, blobs = _split(_catalog())
    sha, data = next(iter(blobs.items()))
    with pytest.raises(ModelArtifactError) as raised:
        read_model_artifact(data + b" ", artifact_sha256=sha)
    assert raised.value.reason == "digest_mismatch"
    garbage = b"not json"
    with pytest.raises(ModelArtifactError) as raised:
        read_model_artifact(garbage, artifact_sha256=model_artifact_sha256(garbage))
    assert raised.value.reason == "unreadable"


def test_unknown_required_feature_is_refused_but_unknown_optional_field_is_dropped() -> None:
    _, blobs = _split(_catalog())
    data = next(iter(blobs.values()))
    sha, required = _rewrite(data, required_to_serve=["model_chains", "flex_prices"])
    with pytest.raises(ModelArtifactError) as raised:
        read_model_artifact(required, artifact_sha256=sha)
    assert raised.value.reason == "unknown_required_feature"
    # An unknown feature name is artifact-authored: named by hash and length only.
    assert "flex_prices" not in raised.value.detail
    assert "<sha256:" in raised.value.detail
    sha, optional = _rewrite(data, future_hint={"x": 1})
    loaded = read_model_artifact(optional, artifact_sha256=sha)
    assert loaded.dropped_fields == (("future_hint",),)


def test_unsupported_schema_is_refused() -> None:
    _, blobs = _split(_catalog())
    data = next(iter(blobs.values()))
    for version in (2, "1", True):
        sha, rewritten = _rewrite(data, artifact_schema_version=version)
        with pytest.raises(ModelArtifactError) as raised:
            read_model_artifact(rewritten, artifact_sha256=sha)
        assert raised.value.reason == "unsupported_schema"


def test_artifact_must_declare_every_chain_reference_and_carry_its_connections() -> None:
    whole = _catalog()
    with pytest.raises(ValidationError, match="without declaring"):
        ModelArtifact(
            artifact_schema_version=1,
            model_id="big",
            connections=dict(whole.connections),
            models={k: v for k, v in whole.models.items() if k.startswith("big")},
            gateway_model_chains={"big": whole.gateway_model_chains["big"]},
        )
    with pytest.raises(ValidationError, match="does not carry"):
        ModelArtifact(
            artifact_schema_version=1,
            model_id="small",
            connections={},
            models={"small-1": whole.models["small-1"]},
        )
    with pytest.raises(ValidationError, match="unique"):
        ModelArtifact(
            artifact_schema_version=1,
            model_id="x",
            connections={},
            models={},
            dependencies=(
                ArtifactDependency(kind="card", key="k", sha256=_DIGEST),
                ArtifactDependency(kind="card", key="k", sha256="b" * 64),
            ),
        )


def test_dependency_mismatch_and_refused_dependencies_close_over_dependents() -> None:
    manifest, blobs = _split(_catalog())
    hashes = {entry.model_id: entry.artifact_sha256 for entry in manifest.entries}
    # A newer "small" at a hash "big" was not compiled against: big is refused.
    sha, newer_small = _rewrite(
        blobs[hashes["small"]], dependencies=[{"kind": "card", "key": "c", "sha256": _DIGEST}]
    )
    blobs[sha] = newer_small
    moved = manifest.model_copy(
        update={
            "entries": (
                ManifestEntry(model_id="big", artifact_sha256=hashes["big"]),
                ManifestEntry(model_id="small", artifact_sha256=sha),
            )
        }
    )
    result = assemble_manifest_catalog(moved, _load_all(blobs))
    assert [(r.model_id, r.reason) for r in result.refusals] == [("big", "dependency_mismatch")]
    assert result.served_model_ids == ("small",)
    # "small" missing: refused itself, and "big" (which depends on it) too.
    missing = {k: v for k, v in _load_all(blobs).items() if k != hashes["small"]}
    result = assemble_manifest_catalog(manifest, missing)
    assert [(r.model_id, r.reason) for r in result.refusals] == [
        ("big", "dependency_refused"),
        ("small", "missing_bytes"),
    ]
    assert result.catalog is None


def test_model_mismatch_and_conflicts_refuse_every_claimant() -> None:
    manifest, blobs = _split(_catalog())
    hashes = {entry.model_id: entry.artifact_sha256 for entry in manifest.entries}
    loaded = _load_all(blobs)
    swapped = manifest.model_copy(
        update={"entries": (ManifestEntry(model_id="small", artifact_sha256=hashes["big"]),)}
    )
    result = assemble_manifest_catalog(swapped, loaded)
    assert [r.reason for r in result.refusals] == ["model_mismatch"]
    # A third model carrying "openai" defined differently: every artifact
    # defining that connection is refused (big also needs small, which it
    # would lose anyway), and nothing else is picked arbitrarily.
    third = {
        "artifact_schema_version": 1,
        "model_id": "third",
        "connections": {"openai": {"provider": "anthropic"}},
        "models": {
            "third-1": {
                "connection": "openai",
                "model": "third",
                "billing_source": "customer_managed",
                "gateway": {"exact_model_id": "third"},
            }
        },
    }
    data = canonical_json_bytes(third)
    sha = model_artifact_sha256(data)
    loaded[sha] = read_model_artifact(data, artifact_sha256=sha)
    conflicting = manifest.model_copy(
        update={
            "entries": (*manifest.entries, ManifestEntry(model_id="third", artifact_sha256=sha))
        }
    )
    result = assemble_manifest_catalog(conflicting, loaded)
    assert {(r.model_id, r.reason) for r in result.refusals} == {
        ("big", "connection_conflict"),
        ("small", "connection_conflict"),
        ("third", "connection_conflict"),
    }
    assert result.catalog is None
    # Two artifacts claiming one deployment alias: both refused.
    other = json.loads(blobs[hashes["small"]])
    other["model_id"] = "other"
    other["gateway_model_chains"] = {}
    other["gateway_pools"] = {}
    other["models"]["small-1"]["gateway"]["exact_model_id"] = "other"
    data = canonical_json_bytes(other)
    sha = model_artifact_sha256(data)
    loaded = _load_all(blobs)
    loaded[sha] = read_model_artifact(data, artifact_sha256=sha)
    duplicated = manifest.model_copy(
        update={
            "entries": (*manifest.entries, ManifestEntry(model_id="other", artifact_sha256=sha))
        }
    )
    result = assemble_manifest_catalog(duplicated, loaded)
    reasons = {(r.model_id, r.reason) for r in result.refusals}
    assert ("other", "deployment_conflict") in reasons
    assert ("small", "deployment_conflict") in reasons
    assert ("big", "dependency_refused") in reasons


def test_cache_shares_unchanged_artifacts_across_manifest_versions() -> None:
    whole = _catalog()
    first, blobs = _split(whole)
    cache = ParsedArtifactCache()
    for entry in first.entries:
        cache.load(entry.artifact_sha256, blobs[entry.artifact_sha256])
    hashes = {entry.model_id: entry.artifact_sha256 for entry in first.entries}
    kept = cache.get(hashes["small"])
    repriced = whole.model_copy(
        update={
            "models": {
                **whole.models,
                "big-1": whole.models["big-1"].model_copy(
                    update={
                        "gateway": GatewayDeploymentMetadata(
                            exact_model_id="big",
                            prices=GatewayTokenPrices(
                                input_nano_usd_per_million_tokens=200,
                                output_nano_usd_per_million_tokens=400,
                            ),
                        )
                    }
                ),
            }
        }
    )
    second, second_blobs = _split(repriced)
    second = second.model_copy(update={"manifest_version": 2})
    new_hashes = {entry.model_id: entry.artifact_sha256 for entry in second.entries}
    assert new_hashes["small"] == hashes["small"]
    assert new_hashes["big"] != hashes["big"]
    parsed = 0
    for entry in second.entries:
        if entry.artifact_sha256 not in cache:
            parsed += 1
        cache.load(entry.artifact_sha256, second_blobs[entry.artifact_sha256])
    assert parsed == 1
    assert cache.get(hashes["small"]) is kept
    shared: dict[str, LoadedModelArtifact] = {}
    for entry in second.entries:
        item = cache.get(entry.artifact_sha256)
        assert item is not None
        shared[entry.artifact_sha256] = item
    assembled = assemble_manifest_catalog(second, shared)
    assert assembled.catalog == repriced
    assert len(cache) == 3
    assert cache.retain(new_hashes.values()) == 1
    assert hashes["big"] not in cache
    assert len(cache) == 2


def _artifact_entry(body: dict[str, Any]) -> tuple[str, LoadedModelArtifact]:
    """Encode one hand-written artifact and return its hash and verified parse."""
    data = canonical_json_bytes(body)
    sha = model_artifact_sha256(data)
    return sha, read_model_artifact(data, artifact_sha256=sha)


def _with_entries(
    manifest: CatalogManifest, loaded: dict[str, LoadedModelArtifact], **extra: str
) -> CatalogManifest:
    """The manifest plus one entry per ``model_id=sha`` keyword."""
    added = tuple(ManifestEntry(model_id=k, artifact_sha256=v) for k, v in extra.items())
    assert all(v in loaded for v in extra.values())
    return manifest.model_copy(update={"entries": (*manifest.entries, *added)})


def test_cache_rehashes_the_bytes_in_hand_even_for_a_cached_hash() -> None:
    _, blobs = _split(_catalog())
    sha, data = next(iter(blobs.items()))
    cache = ParsedArtifactCache()
    cache.load(sha, data)
    with pytest.raises(ModelArtifactError) as raised:
        cache.load(sha, data + b" ")
    assert raised.value.reason == "digest_mismatch"


def test_manifest_schema_marker_must_be_an_integer() -> None:
    manifest, _ = _split(_catalog())
    body = json.loads(canonical_json_bytes(manifest))
    for marker in (True, 1.0, "1"):
        body["manifest_schema_version"] = marker
        with pytest.raises(ValueError, match="not readable"):
            read_catalog_manifest(json.dumps(body))


def test_manifest_without_a_schema_marker_is_refused() -> None:
    """An unversioned document never falls through to the version-1 parser."""
    manifest, _ = _split(_catalog())
    body = json.loads(canonical_json_bytes(manifest))
    del body["manifest_schema_version"]
    with pytest.raises(ValueError, match="no manifest_schema_version"):
        read_catalog_manifest(json.dumps(body))


def test_artifact_must_serve_only_its_declared_model() -> None:
    manifest, blobs = _split(_catalog())
    hashes = {entry.model_id: entry.artifact_sha256 for entry in manifest.entries}
    loaded = _load_all(blobs)
    # The wrapper and entry say "renamed" but the body still serves "small".
    body = json.loads(blobs[hashes["small"]])
    body["model_id"] = "renamed"
    renamed_sha, renamed = _artifact_entry(body)
    loaded[renamed_sha] = renamed
    empty_sha, empty = _artifact_entry(
        {"artifact_schema_version": 1, "model_id": "empty", "connections": {}, "models": {}}
    )
    loaded[empty_sha] = empty
    result = assemble_manifest_catalog(
        _with_entries(manifest, loaded, renamed=renamed_sha, empty=empty_sha), loaded
    )
    refusals = {r.model_id: (r.reason, r.detail) for r in result.refusals}
    assert refusals["renamed"] == ("model_mismatch", "artifact carries other models: 'small'")
    assert refusals["empty"][0] == "model_mismatch"
    assert result.served_model_ids == ("big", "small")


def test_a_catalog_invalid_artifact_is_refused_and_the_rest_still_serve() -> None:
    manifest, blobs = _split(_catalog())
    hashes = {entry.model_id: entry.artifact_sha256 for entry in manifest.entries}
    loaded = _load_all(blobs)
    # A chain naming a pool the artifact does not carry.
    broken_chain_sha, broken_chain = _artifact_entry(
        {
            "artifact_schema_version": 1,
            "model_id": "lost",
            "connections": {"openai": {"provider": "openai"}},
            "models": {
                "lost-1": {
                    "connection": "openai",
                    "model": "lost",
                    "billing_source": "customer_managed",
                    "gateway": {"exact_model_id": "lost"},
                }
            },
            "gateway_model_chains": {
                "lost": {
                    "model_id": "lost",
                    "pool_id": "pool-missing",
                    "revision": "r1",
                    "rungs": [{"kind": "deployment", "deployment_id": "lost-1"}],
                }
            },
        }
    )
    loaded[broken_chain_sha] = broken_chain
    # An explicit-capability provider without capabilities.
    no_caps_sha, no_caps = _artifact_entry(
        {
            "artifact_schema_version": 1,
            "model_id": "bare",
            "connections": {
                "bare-local": {
                    "provider": "openai-compatible",
                    "base_url": "https://bare.example.test/v1",
                }
            },
            "models": {
                "bare": {
                    "connection": "bare-local",
                    "model": "bare",
                    "billing_source": "customer_managed",
                }
            },
        }
    )
    loaded[no_caps_sha] = no_caps
    # A model whose chain enters the broken one is refused as its dependent.
    rider_sha, rider = _artifact_entry(
        {
            "artifact_schema_version": 1,
            "model_id": "rider",
            "required_to_serve": ["model_chains"],
            "dependencies": [{"kind": "model", "key": "lost", "sha256": broken_chain_sha}],
            "connections": {"openai": {"provider": "openai"}},
            "models": {
                "rider-1": {
                    "connection": "openai",
                    "model": "rider",
                    "billing_source": "customer_managed",
                    "gateway": {"exact_model_id": "rider"},
                }
            },
            "gateway_model_chains": {
                "rider": {
                    "model_id": "rider",
                    "pool_id": "rider-1",
                    "revision": "r1",
                    "rungs": [
                        {"kind": "deployment", "deployment_id": "rider-1"},
                        {"kind": "model", "model_id": "lost"},
                    ],
                }
            },
        }
    )
    loaded[rider_sha] = rider
    result = assemble_manifest_catalog(
        _with_entries(manifest, loaded, lost=broken_chain_sha, bare=no_caps_sha, rider=rider_sha),
        loaded,
    )
    assert {(r.model_id, r.reason) for r in result.refusals} == {
        ("bare", "invalid_artifact"),
        ("lost", "invalid_artifact"),
        ("rider", "dependency_refused"),
    }
    assert result.served_model_ids == ("big", "small")
    assert result.catalog == _catalog()
    assert hashes["big"] in loaded


def test_micro_usd_prices_and_schema_are_refused_not_served_unpriced() -> None:
    manifest, blobs = _split(_catalog())
    hashes = {entry.model_id: entry.artifact_sha256 for entry in manifest.entries}
    body = json.loads(blobs[hashes["big"]])
    body["models"]["big-1"]["gateway"]["prices"] = {
        "input_micro_usd_per_million_tokens": 1,
        "output_micro_usd_per_million_tokens": 4,
    }
    data = canonical_json_bytes(body)
    with pytest.raises(ModelArtifactError) as raised:
        read_model_artifact(data, artifact_sha256=model_artifact_sha256(data))
    assert raised.value.reason == "unreadable"
    assert "nano-USD" in raised.value.detail
    document = json.loads(canonical_json_bytes(manifest))
    document["catalog_schema_version"] = 2
    with pytest.raises(ValueError, match="does not validate"):
        read_catalog_manifest(json.dumps(document))


def test_a_chain_only_artifact_without_a_pool_is_refused_alone() -> None:
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)
    sha, ghost = _artifact_entry(
        {
            "artifact_schema_version": 1,
            "model_id": "ghost",
            "connections": {},
            "models": {},
            "gateway_model_chains": {
                "ghost": {
                    "model_id": "ghost",
                    "pool_id": "pool-ghost",
                    "revision": "r1",
                    "rungs": [{"kind": "deployment", "deployment_id": "ghost-1"}],
                }
            },
        }
    )
    loaded[sha] = ghost
    unavailable_sha, unavailable = _artifact_entry(
        {
            "artifact_schema_version": 1,
            "model_id": "off",
            "connections": {},
            "models": {},
            "gateway_model_chains": {
                "off": {
                    "model_id": "off",
                    "pool_id": "pool-off",
                    "revision": "r1",
                    "available": False,
                    "rungs": [],
                }
            },
        }
    )
    loaded[unavailable_sha] = unavailable
    result = assemble_manifest_catalog(
        _with_entries(manifest, loaded, ghost=sha, off=unavailable_sha), loaded
    )
    assert [(r.model_id, r.reason) for r in result.refusals] == [("ghost", "invalid_artifact")]
    assert result.served_model_ids == ("big", "off", "small")


def test_cache_is_bounded_without_retain() -> None:
    _, blobs = _split(_catalog())
    cache = ParsedArtifactCache(maximum=1)
    for sha, data in blobs.items():
        cache.load(sha, data)
    assert len(cache) == 1


def _off_chain_naming(pool_id: str) -> tuple[str, LoadedModelArtifact]:
    """An unavailable, rung-less chain for model "off" naming ``pool_id``."""
    return _artifact_entry(
        {
            "artifact_schema_version": 1,
            "model_id": "off",
            "connections": {},
            "models": {},
            "gateway_model_chains": {
                "off": {
                    "model_id": "off",
                    "pool_id": pool_id,
                    "revision": "r1",
                    "available": False,
                    "rungs": [],
                }
            },
        }
    )


def test_a_chain_naming_another_models_singleton_pool_is_refused_alone() -> None:
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)
    sha, off = _off_chain_naming("small-1")
    loaded[sha] = off
    result = assemble_manifest_catalog(_with_entries(manifest, loaded, off=sha), loaded)
    assert [(r.model_id, r.reason) for r in result.refusals] == [("off", "pool_conflict")]
    assert result.served_model_ids == ("big", "small")
    assert result.catalog == _catalog()


def test_survivors_that_clash_only_together_are_admitted_one_at_a_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the up-front conflict pass disabled, the incremental admission still
    refuses only the clashing artifact instead of aborting the manifest."""
    monkeypatch.setattr(catalog_manifest, "_conflict_round", lambda *_: False)
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)
    sha, off = _off_chain_naming("small-1")
    loaded[sha] = off
    result = assemble_manifest_catalog(_with_entries(manifest, loaded, off=sha), loaded)
    assert [(r.model_id, r.reason) for r in result.refusals] == [("off", "invalid_artifact")]
    assert result.served_model_ids == ("big", "small")
    assert result.catalog == _catalog()


def test_an_artifact_normalization_drops_entirely_is_refused() -> None:
    """An artifact carrying only an SFT sampling handle on an excluded provider
    is never acknowledged as served: normalization would leave nothing to route."""
    handle = "tinker://sampling-handle"
    provenance = SFTModelProvenance(
        source_dataset=ArtifactInput(artifact_id="dataset", sha256="a" * 64),
        optimization_config=ArtifactInput(artifact_id="config", sha256="b" * 64),
        training_spec_sha256="c" * 64,
        run_id="run",
        model_id="model",
        model_sha256="d" * 64,
        result_id="result",
        result_sha256="e" * 64,
        base_model=ModelSnapshot(
            provider="tinker",
            model_id="base-model",
            billing_source=BillingSource.HOST_MANAGED,
            capabilities_sha256="f" * 64,
            connection_sha256="0" * 64,
        ),
        connection_config_sha256="1" * 64,
        sampling_handle_sha256=sha256_json({"sampling_handle": handle}),
    )
    artifact = ModelArtifact(
        artifact_schema_version=1,
        model_id="fine-tuned",
        connections={"tinker": ConnectionConfig(provider="tinker")},
        models={
            "fine-tuned": ModelRecord(
                connection="tinker",
                model=handle,
                billing_source=BillingSource.HOST_MANAGED,
                sft_provenance=provenance,
            )
        },
    )
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)
    sha, tuned = _artifact_entry(artifact.model_dump(mode="json", by_alias=True))
    loaded[sha] = tuned
    result = assemble_manifest_catalog(
        _with_entries(manifest, loaded, **{"fine-tuned": sha}), loaded
    )
    assert [(r.model_id, r.reason) for r in result.refusals] == [("fine-tuned", "invalid_artifact")]
    assert result.served_model_ids == ("big", "small")


def _serving_artifact(model_id: str, *, chain_to: tuple[str, str] | None = None) -> dict[str, Any]:
    """One deployment of ``model_id`` with its chain, optionally entering another model."""
    rungs: list[dict[str, str]] = [{"kind": "deployment", "deployment_id": f"{model_id}-1"}]
    dependencies: list[dict[str, str]] = []
    if chain_to is not None:
        rungs.append({"kind": "model", "model_id": chain_to[0]})
        dependencies.append({"kind": "model", "key": chain_to[0], "sha256": chain_to[1]})
    return {
        "artifact_schema_version": 1,
        "model_id": model_id,
        "required_to_serve": ["model_chains"],
        "dependencies": dependencies,
        "connections": {"openai": {"provider": "openai"}},
        "models": {
            f"{model_id}-1": {
                "connection": "openai",
                "model": model_id,
                "billing_source": "customer_managed",
                "gateway": {"exact_model_id": model_id},
            }
        },
        "gateway_model_chains": {
            model_id: {
                "model_id": model_id,
                "pool_id": f"{model_id}-1",
                "revision": "r1",
                "rungs": rungs,
            }
        },
    }


def _unavailable_chain(model_id: str, pool_id: str) -> dict[str, Any]:
    """A chain-only artifact marking ``model_id`` unavailable under ``pool_id``."""
    return {
        "artifact_schema_version": 1,
        "model_id": model_id,
        "connections": {},
        "models": {},
        "gateway_model_chains": {
            model_id: {
                "model_id": model_id,
                "pool_id": pool_id,
                "revision": "r1",
                "available": False,
                "rungs": [],
            }
        },
    }


def test_admission_takes_one_artifact_at_a_time_and_keeps_the_serving_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A serving model waiting on a chain-only dependency is admitted before an
    unrelated chain-only sibling that clashes with it, so the sibling is refused."""
    monkeypatch.setattr(catalog_manifest, "_conflict_round", lambda *_: False)
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)
    gate_sha, gate = _artifact_entry(_unavailable_chain("gate", "pool-gate"))
    serving_sha, serving = _artifact_entry(_serving_artifact("srv", chain_to=("gate", gate_sha)))
    sibling_sha, sibling = _artifact_entry(_unavailable_chain("aaa", "srv-1"))
    loaded.update({gate_sha: gate, serving_sha: serving, sibling_sha: sibling})
    cut = _with_entries(manifest, loaded, gate=gate_sha, srv=serving_sha, aaa=sibling_sha)
    result = assemble_manifest_catalog(cut, loaded)
    assert [(r.model_id, r.reason) for r in result.refusals] == [("aaa", "invalid_artifact")]
    assert result.served_model_ids == ("big", "gate", "small", "srv")


def test_a_training_handle_alias_claims_no_pool_id() -> None:
    """Normalization makes no singleton pool for an SFT sampling handle, so its
    alias may equal another model's pool id without a conflict."""
    whole = _catalog()
    handle = "tinker://sampling-handle"
    body = _serving_artifact("mixed")
    body["connections"]["tinker"] = {"provider": "tinker"}
    tuned = ModelRecord(
        connection="tinker",
        model=handle,
        billing_source=BillingSource.HOST_MANAGED,
        sft_provenance=SFTModelProvenance(
            source_dataset=ArtifactInput(artifact_id="dataset", sha256="a" * 64),
            optimization_config=ArtifactInput(artifact_id="config", sha256="b" * 64),
            training_spec_sha256="c" * 64,
            run_id="run",
            model_id="model",
            model_sha256="d" * 64,
            result_id="result",
            result_sha256="e" * 64,
            base_model=ModelSnapshot(
                provider="tinker",
                model_id="base-model",
                billing_source=BillingSource.HOST_MANAGED,
                capabilities_sha256="f" * 64,
                connection_sha256="0" * 64,
            ),
            connection_config_sha256="1" * 64,
            sampling_handle_sha256=sha256_json({"sampling_handle": handle}),
        ),
        gateway=GatewayDeploymentMetadata(exact_model_id="mixed"),
    )
    body["models"]["pool-big"] = tuned.model_dump(mode="json", by_alias=True)
    manifest, blobs = _split(whole)
    loaded = _load_all(blobs)
    sha, mixed = _artifact_entry(body)
    loaded[sha] = mixed
    result = assemble_manifest_catalog(_with_entries(manifest, loaded, mixed=sha), loaded)
    assert result.refusals == ()
    assert result.served_model_ids == ("big", "mixed", "small")


def test_a_manifest_of_another_snapshot_schema_is_refused_whole() -> None:
    manifest, blobs = _split(_catalog())
    other = manifest.model_copy(update={"snapshot_schema_version": SNAPSHOT_SCHEMA_VERSION + 1})
    with pytest.raises(ValueError, match="snapshot schema"):
        assemble_manifest_catalog(other, _load_all(blobs))
    with pytest.raises(ValueError, match="snapshot schema"):
        read_catalog_manifest(canonical_json_bytes(other))


def test_an_already_refused_artifact_does_not_take_a_claimant_down() -> None:
    """Artifact "clash" disagrees with "decoy" on connection "shared" and shares
    "keeper"'s deployment alias: clash is in the most conflicts, so only it is
    refused, and decoy and keeper both serve."""
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)
    keeper_sha, keeper = _artifact_entry(_serving_artifact("keeper"))
    decoy = _serving_artifact("decoy")
    decoy["connections"] = {"shared": {"provider": "openai"}}
    decoy["models"]["decoy-1"]["connection"] = "shared"
    decoy_sha, decoying = _artifact_entry(decoy)
    clash = _serving_artifact("clash")
    clash["connections"] = {"shared": {"provider": "anthropic"}}
    record = clash["models"].pop("clash-1")
    clash["models"]["keeper-1"] = {**record, "connection": "shared"}
    clash["gateway_model_chains"]["clash"]["pool_id"] = "keeper-1"
    clash["gateway_model_chains"]["clash"]["rungs"] = [
        {"kind": "deployment", "deployment_id": "keeper-1"}
    ]
    clash_sha, clashing = _artifact_entry(clash)
    loaded.update({keeper_sha: keeper, decoy_sha: decoying, clash_sha: clashing})
    cut = _with_entries(manifest, loaded, keeper=keeper_sha, decoy=decoy_sha, clash=clash_sha)
    result = assemble_manifest_catalog(cut, loaded)
    assert [(r.model_id, r.reason) for r in result.refusals] == [("clash", "connection_conflict")]
    assert result.served_model_ids == ("big", "decoy", "keeper", "small")


def test_connection_conflicts_count_only_still_active_definers() -> None:
    """Artifact "bad" disagrees with "first" on connection "a-conn" and with
    "third" on "b-conn": bad is in the most conflicts, so only it is refused."""
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)

    def on(model_id: str, connections: dict[str, str]) -> dict[str, Any]:
        """A serving artifact defining ``connections`` (name to provider), each used."""
        body = _serving_artifact(model_id)
        body["connections"] = {name: {"provider": p} for name, p in connections.items()}
        record = body["models"][f"{model_id}-1"]
        for index, name in enumerate(sorted(connections), start=1):
            body["models"][f"{model_id}-{index}"] = {**record, "connection": name}
        return body

    first_sha, first = _artifact_entry(on("first", {"a-conn": "openai"}))
    bad_sha, bad = _artifact_entry(on("bad", {"a-conn": "anthropic", "b-conn": "anthropic"}))
    third_sha, third = _artifact_entry(on("third", {"b-conn": "openai"}))
    loaded.update({first_sha: first, bad_sha: bad, third_sha: third})
    cut = _with_entries(manifest, loaded, first=first_sha, bad=bad_sha, third=third_sha)
    result = assemble_manifest_catalog(cut, loaded)
    assert [(r.model_id, r.reason) for r in result.refusals] == [("bad", "connection_conflict")]
    assert {"first", "third"} <= set(result.served_model_ids)


def test_an_artifact_invalid_alone_is_refused_before_it_can_claim_a_name() -> None:
    """A malformed artifact sharing a valid one's deployment alias is refused as
    invalid on its own, so the valid owner of the alias keeps serving."""
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)
    keeper_sha, keeper = _artifact_entry(_serving_artifact("keeper"))
    broken = _serving_artifact("broken")
    broken["connections"] = {
        "bare": {"provider": "openai-compatible", "base_url": "https://bare.example.test/v1"}
    }
    record = broken["models"].pop("broken-1")
    broken["models"]["keeper-1"] = {**record, "connection": "bare"}
    broken["gateway_model_chains"] = {}
    broken_sha, breaking = _artifact_entry(broken)
    loaded.update({keeper_sha: keeper, broken_sha: breaking})
    cut = _with_entries(manifest, loaded, keeper=keeper_sha, broken=broken_sha)
    result = assemble_manifest_catalog(cut, loaded)
    assert [(r.model_id, r.reason) for r in result.refusals] == [("broken", "invalid_artifact")]
    assert result.served_model_ids == ("big", "keeper", "small")


def test_a_chain_naming_a_refused_artifacts_pool_is_judged_against_active_owners() -> None:
    """Once "thief" is refused for naming keeper's pool, "gate" (an unavailable,
    rung-less chain naming a pool only the refused thief claimed) serves, and so
    does the serving model that depends on it."""
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)
    keeper_sha, keeper = _artifact_entry(_serving_artifact("keeper"))
    thief = _serving_artifact("thief")
    thief["gateway_model_chains"]["thief"]["pool_id"] = "keeper-1"
    thief["gateway_model_chains"]["thief"]["rungs"] = []
    thief["gateway_model_chains"]["thief"]["available"] = False
    thief_sha, thieving = _artifact_entry(thief)
    gate_sha, gate = _artifact_entry(_unavailable_chain("gate", "thief-1"))
    rider_sha, rider = _artifact_entry(_serving_artifact("rider", chain_to=("gate", gate_sha)))
    loaded.update({keeper_sha: keeper, thief_sha: thieving, gate_sha: gate, rider_sha: rider})
    cut = _with_entries(
        manifest, loaded, keeper=keeper_sha, thief=thief_sha, gate=gate_sha, rider=rider_sha
    )
    result = assemble_manifest_catalog(cut, loaded)
    assert [(r.model_id, r.reason) for r in result.refusals] == [("thief", "pool_conflict")]
    assert result.served_model_ids == ("big", "gate", "keeper", "rider", "small")


def test_manifest_version_fields_must_be_json_integers() -> None:
    manifest, _ = _split(_catalog())
    body = json.loads(canonical_json_bytes(manifest))
    for field in ("manifest_version", "catalog_schema_version", "snapshot_schema_version"):
        for coerced in (True, float(body[field])):
            with pytest.raises(ValueError, match="must be integers"):
                read_catalog_manifest(json.dumps({**body, field: coerced}))


def _random_cut(seed: int) -> tuple[CatalogManifest, dict[str, LoadedModelArtifact]]:
    """A random manifest whose artifacts overlap, conflict, reference and refuse.

    Names come from small pools, so deployment aliases, pool ids and connection
    names collide; chains enter earlier models (pinned by hash), name another
    model's pool (mutual references form cycles), or point at nothing; some
    dependency hashes are stale and some bytes are missing.
    """
    rng = random.Random(seed)
    hashes: dict[str, str] = {}
    loaded: dict[str, LoadedModelArtifact] = {}
    entries: list[ManifestEntry] = []
    count = rng.randint(2, 7)
    models = [f"m{index}" for index in range(count)]
    aliases = [f"{model}-1" for model in models] + ["shared-a", "shared-b"]
    for index, model in enumerate(models):
        alias = rng.choice([f"{model}-1", f"{model}-1", rng.choice(aliases)])
        connection = rng.choice(["c0", "c1"])
        provider = rng.choice(["openai", "openai", "anthropic"])
        body: dict[str, Any] = {
            "artifact_schema_version": 1,
            "model_id": model,
            "dependencies": [],
            "connections": {connection: {"provider": provider}},
            "models": {
                alias: {
                    "connection": connection,
                    "model": model,
                    "billing_source": "customer_managed",
                    "gateway": {"exact_model_id": model},
                }
            },
            "gateway_model_chains": {},
        }
        shape = rng.choice(["plain", "chain", "enter", "foreign", "chain_only"])
        if shape == "chain_only":
            body["connections"], body["models"] = {}, {}
        if shape in {"chain", "enter"}:
            rungs: list[dict[str, str]] = [{"kind": "deployment", "deployment_id": alias}]
            body["gateway_model_chains"][model] = {
                "model_id": model,
                "pool_id": alias,
                "revision": "r1",
                "rungs": rungs,
            }
            earlier = [m for m in models[:index] if m in hashes]
            if shape == "enter" and earlier:
                target = rng.choice(earlier)
                stale = rng.random() < 0.15
                rungs.append({"kind": "model", "model_id": target})
                body["required_to_serve"] = ["model_chains"]
                body["dependencies"].append(
                    {
                        "kind": "model",
                        "key": target,
                        "sha256": "f" * 64 if stale else hashes[target],
                    }
                )
        if shape in {"foreign", "chain_only"}:
            body["gateway_model_chains"][model] = {
                "model_id": model,
                "pool_id": rng.choice(aliases),
                "revision": "r1",
                "available": False,
                "rungs": [],
            }
        try:
            sha, artifact = _artifact_entry(body)
        except (ModelArtifactError, ValidationError):
            continue
        hashes[model] = sha
        entries.append(ManifestEntry(model_id=model, artifact_sha256=sha))
        if rng.random() > 0.1:
            loaded[sha] = artifact
    manifest = CatalogManifest(
        manifest_version=1,
        catalog_schema_version=3,
        snapshot_schema_version=SNAPSHOT_SCHEMA_VERSION,
        entries=tuple(entries),
    )
    return manifest, loaded


def _claimed_names(artifact: ModelArtifact) -> set[tuple[str, str]]:
    """Every deployment alias, pool id and chain key an artifact claims."""
    pooled = {a for pool in artifact.gateway_pools.values() for a in pool.deployment_aliases}
    names = {("deployment", alias) for alias in artifact.models}
    names |= {("pool", pool_id) for pool_id in artifact.gateway_pools}
    names |= {("pool", alias) for alias in artifact.models if alias not in pooled}
    names |= {("chain", key) for key in artifact.gateway_model_chains}
    return names


@pytest.mark.parametrize("seed", range(300))
def test_assembly_is_an_order_independent_closed_fixpoint(seed: int) -> None:
    """Random cuts: order-independent, dependency-closed, conflict-free, and stable
    when the accepted set is assembled alone."""
    manifest, loaded = _random_cut(seed)
    result = assemble_manifest_catalog(manifest, loaded)
    rng = random.Random(seed + 10_000)
    entries = list(manifest.entries)
    rng.shuffle(entries)
    items = list(loaded.items())
    rng.shuffle(items)
    shuffled = assemble_manifest_catalog(
        manifest.model_copy(update={"entries": tuple(entries)}), dict(items)
    )
    assert shuffled.refusals == result.refusals
    assert shuffled.served_model_ids == result.served_model_ids
    assert shuffled.catalog == result.catalog

    by_hash = {entry.model_id: entry.artifact_sha256 for entry in manifest.entries}
    accepted = {model: loaded[by_hash[model]].artifact for model in result.served_model_ids}
    assert set(accepted).isdisjoint(r.model_id for r in result.refusals)
    assert set(accepted) | {r.model_id for r in result.refusals} == set(by_hash)
    for artifact in accepted.values():
        assert set(artifact.model_dependencies()) <= set(accepted)
    claimed: dict[tuple[str, str], str] = {}
    connections: dict[str, ConnectionConfig] = {}
    for model, artifact in accepted.items():
        for name in _claimed_names(artifact):
            assert name not in claimed, (name, claimed.get(name), model)
            claimed[name] = model
        for name, connection in artifact.connections.items():
            assert connections.setdefault(name, connection) == connection

    alone = manifest.model_copy(
        update={
            "entries": tuple(e for e in manifest.entries if e.model_id in accepted),
        }
    )
    again = assemble_manifest_catalog(alone, loaded)
    assert again.refusals == ()
    assert again.served_model_ids == result.served_model_ids
    assert again.catalog == result.catalog


_FAKE_SECRET = "sk-live-FAKE0123456789abcdefSECRET"


def test_a_validation_failure_never_echoes_the_offending_value() -> None:
    _, blobs = _split(_catalog())
    data = next(iter(blobs.values()))
    body = json.loads(data)
    connection = next(iter(body["connections"]))
    body["connections"][connection]["provider"] = _FAKE_SECRET
    body["connections"][connection]["base_url"] = {"api_key": _FAKE_SECRET}
    rewritten = canonical_json_bytes(body)
    with pytest.raises(ModelArtifactError) as raised:
        read_model_artifact(rewritten, artifact_sha256=model_artifact_sha256(rewritten))
    assert raised.value.reason == "unreadable"
    assert "connections" in raised.value.detail
    assert _FAKE_SECRET not in raised.value.detail
    assert _FAKE_SECRET not in str(raised.value)
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__


def test_a_manifest_validation_failure_never_echoes_the_offending_value() -> None:
    manifest, _ = _split(_catalog())
    body = json.loads(canonical_json_bytes(manifest))
    body["entries"][0]["artifact_sha256"] = _FAKE_SECRET
    with pytest.raises(ValueError, match="does not validate") as raised:
        read_catalog_manifest(json.dumps(body))
    assert "artifact_sha256" in str(raised.value)
    assert _FAKE_SECRET not in str(raised.value)


def test_refusal_details_never_echo_artifact_authored_values() -> None:
    """A credential an artifact smuggles into ``required_to_serve``, its own
    ``model_id`` or its schema version never reaches a display-safe detail, and
    a flood of values stays bounded. Manifest model ids, which the host authored,
    are still named."""
    secret = "sk-live-" + "s" * 4_000
    manifest, blobs = _split(_catalog())
    hashes = {entry.model_id: entry.artifact_sha256 for entry in manifest.entries}
    data = blobs[hashes["small"]]
    features = [f"{secret}-{index}" for index in range(50)]
    sha, required = _rewrite(data, required_to_serve=features)
    with pytest.raises(ModelArtifactError) as raised:
        read_model_artifact(required, artifact_sha256=sha)
    assert secret not in raised.value.detail and "sk-live-" not in raised.value.detail
    assert "and 47 more" in raised.value.detail
    assert len(raised.value.detail) < 400
    sha, schema = _rewrite(data, artifact_schema_version=secret)
    with pytest.raises(ModelArtifactError) as raised:
        read_model_artifact(schema, artifact_sha256=sha)
    assert "sk-live-" not in raised.value.detail
    assert "of type str" in raised.value.detail
    loaded = _load_all(blobs)
    body = json.loads(data)
    body["model_id"] = secret[:64]
    leaked_sha, leaked = _artifact_entry(body)
    loaded[leaked_sha] = leaked
    result = assemble_manifest_catalog(_with_entries(manifest, loaded, leaked=leaked_sha), loaded)
    (refusal,) = (r for r in result.refusals if r.model_id == "leaked")
    assert refusal.reason == "model_mismatch"
    assert "sk-live-" not in refusal.detail
    assert "<sha256:" in refusal.detail


def test_dependency_mismatch_detail_names_only_manifest_models() -> None:
    """An artifact-authored model dependency key is fingerprinted and bounded;
    a dependency the manifest itself names is still shown."""
    manifest, blobs = _split(_catalog())
    hashes = {entry.model_id: entry.artifact_sha256 for entry in manifest.entries}
    secret = "sk-live-" + "d" * 200
    dependencies = [
        {"kind": "model", "key": f"{secret}-{index}", "sha256": _DIGEST} for index in range(20)
    ]
    dependencies.append({"kind": "model", "key": "big", "sha256": _DIGEST})
    sha, small = _rewrite(blobs[hashes["small"]], dependencies=dependencies)
    loaded = _load_all(blobs)
    loaded[sha] = read_model_artifact(small, artifact_sha256=sha)
    result = assemble_manifest_catalog(_with_entries(manifest, loaded, small=sha), loaded)
    (refusal,) = (r for r in result.refusals if r.model_id == "small")
    assert refusal.reason == "dependency_mismatch"
    assert "sk-live-" not in refusal.detail
    assert "'big'" in refusal.detail
    assert "and 18 more" in refusal.detail


def test_a_closed_reference_failure_never_echoes_the_names_it_checks() -> None:
    """``_require_closed_references`` formats the deployment alias and the
    connection it names into its message; an artifact that puts a sensitive
    value in either still gets a value-free refusal."""
    _, blobs = _split(_catalog())
    body = json.loads(next(iter(blobs.values())))
    record = next(iter(body["models"].values()))
    record["connection"] = _SENSITIVE_NAME + "-connection"
    body["models"] = {_SENSITIVE_NAME: record}
    with pytest.raises(ValidationError) as raw:
        ModelArtifact.model_validate(body)
    assert _SENSITIVE_NAME in str(raw.value)  # the validator's own message names it
    rewritten = canonical_json_bytes(body)
    with pytest.raises(ModelArtifactError) as raised:
        read_model_artifact(rewritten, artifact_sha256=model_artifact_sha256(rewritten))
    assert raised.value.reason == "unreadable"
    assert "<root>: the value fails a validation rule [value_error]" in raised.value.detail
    assert _SENSITIVE_NAME not in str(raised.value)


_SENSITIVE_NAME = "tenant-private-0123456789abcdef"
"""An identifier-shaped value an artifact may author (the catalog refuses credential shapes)."""


def _claimant(
    model_id: str, alias: str, connection: str, provider: str
) -> tuple[str, LoadedModelArtifact]:
    """A one-deployment artifact serving ``model_id`` through ``alias`` on ``connection``."""
    return _artifact_entry(
        {
            "artifact_schema_version": 1,
            "model_id": model_id,
            "connections": {connection: {"provider": provider}},
            "models": {
                alias: {
                    "connection": connection,
                    "model": model_id,
                    "billing_source": "customer_managed",
                    "gateway": {"exact_model_id": model_id},
                }
            },
        }
    )


def test_conflicting_artifact_identifiers_are_fingerprinted() -> None:
    """Two artifacts claiming one deployment alias (and so its singleton pool)
    and defining one connection differently are refused without naming the
    artifact-authored alias or connection, however long they are."""
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)
    alias = _SENSITIVE_NAME + "-" + "x" * 60
    connection = _SENSITIVE_NAME + "-connection"
    first_sha, first = _claimant("first", alias, connection, "openai")
    second_sha, second = _claimant("second", alias, connection, "anthropic")
    loaded[first_sha] = first
    loaded[second_sha] = second
    result = assemble_manifest_catalog(
        _with_entries(manifest, loaded, first=first_sha, second=second_sha), loaded
    )
    refusals = {r.model_id: r for r in result.refusals}
    assert set(refusals) == {"first", "second"}
    assert result.served_model_ids == ("big", "small")
    for refusal in refusals.values():
        assert refusal.reason in {"connection_conflict", "deployment_conflict", "pool_conflict"}
        assert _SENSITIVE_NAME not in refusal.detail
        assert "<sha256:" in refusal.detail
        assert len(refusal.detail) < 200
    conflicts = catalog_manifest._shared_name_conflicts(
        {"first": first.artifact, "second": second.artifact}
    )
    for kind, name in (("deployment", alias), ("pool", alias), ("connection", connection)):
        (conflict,) = (c for c in conflicts if c.detail.startswith(kind))
        assert _SENSITIVE_NAME not in conflict.detail
        assert fingerprint(name) in conflict.detail


def test_a_chain_naming_a_foreign_pool_fingerprints_the_pool_id() -> None:
    """The foreign-pool refusal names the artifact-authored pool id by
    fingerprint and the owning manifest model verbatim."""
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)
    pool_id = _SENSITIVE_NAME + "-pool"
    owner_sha, owner = _claimant("owner", pool_id, "openai", "openai")
    off_sha, off = _off_chain_naming(pool_id)
    loaded[owner_sha] = owner
    loaded[off_sha] = off
    result = assemble_manifest_catalog(
        _with_entries(manifest, loaded, owner=owner_sha, off=off_sha), loaded
    )
    (refusal,) = result.refusals
    assert (refusal.model_id, refusal.reason) == ("off", "pool_conflict")
    assert _SENSITIVE_NAME not in refusal.detail
    assert fingerprint(pool_id) in refusal.detail
    assert "'owner'" in refusal.detail


def test_a_manifest_schema_of_another_type_is_not_echoed() -> None:
    manifest, _ = _split(_catalog())
    body = json.loads(canonical_json_bytes(manifest))
    body["manifest_schema_version"] = _FAKE_SECRET
    with pytest.raises(ValueError, match="of type str") as raised:
        read_catalog_manifest(json.dumps(body))
    assert _FAKE_SECRET not in str(raised.value)


def test_a_micro_usd_price_refusal_does_not_name_the_deployment() -> None:
    _, blobs = _split(_catalog())
    body = json.loads(next(iter(blobs.values())))
    alias, record = next(iter(body["models"].items()))
    record.setdefault("gateway", {})["prices"] = {"input_micro_usd_per_million_tokens": 1}
    body["models"] = {_FAKE_SECRET: record}
    rewritten = canonical_json_bytes(body)
    with pytest.raises(ModelArtifactError, match="not nano-USD") as raised:
        read_model_artifact(rewritten, artifact_sha256=model_artifact_sha256(rewritten))
    assert alias
    assert _FAKE_SECRET not in str(raised.value)
    assert raised.value.__cause__ is None


@pytest.mark.parametrize("rate", [True, 1.0, "1"])
@pytest.mark.parametrize(
    "prices",
    [
        lambda rate: {"input_nano_usd_per_million_tokens": rate},
        lambda rate: {
            "input_nano_usd_per_million_tokens": 1,
            "long_context": {
                "input_threshold_tokens": 10,
                "output_nano_usd_per_million_tokens": rate,
            },
        },
        lambda rate: {"units": {"kind": "image", "rates": {"": rate}}},
    ],
    ids=["base", "long_context", "unit_rates"],
)
def test_a_non_integer_nano_usd_rate_is_refused_not_coerced(
    rate: object, prices: Callable[[object], dict[str, Any]]
) -> None:
    """The tolerant parse is lax, so ``true``, ``1.0`` or ``"1"`` would otherwise be
    served and billed as a rate the persisted JSON never stated."""
    _, blobs = _split(_catalog())
    body = json.loads(next(iter(blobs.values())))
    record = next(iter(body["models"].values()))
    record.setdefault("gateway", {})["prices"] = prices(rate)
    data = canonical_json_bytes(body)
    with pytest.raises(ModelArtifactError, match="not nano-USD") as raised:
        read_model_artifact(data, artifact_sha256=model_artifact_sha256(data))
    assert raised.value.reason == "unreadable"
    assert raised.value.__cause__ is None


def test_an_unused_connection_cannot_refuse_the_artifact_that_uses_it() -> None:
    """Artifact "extra" serves on its own connection but also carries an unused
    "a-conn" defined differently from "keeper"'s live one: it is refused as
    invalid alone, so it never claims the name and keeper keeps serving."""
    manifest, blobs = _split(_catalog())
    loaded = _load_all(blobs)
    keeper_body = _serving_artifact("keeper")
    keeper_body["connections"] = {"a-conn": {"provider": "openai"}}
    keeper_body["models"]["keeper-1"]["connection"] = "a-conn"
    keeper_sha, keeper = _artifact_entry(keeper_body)
    extra_body = _serving_artifact("extra")
    extra_body["connections"]["a-conn"] = {"provider": "anthropic"}
    extra_data = canonical_json_bytes(extra_body)
    with pytest.raises(ModelArtifactError) as raised:
        read_model_artifact(extra_data, artifact_sha256=model_artifact_sha256(extra_data))
    assert raised.value.reason == "unreadable"
    loaded[keeper_sha] = keeper
    cut = _with_entries(manifest, loaded, keeper=keeper_sha)
    # The host never loads the unreadable bytes, so its entry has no artifact.
    extra_entry = ManifestEntry(model_id="extra", artifact_sha256=model_artifact_sha256(extra_data))
    cut = cut.model_copy(update={"entries": (*cut.entries, extra_entry)})
    result = assemble_manifest_catalog(cut, loaded)
    assert [r.model_id for r in result.refusals] == ["extra"]
    assert "keeper" in result.served_model_ids
