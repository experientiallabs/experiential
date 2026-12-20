"""RuntimeModelCatalog takes the embedder's normalized catalog instead of re-deriving it."""

from __future__ import annotations

import pytest

from exp.common.models import normalize_gateway_catalog
from exp.common.models.gateway_catalog_test import unavailable_child_catalog
from exp.runtime.models import registry
from exp.runtime.models.registry import RuntimeModelCatalog


def test_a_supplied_normalized_catalog_is_used_without_normalizing_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Chain classification reads the supplied catalog; normalize is never called."""
    authored = unavailable_child_catalog()
    normalized = normalize_gateway_catalog(authored)

    def refuse(_catalog: object) -> object:
        raise AssertionError("the supplied normalized catalog must be used")

    monkeypatch.setattr(registry, "normalize_gateway_catalog", refuse)
    runtime = RuntimeModelCatalog(authored, environment={}, normalized=normalized)
    assert runtime.requires_model_chain_authority(pool_id="pool-a")
    assert not runtime.requires_model_chain_authority(pool_id="c1")


def test_without_a_normalized_catalog_the_first_classification_normalizes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default path is unchanged: one lazy normalization, then the cached result."""
    authored = unavailable_child_catalog()
    calls: list[int] = []
    real = registry.normalize_gateway_catalog

    def counting(catalog: object) -> object:
        calls.append(1)
        return real(catalog)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(registry, "normalize_gateway_catalog", counting)
    runtime = RuntimeModelCatalog(authored, environment={})
    assert runtime.requires_model_chain_authority(pool_id="pool-a")
    assert not runtime.requires_model_chain_authority(pool_id="c1")
    assert calls == [1]
