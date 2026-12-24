"""Tests for selecting an available prior alias revision during startup and reload."""

from __future__ import annotations

from pathlib import Path

import pytest

from exp.runtime.gateway.lifecycle import (
    load_gateway_components,
)
from exp.runtime.gateway.lifecycle_test import _authorize, _configured_gateway, _granted_authorities
from exp.runtime.gateway.routing import GatewayRoutingError


def test_invalid_new_revision_serves_last_good_and_recovers_after_fix(tmp_path: Path) -> None:
    """Serve the last working revision until a repaired revision becomes available."""
    manager, raw_key = _configured_gateway(tmp_path)
    components = load_gateway_components(
        tmp_path,
        environment={"TEST_PROVIDER_KEY": "available"},
    )
    alias = manager.aliases()[0]

    manager.activate_direct_alias(
        alias_id="coding",
        alias_name="coding",
        revision_id="revision-broken",
        pool_id="coding",
        snapshot_ref="catalog-snapshots/missing.json",
        catalog_sha256="a" * 64,
    )

    # The active (broken) revision is unservable, so the alias is served and
    # listed on its last-good prior revision, attributed to what was served.
    assert _granted_authorities(components, raw_key) == {"coding": "revision-one"}
    assert _authorize(components, raw_key, "coding") == "revision-one"

    manager.activate_direct_alias(
        alias_id="coding",
        alias_name="coding",
        revision_id="revision-repaired",
        pool_id="coding",
        snapshot_ref=str(alias.snapshot_ref),
        catalog_sha256=str(alias.catalog_sha256),
    )

    assert _granted_authorities(components, raw_key) == {"coding": "revision-repaired"}
    assert _authorize(components, raw_key, "coding") == "revision-repaired"


def test_cold_start_clears_a_dead_active_pin_via_last_good(tmp_path: Path) -> None:
    """Use the last working revision at startup without retained process state."""
    manager, raw_key = _configured_gateway(tmp_path)
    manager.activate_direct_alias(
        alias_id="coding",
        alias_name="coding",
        revision_id="revision-dead",
        pool_id="coding",
        snapshot_ref="catalog-snapshots/missing.json",
        catalog_sha256="a" * 64,
    )

    # A brand-new process loads with the dead pin already active.
    components = load_gateway_components(
        tmp_path,
        environment={"TEST_PROVIDER_KEY": "available"},
    )

    assert _granted_authorities(components, raw_key) == {"coding": "revision-one"}
    assert _authorize(components, raw_key, "coding") == "revision-one"
    assert components.unavailable_aliases == ()


def test_dead_pin_with_no_loadable_prior_stays_retryable_unavailable(tmp_path: Path) -> None:
    """Keep the alias retryable when no prior revision loads and continue serving siblings."""
    manager, raw_key = _configured_gateway(tmp_path)
    manager.activate_direct_alias(
        alias_id="orphan",
        alias_name="orphan",
        revision_id="orphan-dead",
        pool_id="orphan",
        snapshot_ref="catalog-snapshots/missing.json",
        catalog_sha256="a" * 64,
    )
    manager.add_grant(identity_id="default", alias_id="orphan")

    components = load_gateway_components(
        tmp_path,
        environment={"TEST_PROVIDER_KEY": "available"},
    )

    assert _granted_authorities(components, raw_key) == {"coding": "revision-one"}
    with pytest.raises(GatewayRoutingError):
        _authorize(components, raw_key, "orphan")
