"""Tests for validating catalog snapshot bytes before activation."""

from __future__ import annotations

from pathlib import Path

import pytest

from exp.common.core.artifacts import canonical_json_bytes
from exp.common.models.gateway_catalog import (
    ExactModelDeployment,
    ExactModelPool,
    NormalizedGatewayCatalog,
)
from exp.runtime.gateway.snapshot_integrity import refuse_self_inconsistent_snapshot


def test_activation_refuses_a_self_inconsistent_snapshot(tmp_path: Path) -> None:
    """Reject inconsistent or inaccessible snapshots and allow absent remote files."""
    normalized = NormalizedGatewayCatalog(
        deployments=(
            ExactModelDeployment(
                deployment_id="deployment-one",
                source_alias="deployment-one",
                exact_model_id="exact-coding",
                connection="openai",
                provider="openai",
                provider_model="gpt-test",
                connection_sha256="b" * 64,
                capabilities_sha256="c" * 64,
            ),
        ),
        pools=(
            ExactModelPool(
                pool_id="coding-pool",
                exact_model_id="exact-coding",
                deployment_ids=("deployment-one",),
            ),
        ),
    )
    digest = normalized.identity_sha256()
    snapshot_ref = f"catalog-snapshots/{digest}.json"
    snapshot_path = tmp_path / snapshot_ref
    snapshot_path.parent.mkdir()
    snapshot_path.write_bytes(canonical_json_bytes(normalized))

    # Matching content and digest: accepted.
    refuse_self_inconsistent_snapshot(tmp_path, snapshot_ref, digest)

    # Reject a file pinned under the wrong digest.
    with pytest.raises(ValueError, match="does not match its pinned digest"):
        refuse_self_inconsistent_snapshot(tmp_path, snapshot_ref, "a" * 64)

    # Absent file: unverifiable on this node, flagged and allowed.
    refuse_self_inconsistent_snapshot(tmp_path, "catalog-snapshots/missing.json", "a" * 64)

    # An unreadable local directory must fail closed.
    (tmp_path / "catalog-snapshots" / "unreadable.json").mkdir()
    with pytest.raises(ValueError, match="not a readable local file"):
        refuse_self_inconsistent_snapshot(tmp_path, "catalog-snapshots/unreadable.json", digest)

    # Broken symlink at the reference: a present dangling entry -> fails closed.
    broken = tmp_path / "catalog-snapshots" / "broken.json"
    broken.symlink_to(tmp_path / "catalog-snapshots" / "does-not-exist.json")
    with pytest.raises(ValueError, match="not a readable local file"):
        refuse_self_inconsistent_snapshot(tmp_path, "catalog-snapshots/broken.json", digest)

    # A broken symlink at a PARENT component (the snapshots directory itself)
    # also fails closed -- the reference is not a symlink but its parent is.
    (tmp_path / "linked").symlink_to(tmp_path / "missing-dir")
    with pytest.raises(ValueError, match="not a readable local file"):
        refuse_self_inconsistent_snapshot(tmp_path, "linked/x.json", digest)
