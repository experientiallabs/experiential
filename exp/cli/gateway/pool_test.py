"""Tests for gateway pool certification and activation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from typer.testing import CliRunner

from exp.cli.app import app
from exp.common.models import (
    BillingSource,
    ModelCatalog,
    load_model_catalog,
    normalize_gateway_catalog,
)
from exp.runtime.gateway import catalog_authority as gateway_catalog
from exp.runtime.gateway.management import GatewayManagement
from exp.runtime.gateway.sqlite.alias_activation import AliasActivationOutcomeUnknownError
from exp.runtime.gateway.sqlite.provider_authority import ProviderConnectionBinding


def test_noninteractive_pool_certification_activates_ordered_alias_with_receipt(
    tmp_path: Path,
) -> None:
    """An agent can certify and activate a digest-guarded ordered deployment pool."""
    runner = CliRunner()
    setup_commands = (
        ["config", "gateway", "init", "--root", str(tmp_path), "--json"],
        [
            "config",
            "gateway",
            "provider",
            "add",
            "provider-main",
            "--provider",
            "openai-compatible",
            "--credential-env",
            "TEST_PROVIDER_KEY",
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    for command in setup_commands:
        result = runner.invoke(app, command)
        assert result.exit_code == 0, result.output
    catalog_sha256 = ""
    alias_receipts: dict[str, dict[str, object]] = {}
    for deployment_alias in ("primary", "secondary"):
        billing_arguments = (
            ["--billing-source", BillingSource.HOST_MANAGED.value]
            if deployment_alias == "primary"
            else []
        )
        result = runner.invoke(
            app,
            [
                "config",
                "gateway",
                "alias",
                "create",
                deployment_alias,
                "--deployment",
                f"provider-main:{deployment_alias}-model",
                "--exact-model",
                "model-revision-exact",
                *billing_arguments,
                "--root",
                str(tmp_path),
                "--non-interactive",
                "--json",
            ],
        )
        assert result.exit_code == 0, result.output
        receipt = cast(dict[str, object], json.loads(result.stdout))
        data = cast(dict[str, object], receipt["data"])
        alias_receipts[deployment_alias] = data
        catalog_sha256 = cast(str, data["catalog_sha256"])

    assert alias_receipts["primary"]["billing_source"] == "host_managed"
    assert alias_receipts["secondary"]["billing_source"] == "customer_managed"

    certified = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "pool",
            "certify",
            "coding",
            "--deployment-alias",
            "primary",
            "--deployment-alias",
            "secondary",
            "--exact-model",
            "model-revision-exact",
            "--certification-id",
            "certification-one",
            "--provenance",
            "operator-reviewed deployment manifests",
            "--evidence-sha256",
            "a" * 64,
            "--certified-at",
            "2026-08-18T00:00:00Z",
            "--expected-catalog-sha256",
            catalog_sha256,
            "--revision",
            "revision-waterfall-one",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )

    assert certified.exit_code == 0, certified.output
    receipt = json.loads(certified.stdout)
    assert receipt["schema_version"] == 1
    assert receipt["operation"] == "pool.certify"
    assert receipt["data"]["deployment_aliases"] == ["primary", "secondary"]
    assert receipt["data"]["catalog_sha256"] != catalog_sha256
    assert "TEST_PROVIDER_KEY" not in certified.stdout
    catalog = load_model_catalog(tmp_path / "models.toml")
    assert catalog.gateway_pools["coding"].deployment_aliases == ("primary", "secondary")
    assert catalog.models["primary"].billing_source is BillingSource.HOST_MANAGED
    assert catalog.models["secondary"].billing_source is BillingSource.CUSTOMER_MANAGED
    normalized = normalize_gateway_catalog(catalog)
    pool = next(item for item in normalized.pools if item.pool_id == "coding")
    deployments = {deployment.deployment_id: deployment for deployment in normalized.deployments}
    assert tuple(
        deployments[deployment_id].billing_source for deployment_id in pool.deployment_ids
    ) == (BillingSource.HOST_MANAGED, BillingSource.CUSTOMER_MANAGED)
    alias = next(
        item for item in GatewayManagement(tmp_path).aliases() if item.alias_id == "coding"
    )
    assert alias.pool_id == "coding"
    assert alias.revision_id == "revision-waterfall-one"


def test_pool_certification_preflights_revision_conflict_before_catalog_write(
    tmp_path: Path,
) -> None:
    """A reused immutable revision cannot leave a second certified pool behind."""
    runner, catalog_sha256 = _prepare_pool_certification_root(tmp_path)
    first = runner.invoke(
        app,
        _pool_certification_command(
            tmp_path,
            alias="coding",
            revision="revision-waterfall-one",
            expected_catalog_sha256=catalog_sha256,
        ),
    )
    assert first.exit_code == 0, first.output
    current_sha256 = json.loads(first.stdout)["data"]["catalog_sha256"]
    catalog_before = (tmp_path / "models.toml").read_bytes()
    aliases_before = GatewayManagement(tmp_path).aliases()

    conflicting = runner.invoke(
        app,
        _pool_certification_command(
            tmp_path,
            alias="analysis",
            revision="revision-waterfall-one",
            expected_catalog_sha256=current_sha256,
        ),
    )

    assert conflicting.exit_code == 2
    assert "revision ID was reused" in conflicting.output
    assert (tmp_path / "models.toml").read_bytes() == catalog_before
    assert GatewayManagement(tmp_path).aliases() == aliases_before
    assert "analysis" not in load_model_catalog(tmp_path / "models.toml").gateway_pools


def test_pool_certification_rolls_back_activation_failure_and_replays_exact_receipt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed authority write restores the catalog and the exact retry is idempotent."""
    runner, catalog_sha256 = _prepare_pool_certification_root(tmp_path)
    command = _pool_certification_command(
        tmp_path,
        alias="coding",
        revision="revision-waterfall-one",
        expected_catalog_sha256=catalog_sha256,
    )
    catalog_before = (tmp_path / "models.toml").read_bytes()
    aliases_before = GatewayManagement(tmp_path).aliases()
    preflight = GatewayManagement.preflight_direct_alias_activation
    preflight_calls = 0

    def fail_activation(_manager: GatewayManagement, **_kwargs: object) -> bool:
        """Inject a failure after the catalog update but before SQLite activation."""
        raise RuntimeError("injected activation failure")

    def fail_if_reconciliation_is_attempted(
        manager: GatewayManagement,
        **kwargs: object,
    ) -> bool:
        """Allow initial preflight but make any inappropriate recovery read fail."""
        nonlocal preflight_calls
        preflight_calls += 1
        if preflight_calls > 1:
            raise OSError("injected reconciliation read failure")
        return preflight(manager, **kwargs)  # ty: ignore[invalid-argument-type]

    with monkeypatch.context() as patch:
        patch.setattr(GatewayManagement, "activate_direct_alias", fail_activation)
        patch.setattr(
            GatewayManagement,
            "preflight_direct_alias_activation",
            fail_if_reconciliation_is_attempted,
        )
        failed = runner.invoke(app, command)

    assert failed.exit_code == 1
    assert isinstance(failed.exception, RuntimeError)
    assert preflight_calls == 1
    assert (tmp_path / "models.toml").read_bytes() == catalog_before
    assert GatewayManagement(tmp_path).aliases() == aliases_before

    retried = runner.invoke(app, command)
    replayed = runner.invoke(app, command)

    assert retried.exit_code == 0, retried.output
    assert replayed.exit_code == 0, replayed.output
    assert json.loads(retried.stdout)["changed"] is True
    assert json.loads(replayed.stdout)["changed"] is False
    certified_aliases = tuple(
        item for item in GatewayManagement(tmp_path).aliases() if item.alias_id == "coding"
    )
    assert len(certified_aliases) == 1
    assert certified_aliases[0].revision_id == "revision-waterfall-one"


def test_pool_certification_reports_unproven_catalog_compensation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed rollback preserves evidence and emits a content-free recovery receipt."""
    runner, catalog_sha256 = _prepare_pool_certification_root(tmp_path)
    command = _pool_certification_command(
        tmp_path,
        alias="coding",
        revision="revision-waterfall-one",
        expected_catalog_sha256=catalog_sha256,
    )
    original = load_model_catalog(tmp_path / "models.toml")
    write_catalog = gateway_catalog.write_model_catalog

    def fail_activation(_manager: GatewayManagement, **_kwargs: object) -> bool:
        """Inject a definite precommit alias activation failure."""
        raise RuntimeError("injected activation failure")

    def fail_exact_rollback(path: Path, catalog: ModelCatalog) -> None:
        """Leave the desired catalog durable when exact preimage restoration fails."""
        if catalog == original:
            raise OSError("injected rollback failure")
        write_catalog(path, catalog)

    with monkeypatch.context() as patch:
        patch.setattr(GatewayManagement, "activate_direct_alias", fail_activation)
        patch.setattr(gateway_catalog, "write_model_catalog", fail_exact_rollback)
        failed = runner.invoke(app, command)

    assert failed.exit_code == 1
    receipt = json.loads(failed.stdout)
    assert receipt["changed"] is None
    assert receipt["data"]["status"] == "catalog_compensation_outcome_unknown"
    assert receipt["data"]["alias_activation"] == "not_committed"
    assert receipt["data"]["recovery"] == (
        "inspect the catalog digest and alias status before retrying"
    )
    assert "injected" not in failed.stdout
    assert "coding" in load_model_catalog(tmp_path / "models.toml").gateway_pools
    assert all(item.alias_id != "coding" for item in GatewayManagement(tmp_path).aliases())


def test_pool_certification_accepts_acknowledgement_lost_after_exact_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rollback write that landed before raising is reconciled as exact restoration."""
    runner, catalog_sha256 = _prepare_pool_certification_root(tmp_path)
    command = _pool_certification_command(
        tmp_path,
        alias="coding",
        revision="revision-waterfall-one",
        expected_catalog_sha256=catalog_sha256,
    )
    catalog_before = (tmp_path / "models.toml").read_bytes()
    original = load_model_catalog(tmp_path / "models.toml")
    write_catalog = gateway_catalog.write_model_catalog

    def fail_activation(_manager: GatewayManagement, **_kwargs: object) -> bool:
        """Inject a definite precommit alias activation failure."""
        raise RuntimeError("injected activation failure")

    def restore_then_raise(path: Path, catalog: ModelCatalog) -> None:
        """Persist the exact preimage and lose only its acknowledgement."""
        write_catalog(path, catalog)
        if catalog == original:
            raise OSError("injected rollback acknowledgement loss")

    with monkeypatch.context() as patch:
        patch.setattr(GatewayManagement, "activate_direct_alias", fail_activation)
        patch.setattr(gateway_catalog, "write_model_catalog", restore_then_raise)
        failed = runner.invoke(app, command)

    assert failed.exit_code == 1
    assert isinstance(failed.exception, RuntimeError)
    assert (tmp_path / "models.toml").read_bytes() == catalog_before
    assert all(item.alias_id != "coding" for item in GatewayManagement(tmp_path).aliases())


def test_pool_certification_rolls_back_snapshot_failure_before_activation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A snapshot failure restores the catalog preimage before authority can change."""
    runner, catalog_sha256 = _prepare_pool_certification_root(tmp_path)
    command = _pool_certification_command(
        tmp_path,
        alias="coding",
        revision="revision-waterfall-one",
        expected_catalog_sha256=catalog_sha256,
    )
    catalog_before = (tmp_path / "models.toml").read_bytes()
    aliases_before = GatewayManagement(tmp_path).aliases()

    def fail_snapshot(*_args: object, **_kwargs: object) -> Path:
        """Inject snapshot failure after the authored catalog write lands."""
        raise OSError("injected snapshot persistence failure")

    with monkeypatch.context() as patch:
        patch.setattr(gateway_catalog, "_write_catalog_snapshot", fail_snapshot)
        failed = runner.invoke(app, command)

    assert failed.exit_code == 1
    assert isinstance(failed.exception, OSError)
    assert (tmp_path / "models.toml").read_bytes() == catalog_before
    assert GatewayManagement(tmp_path).aliases() == aliases_before

    retried = runner.invoke(app, command)
    assert retried.exit_code == 0, retried.output
    assert json.loads(retried.stdout)["changed"] is True


def test_pool_certification_preserves_desired_catalog_for_typed_commit_unknown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a typed COMMIT ambiguity preserves desired catalog for manual recovery."""
    runner, catalog_sha256 = _prepare_pool_certification_root(tmp_path)
    command = _pool_certification_command(
        tmp_path,
        alias="coding",
        revision="revision-waterfall-one",
        expected_catalog_sha256=catalog_sha256,
    )
    activate = GatewayManagement.activate_direct_alias

    def commit_then_raise(
        manager: GatewayManagement,
        *,
        alias_id: str,
        alias_name: str,
        revision_id: str,
        pool_id: str,
        snapshot_ref: str,
        catalog_sha256: str,
        provider_connections: tuple[ProviderConnectionBinding, ...] = (),
        refusal_failover: bool = False,
    ) -> bool:
        """Commit exact authority and then simulate a lost acknowledgement."""
        activate(
            manager,
            alias_id=alias_id,
            alias_name=alias_name,
            revision_id=revision_id,
            pool_id=pool_id,
            snapshot_ref=snapshot_ref,
            catalog_sha256=catalog_sha256,
            provider_connections=provider_connections,
            refusal_failover=refusal_failover,
        )
        raise AliasActivationOutcomeUnknownError(
            alias_id=alias_id,
            revision_id=revision_id,
        )

    with monkeypatch.context() as patch:
        patch.setattr(GatewayManagement, "activate_direct_alias", commit_then_raise)
        unknown = runner.invoke(app, command)

    assert unknown.exit_code == 1
    receipt = json.loads(unknown.stdout)
    assert receipt["changed"] is None
    assert receipt["data"]["status"] == "operation_outcome_unknown"
    assert receipt["data"]["recovery"] == "inspect alias status before retrying"
    assert "coding" in load_model_catalog(tmp_path / "models.toml").gateway_pools
    alias = next(
        item for item in GatewayManagement(tmp_path).aliases() if item.alias_id == "coding"
    )
    assert alias.revision_id == "revision-waterfall-one"

    replayed = runner.invoke(app, command)
    assert replayed.exit_code == 0, replayed.output
    assert json.loads(replayed.stdout)["changed"] is False


def test_pool_certification_rejects_a_stale_catalog_digest_before_activation(
    tmp_path: Path,
) -> None:
    """Optimistic catalog authority prevents a stale pool activation."""
    runner = CliRunner()
    initialized = runner.invoke(
        app,
        ["config", "gateway", "init", "--root", str(tmp_path), "--json"],
    )
    assert initialized.exit_code == 0, initialized.output
    provider = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "provider",
            "add",
            "provider-main",
            "--provider",
            "openai-compatible",
            "--credential-env",
            "TEST_PROVIDER_KEY",
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert provider.exit_code == 0, provider.output
    for deployment_alias in ("primary", "secondary"):
        created = runner.invoke(
            app,
            [
                "config",
                "gateway",
                "alias",
                "create",
                deployment_alias,
                "--deployment",
                f"provider-main:{deployment_alias}-model",
                "--exact-model",
                "model-revision-exact",
                "--root",
                str(tmp_path),
                "--non-interactive",
                "--json",
            ],
        )
        assert created.exit_code == 0, created.output

    result = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "pool",
            "certify",
            "coding",
            "--deployment-alias",
            "primary",
            "--deployment-alias",
            "secondary",
            "--exact-model",
            "model-revision-exact",
            "--certification-id",
            "certification-one",
            "--provenance",
            "operator-reviewed deployment manifests",
            "--evidence-sha256",
            "a" * 64,
            "--certified-at",
            "2026-08-18T00:00:00Z",
            "--expected-catalog-sha256",
            "0" * 64,
            "--revision",
            "revision-waterfall-one",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )

    assert result.exit_code == 2
    assert "refresh its digest" in result.output
    assert "coding" not in load_model_catalog(tmp_path / "models.toml").gateway_pools
    assert all(item.alias_id != "coding" for item in GatewayManagement(tmp_path).aliases())


def _prepare_pool_certification_root(tmp_path: Path) -> tuple[CliRunner, str]:
    """Create two compatible deployments and return their latest catalog digest."""
    runner = CliRunner()
    initialized = runner.invoke(
        app,
        ["config", "gateway", "init", "--root", str(tmp_path), "--json"],
    )
    assert initialized.exit_code == 0, initialized.output
    provider = runner.invoke(
        app,
        [
            "config",
            "gateway",
            "provider",
            "add",
            "provider-main",
            "--provider",
            "openai-compatible",
            "--credential-env",
            "TEST_PROVIDER_KEY",
            "--base-url",
            "http://127.0.0.1:9/v1",
            "--root",
            str(tmp_path),
            "--non-interactive",
            "--json",
        ],
    )
    assert provider.exit_code == 0, provider.output
    catalog_sha256 = ""
    for deployment_alias in ("primary", "secondary"):
        created = runner.invoke(
            app,
            [
                "config",
                "gateway",
                "alias",
                "create",
                deployment_alias,
                "--deployment",
                f"provider-main:{deployment_alias}-model",
                "--exact-model",
                "model-revision-exact",
                "--root",
                str(tmp_path),
                "--non-interactive",
                "--json",
            ],
        )
        assert created.exit_code == 0, created.output
        catalog_sha256 = json.loads(created.stdout)["data"]["catalog_sha256"]
    return runner, catalog_sha256


def _pool_certification_command(
    root: Path,
    *,
    alias: str,
    revision: str,
    expected_catalog_sha256: str,
) -> list[str]:
    """Build one noninteractive certified-pool command with deterministic evidence."""
    return [
        "config",
        "gateway",
        "pool",
        "certify",
        alias,
        "--deployment-alias",
        "primary",
        "--deployment-alias",
        "secondary",
        "--exact-model",
        "model-revision-exact",
        "--certification-id",
        "certification-one",
        "--provenance",
        "operator-reviewed deployment manifests",
        "--evidence-sha256",
        "a" * 64,
        "--certified-at",
        "2026-08-18T00:00:00Z",
        "--expected-catalog-sha256",
        expected_catalog_sha256,
        "--revision",
        revision,
        "--root",
        str(root),
        "--non-interactive",
        "--json",
    ]
