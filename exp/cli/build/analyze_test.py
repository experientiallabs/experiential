"""Command boundary checks for local authorization and trusted analysis configuration."""

from pathlib import Path

import pytest
import tomli_w
from typer.testing import CliRunner

from exp.build.analyze import service
from exp.build.analyze.tests.support import KEY_ENV, fixed_input, prepared_project
from exp.cli.app import app


def test_fixed_bank_toml_and_missing_consent_never_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prompt before any credential access, including with an explicitly pinned remote alias."""
    store, upstream = prepared_project(tmp_path)
    monkeypatch.setattr(service, "installed_execution_revision", lambda: "test")
    monkeypatch.delenv(KEY_ENV, raising=False)
    inputs = fixed_input()
    assert inputs.tagging.bank is not None
    bank = tmp_path / "bank.toml"
    bank.write_text(tomli_w.dumps(inputs.tagging.bank.model_dump(mode="json", exclude_none=True)))
    gateway = inputs.gateway.model_dump(mode="json")
    gateway["models"][inputs.llm_model]["input_usd_per_million"] = 1000.0
    config = tmp_path / "settings.toml"
    config.write_text(
        tomli_w.dumps({"tagging": {"bank": bank.name, "mode": "fixed"}, "gateway": gateway})
    )
    args = [
        "build",
        "analyze",
        "demo",
        "--input",
        upstream.artifact_id,
        "--config",
        str(config),
        "--root",
        str(store.paths.root),
    ]
    runner = CliRunner()
    dry = runner.invoke(app, [*args, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "discovery.author" not in dry.output
    assert "tagging.environment" in dry.output and "review" in dry.output
    assert "Expected cost" in dry.output and "Upper bound" in dry.output
    assert "Hard cap" in dry.output
    limited = runner.invoke(app, [*args, "--dry-run", "--max-usd", "0.01"])
    assert limited.exit_code == 0, limited.output
    assert "Hard cap" in limited.output and "$0.010000" in limited.output
    assert "exceeds the remaining" in limited.output
    denied = runner.invoke(app, args)
    assert denied.exit_code != 0 and "--yes" in denied.output, denied.output
    assert KEY_ENV not in denied.output and not store.paths.runtime_directory.exists()
    config.write_text('sensitive_fake_value="never-display"')
    invalid = runner.invoke(app, [*args, "--dry-run"])
    assert invalid.exit_code == 2 and "Invalid analysis settings" in invalid.output
    assert "sensitive_fake_value" not in invalid.output and "never-display" not in invalid.output
    assert not store.paths.runtime_directory.exists()


def test_bad_checkpoint_pin_and_restore_conflict_do_not_write(tmp_path: Path) -> None:
    """A supplied digest cannot be silently replaced with a different local manifest."""
    store, upstream = prepared_project(tmp_path)
    args = [
        "build",
        "analyze",
        "demo",
        "--root",
        str(store.paths.root),
        "--input",
        upstream.artifact_id + "@" + "0" * 64,
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2 and "digest changed" in result.output
    conflict = CliRunner().invoke(app, [*args, "--restore", "transfer.json"])
    assert conflict.exit_code == 2 and "Use --restore" in conflict.output
    assert not store.paths.runtime_directory.exists()
