"""Command boundary checks for local authorization and trusted analysis configuration."""

from pathlib import Path

import pytest
import tomli_w
from typer.testing import CliRunner

from exp.build.analyze import service
from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.errors.evidence_test import record
from exp.build.analyze.tests.support import (
    KEY_ENV,
    StateGateway,
    fixed_input,
    prepared_project,
    state_input,
)
from exp.build.prepare.service_test import execute, source_file
from exp.cli.app import app
from exp.cli.build.analysis_test import _reference


def test_embedding_toml_and_missing_consent_never_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prompt before any credential access, including with an explicitly pinned remote alias."""
    store, upstream = prepared_project(tmp_path)
    monkeypatch.setattr(service, "installed_execution_revision", lambda: "test")
    monkeypatch.delenv(KEY_ENV, raising=False)
    inputs = fixed_input()
    gateway = state_input().gateway.model_dump(mode="json")
    gateway["models"][inputs.embedding_model]["input_usd_per_million"] = 100000.0
    config = tmp_path / "settings.toml"
    config.write_text(tomli_w.dumps({"gateway": gateway}))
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
    assert "errors.extract" not in dry.output
    assert "tools.embed" in dry.output and "Unique tools: 2" in dry.output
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


def test_reuse_cli_accepts_grouped_state_options_without_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run actual offline preview and publication, without requiring live aliases."""
    store, upstream = prepared_project(tmp_path)
    config = state_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    saved = service.execute_analyze(
        store,
        upstream,
        config,
        service.plan_analyze(store, upstream, config),
        transport=StateGateway(),
    )
    monkeypatch.delenv(KEY_ENV)
    runner = CliRunner()
    path = tmp_path / "analysis.toml"
    path.write_text("[families]\nsimilarity=0.6\n[state]\nweight=0.2\n")
    args = [
        "build",
        "analyze",
        "demo",
        "--root",
        str(store.paths.root),
        "--reuse-features",
        saved.artifact_id + "@" + saved.sha256,
        "--config",
        str(path),
        "--state-ambiguity",
        "0.4",
        "0.6",
        "--state-weight",
        "0.5",
        "--max-contradictions",
        "0",
        "--tool-min-neighbors",
        "3",
        "--family-min-neighbors",
        "4",
    ]
    before = store.artifacts.list_ids()
    dry = runner.invoke(app, [*args, "--dry-run"])
    assert dry.exit_code == 0, dry.output
    assert "New model calls: 0" in dry.output and "Families: 1" in dry.output
    assert "weight 0.5" in dry.output and "Contradiction limit: 0" in dry.output
    assert store.artifacts.list_ids() == before
    published = runner.invoke(app, args)
    assert published.exit_code == 0, published.output
    result = load_analyzed_corpus(store, _reference(published.output))
    assert result.binding.reused_from == saved and result.binding.upstream == upstream
    assert result.binding.policy.state_weight == 0.5
    assert result.binding.policy.min_neighbors == 3
    assert result.binding.policy.family_min_neighbors == 4
    assert result.report.spent_usd == 0 and result.report.state_requests == 2
    for extra in (
        ["--input", upstream.artifact_id],
        ["--errors", "flagged"],
        ["--decision-model", "other"],
        ["--state-vocabulary", "state.toml"],
        ["--error-vocabulary", "actor.toml"],
    ):
        reject = runner.invoke(app, [*args, *extra])
        assert reject.exit_code == 2, reject.output


def test_dbscan_neighbor_overrides_are_independent(tmp_path: Path) -> None:
    """Each flag overrides only its own TOML setting and requires at least two neighbors."""
    store, upstream = prepared_project(tmp_path)
    config = tmp_path / "analysis.toml"
    config.write_text(
        tomli_w.dumps(
            {
                "gateway": state_input().gateway.model_dump(mode="json"),
                "tools": {"min_neighbors": 3},
                "families": {"clustering": "dbscan", "min_neighbors": 4},
            }
        )
    )
    runner = CliRunner()
    args = [
        "build",
        "analyze",
        "demo",
        "--root",
        str(store.paths.root),
        "--input",
        upstream.artifact_id,
        "--config",
        str(config),
        "--dry-run",
    ]
    for flag, tools, families in (
        ("--tool-min-neighbors", 5, 4),
        ("--family-min-neighbors", 3, 5),
    ):
        preview = runner.invoke(app, [*args, flag, "5"])
        assert preview.exit_code == 0, preview.output
        assert f"Tool minimum neighbors: {tools}" in preview.output
        assert f"Family minimum neighbors: {families}" in preview.output
        invalid = runner.invoke(app, [*args, flag, "1"])
        assert invalid.exit_code == 2 and flag in invalid.output
    assert not store.paths.runtime_directory.exists()


def test_analysis_state_options_visible_in_help_and_preview(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI flags override grouped settings before pricing a fresh decision pass."""
    store, upstream = prepared_project(tmp_path)
    monkeypatch.delenv(KEY_ENV, raising=False)
    runner = CliRunner()
    help_text = runner.invoke(app, ["build", "analyze", "--help"], terminal_width=160)
    assert help_text.exit_code == 0
    assert "--error-model" not in help_text.output and "flagged" not in help_text.output
    for flag in (
        "--decision-model",
        "--state-vocabulary",
        "--error-vocabulary",
        "--tool-min-neighbors",
        "--family-min-neighbors",
        "--state-ambiguity",
        "--state-weight",
        "--max-contradictions",
        "--strict-state",
        "--reuse-features",
    ):
        assert flag in help_text.output
    path = tmp_path / "analysis.toml"
    path.write_text(
        tomli_w.dumps(
            {
                "gateway": state_input().gateway.model_dump(mode="json"),
                "state": {"threshold": 0.75},
                "families": {"similarity": 0.6},
            }
        )
    )
    preview = runner.invoke(
        app,
        [
            "build",
            "analyze",
            "demo",
            "--root",
            str(store.paths.root),
            "--input",
            upstream.artifact_id,
            "--config",
            str(path),
            "--decision-model",
            "clef",
            "--state",
            "--state-ambiguity",
            "0.4",
            "0.6",
            "--family-clustering",
            "dbscan",
            "--dry-run",
        ],
    )
    assert preview.exit_code == 0, preview.output
    assert "state.decide" in preview.output and "Families: dbscan at 0.6" in preview.output
    assert "unknown [0.4, 0.6]" in preview.output
    assert not store.paths.runtime_directory.exists()


def test_unsupported_error_controls_fail_before_dispatch(tmp_path: Path) -> None:
    """Reject unsupported error settings before reading credentials or creating receipts."""
    store, upstream = prepared_project(tmp_path)
    runner = CliRunner()
    path = tmp_path / "analysis.toml"
    args = [
        "build",
        "analyze",
        "demo",
        "--root",
        str(store.paths.root),
        "--input",
        upstream.artifact_id,
        "--config",
        str(path),
        "--yes",
    ]
    gateway = fixed_input().gateway.model_dump(mode="json")
    path.write_text(tomli_w.dumps({"gateway": gateway}))
    for flag, value in (("--errors", "flagged"), ("--errors", "all"), ("--error-model", "chat")):
        result = runner.invoke(app, [*args, flag, value])
        assert result.exit_code == 2 and flag.removeprefix("--") in result.output, result.output
    for invalid in (
        {"mode": "all"},
        {"mode": "flagged"},
        {"mode": "screened"},
        {"model": "chat"},
        {"cluster_incidents": False},
        {"incident_similarity": 0.5},
        {"max_incidents": 3},
    ):
        path.write_text(tomli_w.dumps({"gateway": gateway, "errors": invalid}))
        result = runner.invoke(app, args)
        assert result.exit_code == 2 and "errors" in result.output, result.output
    assert not store.paths.runtime_directory.exists()


def test_decisions_are_enabled_by_default_and_billed_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise grouped settings and overrides on an eligible action with no gateway key."""
    monkeypatch.delenv(KEY_ENV, raising=False)
    store, upstream = execute(tmp_path / "root", source_file(tmp_path, [record("example")]))
    gateway = state_input().gateway.model_dump(mode="json")
    config = tmp_path / "decisions.toml"
    args = [
        "build",
        "analyze",
        "support",
        "--root",
        str(store.paths.root),
        "--input",
        upstream.artifact_id,
        "--config",
        str(config),
        "--dry-run",
    ]
    runner = CliRunner()
    config.write_text(tomli_w.dumps({"gateway": gateway}))
    preview = runner.invoke(app, args)
    assert (
        preview.exit_code == 0
        and "errors.turn" not in preview.output
        and "errors.request" in preview.output
        and "state.decide" in preview.output
        and "Decision model: clef" in preview.output
    )
    wrong = runner.invoke(app, [*args, "--decision-model", "other"])
    assert wrong.exit_code == 2 and "clef" in wrong.output
    enabled = runner.invoke(
        app,
        [
            *args,
            "--no-state",
            "--errors",
            "decision",
            "--error-ambiguity",
            "0.1",
            "0.9",
        ],
    )
    assert enabled.exit_code == 0, enabled.output
    assert (
        "errors.turn" not in enabled.output
        and "errors.request" in enabled.output
        and "state.decide" not in enabled.output
    )
    assert "unknown [0.1, 0.9]" in enabled.output
    config.write_text(
        tomli_w.dumps(
            {
                "gateway": gateway,
                "state": {"enabled": False},
                "errors": {"mode": "decision", "ambiguity": [0.1, 0.9]},
            }
        )
    )
    assert runner.invoke(app, args).output == enabled.output
    disabled = runner.invoke(app, [*args, "--errors", "off"])
    assert (
        disabled.exit_code == 0
        and "errors.turn" not in disabled.output
        and "errors.request" not in disabled.output
    )
    assert not store.paths.runtime_directory.exists()


def test_vocabulary_flags_override_missing_toml_files_before_dispatch(tmp_path: Path) -> None:
    """Check both paths through a real preview and refuse unreadable overrides."""
    store, ref = prepared_project(tmp_path)
    path = tmp_path / "analysis.toml"
    path.write_text(
        tomli_w.dumps(
            {
                "gateway": state_input().gateway.model_dump(mode="json"),
                "state": {"vocabulary": "absent-state.toml"},
                "errors": {"vocabulary": "absent-errors.toml"},
            }
        )
    )
    root = Path(__file__).parents[2] / "build" / "analyze"
    args = [
        "build",
        "analyze",
        "demo",
        "--root",
        str(store.paths.root),
        "--input",
        ref.artifact_id,
        "--config",
        str(path),
        "--dry-run",
    ]
    runner = CliRunner()
    for kind, folder in (("state", "state"), ("error", "errors")):
        missing = runner.invoke(app, args, terminal_width=180)
        assert missing.exit_code == 2 and f"Cannot read {kind} vocabulary" in missing.output
        args.extend([f"--{kind}-vocabulary", str(root / folder / f"example_{kind}_questions.toml")])
    preview = runner.invoke(app, args)
    assert preview.exit_code == 0, preview.output
    assert "state.decide" in preview.output and "errors.request" in preview.output
    assert not store.paths.runtime_directory.exists()
