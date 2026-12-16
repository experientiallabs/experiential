"""Exercise preparation and exact replay from the CLI."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from exp.cli.app import app


def test_prepare_cli_dry_run_execute_and_replay_without_provider_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drive actual CLI preparation and inspect the persisted report and exact checkpoint replay."""
    import socket

    from exp.build.prepare import service as prepare
    from exp.runtime.models import RuntimeModelCatalog

    def forbid_connection(*_args: object, **_kwargs: object) -> None:
        """Local preparation never initializes providers or opens network connections."""
        pytest.fail("prepare attempted provider setup or network access")

    monkeypatch.setattr(socket.socket, "connect", forbid_connection)
    monkeypatch.setattr(RuntimeModelCatalog, "__init__", forbid_connection)
    monkeypatch.setattr(prepare, "installed_execution_revision", lambda: "cli-prepare-tests-v1")
    source = tmp_path / "source.json"
    source.write_text(
        '{"id":"one","messages":[{"role":"user","content":"hello"},'
        '{"role":"assistant","content":"world"}]}'
    )
    root = tmp_path / "root"
    args = [
        "build",
        "prepare",
        "support",
        "--root",
        str(root),
        "--traces",
        str(source),
        "--source",
        "chat-json",
    ]
    runner = CliRunner()
    preview = runner.invoke(app, [*args, "--dry-run"])
    assert preview.exit_code == 0, preview.output
    assert "Accepted: 1 traces" in preview.output and "$0.000000" in preview.output
    assert not root.exists()
    executed = runner.invoke(app, args)
    assert executed.exit_code == 0, executed.output
    assert "Checkpoint:" in executed.output and "Report:" in executed.output
    reports = list(root.rglob("report.txt"))
    assert len(reports) == 1 and '"accepted_traces": 1' in reports[0].read_text()
    replay = runner.invoke(app, args)
    assert replay.exit_code == 0 and replay.output == executed.output
    reused = runner.invoke(app, [*args, "--dry-run"])
    assert "Reuse: exact completed checkpoint" in reused.output


def test_prepare_rejects_partial_input_selection(tmp_path: Path) -> None:
    """Explicit source format and path are an indivisible input selection."""
    result = CliRunner().invoke(
        app,
        ["build", "prepare", "support", "--root", str(tmp_path / "root"), "--source", "chat-json"],
    )
    assert result.exit_code != 0 and "supply both" in result.output
    assert not (tmp_path / "root").exists()


def test_multiple_named_exports_preview_publish_and_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Combined preparation keeps prompt-only input and offers private transfer."""
    from exp.build.prepare import service

    monkeypatch.setattr(service, "installed_execution_revision", lambda: "collection-cli-test")
    first = tmp_path / "one.jsonl"
    second = tmp_path / "two.jsonl"
    first.write_text(
        '{"id":"1","messages":[{"role":"user","content":"ask john@example.com"}]}\n{bad json}\n'
    )
    second.write_text(
        '{"id":"1","messages":[{"role":"user","content":"Other"},{"role":"assistant","content":"answer"}]}'
    )
    bundle = tmp_path / "export.json"
    root = tmp_path / "output"
    args = [
        "build",
        "prepare",
        "project",
        "--root",
        str(root),
        "--traces",
        str(first),
        "--source",
        "chat-json",
        "--source-id",
        "one",
        "--traces",
        str(second),
        "--source",
        "chat-json",
        "--source-id",
        "two",
        "--redact",
        "email",
        "--bundle-out",
        str(bundle),
    ]
    runner = CliRunner()
    for verbose in (False, True):
        result = runner.invoke(app, [*args, "--dry-run", *(["--verbose"] if verbose else [])])
        assert result.exit_code == 0, result.output
        assert "john@example.com" not in result.output and "bad json" not in result.output
        for label in (
            "one (chat-json)",
            "two (chat-json)",
            "Requests: 2",
            "Unanswered: 1",
            "Replayable exchanges: 1",
            "Redaction: B",
            "$0.000000",
            "Output: prepared-",
        ):
            assert label in result.output
        assert ("one record 1:" in result.output) == verbose
        assert not root.exists() and not bundle.exists()
    saved = runner.invoke(app, args)
    assert saved.exit_code == 0, saved.output
    assert "john@example.com" not in bundle.read_text()
    first.unlink()
    second.unlink()
    fresh = tmp_path / "fresh"
    restore = ["build", "prepare", "other", "--root", str(fresh), "--restore", str(bundle)]
    inspected = runner.invoke(app, [*restore, "--dry-run"])
    assert inspected.exit_code == 0, inspected.output
    assert not fresh.exists()
    restored = runner.invoke(app, restore)
    assert restored.exit_code == 0, restored.output
    assert (
        restored.output.split("Checkpoint: ")[1].split()[0]
        == saved.output.split("Checkpoint: ")[1].split()[0]
    )


def test_run_checks_all_stages_with_multiple_inputs(tmp_path: Path) -> None:
    """Even a valid multi-source preview cannot trigger a partial whole build."""
    source = tmp_path / "chat.json"
    source.write_text('{"messages":[{"role":"user","content":"question"}]}')
    root = tmp_path / "root"
    args = [
        "build",
        "run",
        "project",
        "--root",
        str(root),
        "--dry-run",
        "--verbose",
        "--redaction",
        "C",
    ]
    for tag in ("one", "two"):
        args.extend(["--traces", str(source), "--source", "chat-json", "--source-id", tag])
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1, result.output
    assert "Analysis gateway unavailable" in result.output
    assert "Input: planned sample checkpoint" in result.output
    assert "Requests: 2" in result.output and "Redaction: C" in result.output
    assert not root.exists()
