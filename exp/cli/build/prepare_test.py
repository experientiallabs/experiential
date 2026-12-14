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
