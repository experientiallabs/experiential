"""Behavioral coverage for unavailable build stages and the CLI cutover."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from exp.cli.app import app

COMMANDS = ("prepare", "analyze", "ground", "sample", "export", "run")


@pytest.mark.parametrize("command", COMMANDS)
def test_stage_help_describes_project_root_and_preview(command: str) -> None:
    """Every stage and the pipeline expose the same minimal invocation shape."""
    result = CliRunner().invoke(app, ["build", command, "--help"])
    assert result.exit_code == 0, result.output
    assert "PROJECT" in result.output
    assert "--root" in result.output
    assert "--dry-run" in result.output


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize("dry_run", [False, True])
def test_unavailable_stages_fail_without_writes_or_provider_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, dry_run: bool
) -> None:
    """Execution and preview never construct provider clients or create completed evidence."""
    import socket

    from exp.runtime.models import RuntimeModelCatalog

    def forbid_connection(*_args: object, **_kwargs: object) -> None:
        """Any network connection would violate the stub's provider-free contract."""
        pytest.fail("build stub attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", forbid_connection)
    monkeypatch.setattr(RuntimeModelCatalog, "__init__", forbid_connection)
    root = tmp_path / "absent-root"
    arguments = ["build", command, "support", "--root", str(root)]
    if dry_run:
        arguments.append("--dry-run")
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code != 0, result.output
    assert {"prepare": "requires --traces", "analyze": "requires --input"}.get(
        command, "not implemented"
    ) in result.output
    assert not root.exists()
    if dry_run:
        assert (
            "Estimated cost: $0.000000" if command == "prepare" else "Estimated cost: unavailable"
        ) in result.output
        if command not in {"prepare", "run"}:
            assert "$0" not in result.output
        assert "checkpoints written" in result.output
    if command == "run":
        output = " ".join(result.output.replace("│", " ").split())
        for stage in COMMANDS[2:-1]:
            assert f"{stage}: not implemented" in output


@pytest.mark.parametrize("command", COMMANDS)
def test_invalid_project_is_rejected_before_any_state(tmp_path: Path, command: str) -> None:
    """Unsafe project identifiers never become paths, including during preview."""
    result = CliRunner().invoke(
        app, ["build", command, "../outside", "--root", str(tmp_path), "--dry-run"]
    )
    assert result.exit_code != 0
    assert "invalid project ID" in result.output
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "arguments", [["build", "support"], ["build", "support", "--traces", "traces.json"]]
)
def test_flat_build_invocation_is_not_a_compatibility_route(arguments: list[str]) -> None:
    """A project cannot silently dispatch the removed end-to-end build command."""
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 2
    assert "No such command 'support'" in result.output
