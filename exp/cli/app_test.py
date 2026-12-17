"""Tests for the supported command surface exposed by the root Typer application."""

from __future__ import annotations

import importlib

import pytest
from typer import Context
from typer.core import TyperGroup
from typer.main import get_group
from typer.testing import CliRunner

from exp.cli.app import app
from exp.common.core.host_scope import HostScopeError

EXPECTED_SUBCOMMANDS = {
    "build": {"prepare", "analyze", "ground", "sample", "export", "run"},
    "capture": set(),
    "config": {"budget", "gateway", "providers", "telemetry"},
    "eval": {"run", "judge"},
}


def test_root_cli_and_subgroups_are_exact() -> None:
    """Prove the root command and nested subgroup surfaces remain exact.

    The test enumerates the public root commands and then verifies each configured subgroup exposes
    only its approved child commands.
    """
    root = get_group(app)
    root_context = Context(root)
    assert set(root.list_commands(root_context)) == {
        "build",
        "capture",
        "code",
        "config",
        "eval",
        "login",
        "run",
    }

    for name, expected in EXPECTED_SUBCOMMANDS.items():
        command = root.get_command(root_context, name)
        assert isinstance(command, TyperGroup)
        context = Context(command, parent=root_context, info_name=name)
        assert set(command.list_commands(context)) == expected


@pytest.mark.parametrize("arguments", [["optimize"], ["optimize", "router"], ["optimize", "model"]])
def test_removed_optimizer_commands_are_rejected(arguments: list[str]) -> None:
    """Removed optimizer commands fail during parsing without starting another workflow."""
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 2
    assert "No such command 'optimize'" in result.output


@pytest.mark.parametrize("arguments", [["eval", "compare"], ["config", "judge"]])
def test_absent_evaluation_commands_fail_during_parsing(arguments: list[str]) -> None:
    """An evaluation command cannot fall through to another workflow."""
    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 2
    assert f"No such command '{arguments[-1]}'" in result.output


def test_a_project_owned_by_another_machine_exits_with_its_explanation(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The single-host refusal is an operator message and exit status, never a traceback."""

    def refuse() -> None:
        """Stand in for a command whose first coordinated write is refused."""
        raise HostScopeError("coordinated by another machine; run on one machine")

    root = importlib.import_module("exp.cli.app")  # the package re-exports the Typer as `app`
    monkeypatch.setattr(root, "app", refuse)
    monkeypatch.setattr(root, "load_env_file", lambda: None)
    with pytest.raises(SystemExit) as exited:
        root.main()
    assert exited.value.code == 1
    assert capsys.readouterr().err == "Error: coordinated by another machine; run on one machine\n"
