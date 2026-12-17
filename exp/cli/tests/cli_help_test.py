"""Regression coverage for the supported customer CLI help surface."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from exp.cli.app import app


@pytest.mark.parametrize(
    "argv",
    [
        ["--help"],
        ["build", "--help"],
        ["eval", "--help"],
        ["eval", "run", "--help"],
        ["eval", "judge", "--help"],
        ["run", "--help"],
        ["login", "--help"],
        ["config", "telemetry", "--help"],
        ["config", "budget", "--help"],
        ["config", "providers", "--help"],
    ],
    ids=[
        "root",
        "build",
        "eval",
        "eval-run",
        "eval-judge",
        "run",
        "login",
        "telemetry",
        "budget",
        "providers",
    ],
)
def test_help_renders_only_user_facing_descriptions(argv: list[str]) -> None:
    """Command help exposes the approved surface without docstring scaffolding."""
    result = CliRunner().invoke(app, argv)

    assert result.exit_code == 0, result.output
    for marker in ("Args:", "Returns:", "Inputs accepted by this callable"):
        assert marker not in result.output
