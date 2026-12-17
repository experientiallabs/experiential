"""Startup / import-isolation tests for the light CLI shell.

Each probe runs in a fresh subprocess so pytest collection of other CLI tests cannot pollute
``sys.modules``. Light paths must stay free of FastAPI, sklearn, scipy, uvicorn, and the heavy
serving / SFT / route bodies.
"""

from __future__ import annotations

import subprocess
import sys


def _run(code: str) -> None:
    """Run one isolated Python startup probe."""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_cli_import_stays_free_of_heavy_third_parties() -> None:
    """Importing the CLI shell does not load heavy serving dependencies."""
    _run(
        """
import sys
import exp.cli
banned = ("fastapi", "sklearn", "scipy", "uvicorn")
roots = {k.split(".")[0] for k in sys.modules}
bad = sorted(b for b in banned if b in roots)
assert not bad, f"heavy packages loaded on import exp.cli: {bad}"
"""
    )


def test_cli_help_stays_free_of_heavy_product_modules() -> None:
    """Rendering root help does not initialize heavy product modules."""
    _run(
        """
import sys
from typer.testing import CliRunner
from exp.cli.app import app

result = CliRunner().invoke(app, ["--help"])
assert result.exit_code == 0, result.output
banned = (
    "fastapi",
    "sklearn",
    "scipy",
    "uvicorn",
    "exp.runtime.gateway.native_server",
    "exp.build",
    "exp.eval",
    "exp.cli.route_app",
)
roots = {k.split(".")[0] for k in sys.modules}
bad = []
for name in banned:
    if name in sys.modules:
        bad.append(name)
    elif "." not in name and name in roots:
        bad.append(name)
assert not bad, f"heavy modules loaded for exp --help: {bad}"
"""
    )


def test_config_does_not_load_router_runtime_or_build() -> None:
    """Config help and telemetry leave the gateway command tree and router unloaded."""
    _run(
        """
import sys
from typer.testing import CliRunner
from exp.cli.app import app

runner = CliRunner()
assert runner.invoke(app, ["config", "--help"]).exit_code == 0
assert runner.invoke(app, ["config", "telemetry", "status"]).exit_code == 0
banned = (
    "exp.cli.gateway.app",
    "exp.runtime.router",
    "exp.build",
    "exp.eval",
    "fastapi",
    "sklearn",
    "uvicorn",
)
roots = {k.split(".")[0] for k in sys.modules}
bad = []
for name in banned:
    if name in sys.modules:
        bad.append(name)
    elif "." not in name and name in roots:
        bad.append(name)
assert not bad, f"light commands pulled: {bad}"
"""
    )


def test_build_stage_help_does_not_import_execution() -> None:
    """All stage help is declaration-only and leaves provider-backed services unloaded."""
    _run(
        """
import sys
from typer.testing import CliRunner
from exp.cli.app import app
for stage in ("prepare", "analyze", "ground", "sample", "export", "run"):
    result = CliRunner().invoke(app, ["build", stage, "--help"])
    assert result.exit_code == 0, result.output
assert "exp.cli.build.execute" not in sys.modules
assert "exp.build.service" not in sys.modules
assert "exp.build.prepare.service" not in sys.modules
assert "exp.eval" not in sys.modules
"""
    )


def test_eval_help_does_not_load_execution() -> None:
    """No evaluation help path needs the Harbor runner or a provider client."""
    _run(
        """
import sys
from typer.testing import CliRunner
from exp.cli.app import app
for command in ([], ["run"], ["judge"]):
    assert CliRunner().invoke(app, ["eval", *command, "--help"]).exit_code == 0
for name in ("exp.cli.eval.execute", "exp.eval", "exp.build", "exp.runtime.harbor", "harbor"):
    assert name not in sys.modules, name
"""
    )


def test_router_selection_imports_resolve_lazily() -> None:
    """Expose selection activation without restoring a router HTTP server."""
    _run(
        """
import exp.runtime.router as router
import exp
assert not {"create_router_endpoint", "create_project_router_app"}.intersection(dir(router))
assert {"load_project_router", "load_router"}.issubset(dir(exp))
try:
    getattr(router, "p17_unknown_router_export")
except AttributeError:
    pass
else:
    raise AssertionError("unknown router export resolved")
from exp import load_router
from exp.runtime.router.application import load_router as nested_load_router
assert load_router.__module__ == "exp.runtime.router.application"
assert load_router is nested_load_router
"""
    )
