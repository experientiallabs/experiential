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
    "exp.simulation.serving.server",
    "exp.optimize.model",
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


def test_config_does_not_load_router_runtime_or_optimizer() -> None:
    """Telemetry configuration stays independent of router product owners."""
    _run(
        """
import sys
from typer.testing import CliRunner
from exp.cli.app import app

runner = CliRunner()
assert runner.invoke(app, ["config", "telemetry", "status"]).exit_code == 0
banned = (
    "exp.runtime.router",
    "exp.optimize.router",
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


def test_build_stage_help_does_not_import_execution_or_evaluation() -> None:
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
assert "exp.optimize.build.service" not in sys.modules
assert "exp.optimize.evaluation" not in sys.modules
"""
    )


def test_runtime_rag_refresh_public_imports_resolve_without_eager_router_import() -> None:
    """Resolve runtime refresh services without loading router application code eagerly."""
    _run(
        """
import sys
import exp.simulation.retrieval as retrieval
names = {"RuntimeRAGRefresh", "RuntimeTraceStitchingError", "refresh_runtime_trace_rag"}
assert names.issubset(dir(retrieval))
assert "exp.runtime.router" not in sys.modules
try:
    getattr(retrieval, "unknown_retrieval_export")
except AttributeError:
    pass
else:
    raise AssertionError("unknown retrieval export resolved")
from exp.simulation.retrieval import RuntimeRAGRefresh, refresh_runtime_trace_rag
from exp.simulation.retrieval.refresh import RuntimeRAGRefresh as nested_refresh_type
from exp.simulation.retrieval.refresh import refresh_runtime_trace_rag as nested_refresh
assert RuntimeRAGRefresh is nested_refresh_type
assert refresh_runtime_trace_rag is nested_refresh
"""
    )


def test_world_model_public_import_resolves_after_lazy_package_import() -> None:
    """Resolve the public world-model loader through the lazy package export."""
    _run(
        """
from exp.simulation.world_model import load_world_model
assert callable(load_world_model)
assert load_world_model.__module__ == "exp.simulation.world_model.application"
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
