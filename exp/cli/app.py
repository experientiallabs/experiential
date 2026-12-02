"""Compose the supported root CLI surface."""

from __future__ import annotations

import logging
from pathlib import Path

import typer

from exp.cli.auth import login
from exp.cli.build.app import build
from exp.cli.capture.app import capture_app
from exp.cli.code.app import CODE_CONTEXT_SETTINGS, CODE_HELP, code
from exp.cli.config.app import config_app
from exp.cli.evaluation.app import evaluate
from exp.cli.gateway.home import default_gateway
from exp.cli.gateway.serve import (
    DEFAULT_GATEWAY_PORT,
    DEFAULT_GRACEFUL_TIMEOUT_SECONDS,
    DEFAULT_MAX_ACTIVE_REQUESTS,
    run,
)
from exp.cli.shared.defer import add_deferred_typer
from exp.cli.shared.options import ROOT_OPTION
from exp.common.config import load_env_file
from exp.common.core.host_scope import HostScopeError

app = typer.Typer(
    help="Build grounded simulations, optimize model use, and serve routers locally.",
    invoke_without_command=True,
)
app.add_typer(config_app, name="config")
app.add_typer(capture_app, name="capture")
add_deferred_typer(
    app,
    name="optimize",
    module="exp.cli.optimize.app",
    attr="optimize_app",
    help="Optimize supported frozen project artifacts.",
    known_names=("router", "model"),
)
add_deferred_typer(
    app,
    name="traces",
    module="exp.cli.traces.app",
    attr="traces_app",
    help="List, open and search hosted traces, sessions and requests with the exp login key.",
    known_names=("list", "get", "search", "sessions", "requests"),
)
app.command("eval", help="Evaluate models on a project and inspect saved results.")(evaluate)
app.command("build", help="Import traces, mine scenarios, and build a grounded world model.")(build)
app.command("run", help="Run the local gateway, optionally with one project-backed alias.")(run)
app.command("code", help=CODE_HELP, context_settings=CODE_CONTEXT_SETTINGS, add_help_option=False)(
    code
)
app.command(
    "login",
    help="Sign in to Experiential Cloud through Platform and sync account models.",
)(login)


@app.callback()
def root_callback(
    ctx: typer.Context,
    project: str | None = typer.Option(
        None,
        "--project",
        help="Expose one frozen project as the gateway's project-backed alias.",
    ),
    root: Path = ROOT_OPTION,
    policy: str | None = typer.Option(
        None,
        "--policy",
        help="Exact frozen policy ID used with --project.",
    ),
    port: int = typer.Option(DEFAULT_GATEWAY_PORT, "--port", min=1, max=65_535),
    ghost: bool = typer.Option(
        False,
        "--ghost",
        help="Disable project journaling while keeping gateway accounting enabled.",
    ),
    non_interactive: bool = typer.Option(
        False,
        "--non-interactive",
        help="Never open first-run prompts.",
    ),
    json_output: bool = typer.Option(False, "--json", help="Write a versioned launch receipt."),
    check: bool = typer.Option(
        False,
        "--check",
        help="Validate gateway readiness and exit without binding.",
    ),
    graceful_timeout: float = typer.Option(
        DEFAULT_GRACEFUL_TIMEOUT_SECONDS,
        "--graceful-timeout",
        min=0.1,
        help="Seconds to drain admitted gateway work during shutdown.",
    ),
    max_active_requests: int = typer.Option(
        DEFAULT_MAX_ACTIVE_REQUESTS,
        "--max-active-requests",
        min=1,
        help="Maximum concurrently admitted requests.",
    ),
) -> None:
    """Open the default gateway home screen when no subcommand was selected.

    Args:
        ctx: Click context used to distinguish the home screen from subcommands.
        project: Optional frozen project to expose as a gateway alias.
        root: Local artifact and gateway root.
        policy: Optional exact policy for the project-backed alias.
        port: Loopback TCP port used by the gateway.
        ghost: Whether project journaling is disabled for the project-backed alias.
        non_interactive: Whether prompts are forbidden.
        json_output: Whether startup output must be JSON only.
        check: Whether to validate readiness without binding.
        graceful_timeout: Gateway shutdown drain bound in seconds.
        max_active_requests: Concurrent-admission bound for the data plane.
    """
    if ctx.invoked_subcommand is not None:
        return
    default_gateway(
        root=root,
        project=project,
        policy=policy,
        port=port,
        ghost=ghost,
        non_interactive=non_interactive,
        json_output=json_output,
        check=check,
        graceful_timeout=graceful_timeout,
        max_active_requests=max_active_requests,
    )


def _quiet_http_logs() -> None:
    """Cap noisy per-request loggers at WARNING."""
    for name in ("httpx", "httpcore", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)


def main() -> None:
    """Load local environment settings, quiet HTTP logs, and dispatch the CLI.

    The explicit entrypoint keeps environment loading out of import time, so library imports
    cannot mutate an operator's process environment.

    A project shared with another machine is refused by every coordinated write; that refusal is
    an operator decision, not a defect, so it prints its explanation instead of a traceback.
    """
    load_env_file()
    _quiet_http_logs()
    try:
        app()
    except HostScopeError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
