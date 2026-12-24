"""Compose the trace preparation and environment build commands."""

import typer

from exp.cli.build.analyze import analyze
from exp.cli.build.export import export
from exp.cli.build.ground import ground
from exp.cli.build.prepare import prepare
from exp.cli.build.run import run
from exp.cli.build.sample import sample

build_app = typer.Typer(
    help="Prepare traces, analyze environments, ground simulations, sample tasks, and export.",
    no_args_is_help=True,
)

build_app.command()(prepare)
build_app.command()(analyze)
build_app.command()(ground)
build_app.command()(sample)
build_app.command()(export)
build_app.command()(run)
