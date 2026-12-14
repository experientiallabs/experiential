"""Declare the five build stages and their whole-pipeline command."""

from pathlib import Path

import typer

from exp.cli.shared.options import ROOT_OPTION

build_app = typer.Typer(
    help="Prepare traces, analyze environments, ground simulations, sample tasks, and export.",
    no_args_is_help=True,
)
_PROJECT = typer.Argument(..., metavar="PROJECT", help="Local project name.")
_TRACES = typer.Option(None, "--traces", help="Local UTF-8 JSON/JSONL source export.")
_SOURCE = typer.Option(
    None, "--source", help="Declared source format, for example chat-json or otlp."
)
_DRY_RUN = typer.Option(False, "--dry-run", help="Preview stage readiness and estimated cost.")


@build_app.command()
def prepare(
    project: str = _PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = _DRY_RUN,
    traces: Path | None = _TRACES,
    source: str | None = _SOURCE,
) -> None:
    """Preprocess and clean traces, preserving provenance and exclusions."""
    from exp.cli.build.execute import dispatch

    dispatch(project, root=root, stage="prepare", dry_run=dry_run, traces=traces, source=source)


@build_app.command()
def analyze(project: str = _PROJECT, root: Path = ROOT_OPTION, dry_run: bool = _DRY_RUN) -> None:
    """Analyze traces to identify and describe shared environments."""
    from exp.cli.build.execute import dispatch

    dispatch(project, root=root, stage="analyze", dry_run=dry_run)


@build_app.command()
def ground(project: str = _PROJECT, root: Path = ROOT_OPTION, dry_run: bool = _DRY_RUN) -> None:
    """Build grounded simulation rules, memory, and context per environment."""
    from exp.cli.build.execute import dispatch

    dispatch(project, root=root, stage="ground", dry_run=dry_run)


@build_app.command()
def sample(project: str = _PROJECT, root: Path = ROOT_OPTION, dry_run: bool = _DRY_RUN) -> None:
    """Construct and validate tasks with initial conditions, objectives, and rubrics."""
    from exp.cli.build.execute import dispatch

    dispatch(project, root=root, stage="sample", dry_run=dry_run)


@build_app.command()
def export(project: str = _PROJECT, root: Path = ROOT_OPTION, dry_run: bool = _DRY_RUN) -> None:
    """Export runnable Harbor task packages."""
    from exp.cli.build.execute import dispatch

    dispatch(project, root=root, stage="export", dry_run=dry_run)


@build_app.command()
def run(
    project: str = _PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = _DRY_RUN,
    traces: Path | None = _TRACES,
    source: str | None = _SOURCE,
) -> None:
    """Preflight all five stages and run the complete build pipeline."""
    from exp.cli.build.execute import dispatch

    dispatch(project, root=root, stage=None, dry_run=dry_run, traces=traces, source=source)
