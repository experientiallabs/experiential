"""Declare exp build run."""

from pathlib import Path

from exp.cli.build.options import DRY_RUN, PROJECT, SOURCE, TRACES
from exp.cli.shared.options import ROOT_OPTION


def run(
    project: str = PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = DRY_RUN,
    traces: Path | None = TRACES,
    source: str | None = SOURCE,
) -> None:
    """Preflight all five stages and run the complete build pipeline."""
    from exp.cli.build.execute import dispatch

    dispatch(project, root=root, stage=None, dry_run=dry_run, traces=traces, source=source)
