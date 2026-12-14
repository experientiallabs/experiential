"""Declare exp build analyze."""

from pathlib import Path

from exp.cli.build.options import DRY_RUN, PROJECT
from exp.cli.shared.options import ROOT_OPTION


def analyze(project: str = PROJECT, root: Path = ROOT_OPTION, dry_run: bool = DRY_RUN) -> None:
    """Analyze traces to identify and describe shared environments."""
    from exp.cli.build.execute import dispatch

    dispatch(project, root=root, stage="analyze", dry_run=dry_run)
