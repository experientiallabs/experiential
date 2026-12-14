"""Declare exp build sample."""

from pathlib import Path

from exp.cli.build.options import DRY_RUN, PROJECT
from exp.cli.shared.options import ROOT_OPTION


def sample(project: str = PROJECT, root: Path = ROOT_OPTION, dry_run: bool = DRY_RUN) -> None:
    """Construct and validate tasks with initial conditions, objectives, and rubrics."""
    from exp.cli.build.execute import dispatch

    dispatch(project, root=root, stage="sample", dry_run=dry_run)
