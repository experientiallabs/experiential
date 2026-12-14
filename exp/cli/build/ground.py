"""Declare exp build ground."""

from pathlib import Path

from exp.cli.build.options import DRY_RUN, PROJECT
from exp.cli.shared.options import ROOT_OPTION


def ground(project: str = PROJECT, root: Path = ROOT_OPTION, dry_run: bool = DRY_RUN) -> None:
    """Prepare LLM simulation rules, prompts, and context for each environment."""
    from exp.cli.build.execute import dispatch

    dispatch(project, root=root, stage="ground", dry_run=dry_run)
