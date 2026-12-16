"""Declare exp build sample."""

from pathlib import Path

from exp.cli.build.options import (
    BUNDLE_OUT,
    CONFIG,
    DRY_RUN,
    INPUT,
    LIMIT,
    PROJECT,
    RESTORE,
    SEED,
    VERBOSE,
)
from exp.cli.shared.options import ROOT_OPTION


def sample(
    project: str = PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = DRY_RUN,
    checkpoint: str | None = INPUT,
    config: Path | None = CONFIG,
    limit: int | None = LIMIT,
    seed: int | None = SEED,
    bundle_out: Path | None = BUNDLE_OUT,
    verbose: bool = VERBOSE,
    restore: Path | None = RESTORE,
) -> None:
    """Select supported requests and bind their worlds, episodes and private rubrics."""
    from exp.cli.build.workflow import dispatch_workflow

    dispatch_workflow(
        project,
        root=root,
        command="sample",
        dry_run=dry_run,
        checkpoint=checkpoint,
        config=config,
        limit=limit,
        seed=seed,
        bundle_out=bundle_out,
        verbose=verbose,
        restore=restore,
    )
