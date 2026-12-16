"""Declare exp build export."""

from pathlib import Path

from exp.cli.build.options import (
    ARCHIVE,
    BUNDLE_OUT,
    CONFIG,
    DRY_RUN,
    INPUT,
    OUT,
    PROJECT,
    RESTORE,
    VERBOSE,
)
from exp.cli.shared.options import ROOT_OPTION


def export(
    project: str = PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = DRY_RUN,
    checkpoint: str | None = INPUT,
    config: Path | None = CONFIG,
    out: Path | None = OUT,
    archive: Path | None = ARCHIVE,
    bundle_out: Path | None = BUNDLE_OUT,
    verbose: bool = VERBOSE,
    restore: Path | None = RESTORE,
) -> None:
    """Package a frozen task suite into a private Harbor dataset."""
    from exp.cli.build.workflow import dispatch_workflow

    dispatch_workflow(
        project,
        root=root,
        command="export",
        dry_run=dry_run,
        checkpoint=checkpoint,
        config=config,
        out=out,
        archive=archive,
        bundle_out=bundle_out,
        verbose=verbose,
        restore=restore,
    )
