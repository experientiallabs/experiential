"""Declare exp build prepare."""

from pathlib import Path

import typer

from exp.cli.build.options import (
    DRY_RUN,
    NAMESPACE,
    PROJECT,
    REDACT,
    REDACTION,
    SOURCE,
    SOURCE_ID,
    TRACES,
    VERBOSE,
)
from exp.cli.shared.options import ROOT_OPTION

_BUNDLE_OUT = typer.Option(
    None, "--bundle-out", help="Write a portable private checkpoint to a new file."
)
_RESTORE = typer.Option(
    None, "--restore", help="Verify and restore a private bundle instead of reading source files."
)


def prepare(
    project: str = PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = DRY_RUN,
    traces: list[Path] | None = TRACES,
    source: list[str] | None = SOURCE,
    source_id: list[str] | None = SOURCE_ID,
    identity_namespace: str | None = NAMESPACE,
    redaction: str | None = REDACTION,
    redact: list[str] | None = REDACT,
    verbose: bool = VERBOSE,
    bundle_out: Path | None = _BUNDLE_OUT,
    restore: Path | None = _RESTORE,
) -> None:
    """Preprocess and clean traces, preserving provenance and exclusions."""
    from exp.cli.build.execute import dispatch

    dispatch(
        project,
        root=root,
        stage="prepare",
        dry_run=dry_run,
        traces=traces,
        source=source,
        source_id=source_id,
        identity_namespace=identity_namespace,
        redaction=redaction,
        redact=redact,
        verbose=verbose,
        bundle_out=bundle_out,
        restore=restore,
    )
