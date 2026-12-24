"""Declare exp build run."""

from pathlib import Path

from exp.cli.build.options import (
    ARCHIVE,
    BUNDLE_OUT,
    CONFIG,
    DRY_RUN,
    INPUT,
    NAMESPACE,
    OUT,
    PROJECT,
    REDACT,
    REDACTION,
    SOURCE,
    SOURCE_ID,
    TRACES,
    VERBOSE,
    YES,
)
from exp.cli.shared.options import ROOT_OPTION


def run(
    project: str = PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = DRY_RUN,
    checkpoint: str | None = INPUT,
    config: Path | None = CONFIG,
    traces: list[Path] | None = TRACES,
    source: list[str] | None = SOURCE,
    source_id: list[str] | None = SOURCE_ID,
    identity_namespace: str | None = NAMESPACE,
    redaction: str | None = REDACTION,
    redact: list[str] | None = REDACT,
    out: Path | None = OUT,
    archive: Path | None = ARCHIVE,
    yes: bool = YES,
    bundle_out: Path | None = BUNDLE_OUT,
    verbose: bool = VERBOSE,
) -> None:
    """Build all stages from traces or continue after an exact saved checkpoint."""
    from exp.cli.build.workflow import dispatch_workflow

    dispatch_workflow(
        project,
        root=root,
        command="run",
        dry_run=dry_run,
        checkpoint=checkpoint,
        config=config,
        traces=traces,
        source=source,
        source_id=source_id,
        identity_namespace=identity_namespace,
        redaction=redaction,
        redact=redact,
        out=out,
        archive=archive,
        yes=yes,
        bundle_out=bundle_out,
        verbose=verbose,
    )
