"""Declare exp build run."""

from pathlib import Path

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


def run(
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
) -> None:
    """Preflight all five stages and run the complete build pipeline."""
    from exp.cli.build.execute import dispatch

    dispatch(
        project,
        root=root,
        stage=None,
        dry_run=dry_run,
        traces=traces,
        source=source,
        source_id=source_id,
        identity_namespace=identity_namespace,
        redaction=redaction,
        redact=redact,
        verbose=verbose,
    )
