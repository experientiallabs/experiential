"""Declare exp build sample."""

from pathlib import Path

import typer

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
    YES,
)
from exp.cli.shared.options import ROOT_OPTION

_AUTHOR = typer.Option(
    None,
    "--author-model",
    help="Override the default DeepSeek chat alias for task and rubric authoring.",
)
_SELECTION_ONLY = typer.Option(
    False,
    "--selection-only",
    help="Select candidates locally without authoring tasks.",
)
_CAP = typer.Option(None, "--max-usd", min=0, help="Hard cumulative cap on authoring spend.")
_STRATEGY = typer.Option(
    None, "--strategy", help="representative (default), balanced, state, error or skill."
)
_FOCUS = typer.Option(
    None, "--focus", help="State, error or skill ID to cover. Repeat for multiple IDs."
)
_TURNS = typer.Option(None, "--turns", help="auto (default), opening, followup or all.")
_PARTITION = typer.Option(
    None, "--partition", help="all (default), fit or held_out. Groups stay together."
)


def sample(
    project: str = PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = DRY_RUN,
    checkpoint: str | None = INPUT,
    config: Path | None = CONFIG,
    limit: int | None = LIMIT,
    seed: int | None = SEED,
    author_model: str | None = _AUTHOR,
    selection_only: bool = _SELECTION_ONLY,
    max_usd: float | None = _CAP,
    yes: bool = YES,
    strategy: str | None = _STRATEGY,
    focus: list[str] | None = _FOCUS,
    turns: str | None = _TURNS,
    partition: str | None = _PARTITION,
    bundle_out: Path | None = BUNDLE_OUT,
    verbose: bool = VERBOSE,
    restore: Path | None = RESTORE,
) -> None:
    """Build tasks from Ground evidence and optional scenarios and rubrics in --config."""
    from exp.cli.build.workflow import dispatch_workflow

    if selection_only and author_model is not None:
        raise typer.BadParameter("Choose --selection-only or --author-model, not both.")
    dispatch_workflow(
        project,
        root=root,
        command="sample",
        dry_run=dry_run,
        checkpoint=checkpoint,
        config=config,
        limit=limit,
        seed=seed,
        strategy=strategy,
        author_model=False if selection_only else author_model,
        max_usd=max_usd,
        yes=yes,
        turns=turns,
        partition=partition,
        focus=focus,
        bundle_out=bundle_out,
        verbose=verbose,
        restore=restore,
    )
