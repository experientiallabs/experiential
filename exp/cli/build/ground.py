"""Declare exp build ground."""

from pathlib import Path

from exp.cli.build.options import (
    BUNDLE_OUT,
    CONFIG,
    DRY_RUN,
    FAMILY,
    INPUT,
    MAX_USD,
    PROJECT,
    RESTORE,
    REVIEW_MODE,
    SEED,
    SIMULATOR,
    VERBOSE,
    YES,
)
from exp.cli.shared.options import ROOT_OPTION


def ground(
    project: str = PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = DRY_RUN,
    checkpoint: str | None = INPUT,
    config: Path | None = CONFIG,
    simulator_model: str | None = SIMULATOR,
    review_mode: str | None = REVIEW_MODE,
    family_ids: list[str] | None = FAMILY,
    seed: int | None = SEED,
    max_usd: float | None = MAX_USD,
    yes: bool = YES,
    bundle_out: Path | None = BUNDLE_OUT,
    verbose: bool = VERBOSE,
    restore: Path | None = RESTORE,
) -> None:
    """Ground LLM simulators in approved families from an analysis checkpoint."""
    from exp.cli.build.workflow import dispatch_workflow

    dispatch_workflow(
        project,
        root=root,
        command="ground",
        dry_run=dry_run,
        checkpoint=checkpoint,
        config=config,
        simulator_model=simulator_model,
        review_mode=review_mode,
        family_ids=family_ids,
        seed=seed,
        max_usd=max_usd,
        yes=yes,
        bundle_out=bundle_out,
        verbose=verbose,
        restore=restore,
    )
