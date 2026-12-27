"""Declare exp build ground."""

from pathlib import Path

import typer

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

_INDEX = typer.Option(
    None,
    "--index-transitions/--no-index-transitions",
    help="Build the private SQLite transition index (default on). Existing files are retained.",
)
_COMPILER = typer.Option(
    None,
    "--compiler-model",
    help="Override the default DeepSeek chat alias for two-pass world compilation.",
)
_EFFORT = typer.Option(
    None,
    "--compiler-reasoning-effort",
    help="Effort for draft, revision and repair. Low on the default DeepSeek compiler.",
)
_NO_COMPILER = typer.Option(
    False,
    "--no-compiler",
    help="Skip world compilation and use local operation guides.",
)


def ground(
    project: str = PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = DRY_RUN,
    checkpoint: str | None = INPUT,
    config: Path | None = CONFIG,
    simulator_model: str | None = SIMULATOR,
    compiler_model: str | None = _COMPILER,
    compiler_reasoning_effort: str | None = _EFFORT,
    no_compiler: bool = _NO_COMPILER,
    index_transitions: bool | None = _INDEX,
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

    if no_compiler and compiler_model is not None:
        raise typer.BadParameter("Choose --no-compiler or --compiler-model, not both.")
    if no_compiler and compiler_reasoning_effort is not None:
        raise typer.BadParameter("Omit --compiler-reasoning-effort with --no-compiler.")
    dispatch_workflow(
        project,
        root=root,
        command="ground",
        dry_run=dry_run,
        checkpoint=checkpoint,
        config=config,
        simulator_model=simulator_model,
        compiler_model=False if no_compiler else compiler_model,
        compiler_reasoning_effort=compiler_reasoning_effort,
        index_transitions=index_transitions,
        review_mode=review_mode,
        family_ids=family_ids,
        seed=seed,
        max_usd=max_usd,
        yes=yes,
        bundle_out=bundle_out,
        verbose=verbose,
        restore=restore,
    )
