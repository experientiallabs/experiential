"""Declare exp build analyze without importing model clients or analysis algorithms."""

from pathlib import Path

import typer

from exp.cli.build.options import DRY_RUN, PROJECT, VERBOSE
from exp.cli.shared.options import ROOT_OPTION

_CHECKPOINT = typer.Option(
    None,
    "--input",
    metavar="PREPARE_CHECKPOINT",
    help="Exact prepare checkpoint ID, optionally followed by @SHA256.",
)
_CONFIG = typer.Option(
    None, "--config", help="Trusted local analysis TOML with model and scoring settings."
)
_BANK = typer.Option(None, "--bank", help="TOML question bank for fixed or extend mode.")
_MODE = typer.Option(None, "--mode", help="discover (default), extend or fixed.")
_DECISION_MODEL = typer.Option(
    None, "--decision-model", help="Experiential SystemOne alias for probabilities."
)
_LLM_MODEL = typer.Option(
    None, "--llm-model", help="Experiential chat alias for authoring and review."
)
_SEED = typer.Option(None, "--seed", min=0, help="Seed for sampling and clustering.")
_MAX_USD = typer.Option(
    None, "--max-usd", min=0, help="Hard cumulative spend limit, including resumed work."
)
_RERUN_FROM = typer.Option(
    None,
    "--rerun-from",
    help="Repeat discovery, tagging, clustering, review or errors and dependent work.",
)
_BUNDLE_OUT = typer.Option(None, "--bundle-out", help="Write a new private bundle of both stages.")
_RESTORE = typer.Option(None, "--restore", help="Verify and restore a private analysis bundle.")
_YES = typer.Option(
    False, "--yes", help="Authorize the displayed estimate including budget warnings."
)


def analyze(
    project: str = PROJECT,
    root: Path = ROOT_OPTION,
    dry_run: bool = DRY_RUN,
    checkpoint: str | None = _CHECKPOINT,
    config: Path | None = _CONFIG,
    bank: Path | None = _BANK,
    mode: str | None = _MODE,
    decision_model: str | None = _DECISION_MODEL,
    llm_model: str | None = _LLM_MODEL,
    seed: int | None = _SEED,
    max_usd: float | None = _MAX_USD,
    rerun_from: str | None = _RERUN_FROM,
    bundle_out: Path | None = _BUNDLE_OUT,
    restore: Path | None = _RESTORE,
    yes: bool = _YES,
    verbose: bool = VERBOSE,
) -> None:
    """Score prepared requests and review shared environments through Experiential."""
    from exp.cli.build.analysis import dispatch_analysis

    dispatch_analysis(
        project,
        root=root,
        checkpoint=checkpoint,
        config=config,
        bank=bank,
        mode=mode,
        decision_model=decision_model,
        llm_model=llm_model,
        seed=seed,
        max_usd=max_usd,
        rerun_from=rerun_from,
        bundle_out=bundle_out,
        restore=restore,
        yes=yes,
        verbose=verbose,
        dry_run=dry_run,
    )
