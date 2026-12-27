"""Declare evaluation commands without importing trial executors or graders."""

from pathlib import Path

import typer

from exp.cli.shared.options import ROOT_OPTION

eval_app = typer.Typer(
    help="Compare models on Harbor tasks or grade saved attempts.", no_args_is_help=True
)
_SOURCE = typer.Argument(..., metavar="DATASET", help="Harbor task, task collection or ZIP.")
_RUBRIC = typer.Option(
    ...,
    "--rubric",
    help="JSON rubric, rubric collection, or matching simulation export directory or ZIP.",
)
_ROLLOUT = typer.Option(..., "--rollout", help="Private JSON attempt, JSON array or JSONL file.")
_DRY_RUN = typer.Option(
    False, "--dry-run", help="Validate and preview costs without dispatch or writes."
)
_YES = typer.Option(
    False, "--yes", help="Authorize the displayed estimate, including budget warnings."
)
_GATEWAY = typer.Option(
    None, "--gateway", help="JSON or TOML file with gateway URL, model revisions and prices."
)
_MAX_USD = typer.Option(
    None, "--max-usd", min=0, help="Cumulative model spend limit in USD, including resumed work."
)
_OUT = typer.Option(
    None, "--out", help="Private output directory. Reuse the path to resume identical work."
)


@eval_app.command()
def run(
    source: Path = _SOURCE,
    models: str = typer.Option(
        ...,
        "--models",
        help="Comma-separated gateway aliases, or nop or oracle for external baselines.",
    ),
    judge_model: str | None = typer.Option(
        None,
        "--judge-model",
        help="Use this pinned judge for final grading only. Defaults to each simulator.",
    ),
    repeats: int = typer.Option(
        1, "--repeats", min=1, help="Independent trials per task and model."
    ),
    concurrency: int = typer.Option(
        1, "--concurrency", min=1, max=32, help="Maximum concurrent trials."
    ),
    max_turns: int = typer.Option(
        100, "--max-turns", min=1, help="Maximum actor calls per attempt."
    ),
    timeout_seconds: int = typer.Option(
        1800, "--timeout-seconds", min=1, max=86400, help="Trial deadline including sandbox launch."
    ),
    gateway: Path | None = _GATEWAY,
    root: Path = ROOT_OPTION,
    out: Path | None = _OUT,
    max_usd: float | None = _MAX_USD,
    dry_run: bool = _DRY_RUN,
    yes: bool = _YES,
) -> None:
    """Run a frozen Harbor comparison and save private rollout evidence."""
    from exp.cli.eval.execute import run_comparison

    run_comparison(
        source,
        models,
        judge_model,
        repeats,
        concurrency,
        max_turns,
        timeout_seconds,
        gateway,
        root,
        out,
        max_usd,
        dry_run,
        yes,
    )


@eval_app.command()
def judge(
    rubric: Path = _RUBRIC,
    rollout: Path = _ROLLOUT,
    offline: bool = typer.Option(
        False,
        "--offline",
        help="Require local rules or verified findings and forbid judge inference.",
    ),
    judge_model: str | None = typer.Option(
        None, "--judge-model", help="Explicitly allow this gateway alias to judge saved evidence."
    ),
    gateway: Path | None = _GATEWAY,
    root: Path = ROOT_OPTION,
    out: Path | None = _OUT,
    max_usd: float | None = _MAX_USD,
    dry_run: bool = _DRY_RUN,
    yes: bool = _YES,
) -> None:
    """Grade saved attempts offline by default, without starting an actor or environment."""
    from exp.cli.eval.execute import judge_recordings

    judge_recordings(
        rubric, rollout, offline, judge_model, gateway, root, out, max_usd, dry_run, yes
    )
