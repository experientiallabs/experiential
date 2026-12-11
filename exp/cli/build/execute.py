"""Present build stage previews and failures through the shared application service."""

from pathlib import Path

import typer
from rich.console import Console
from rich.text import Text

from exp.cli.shared.options import usage_error
from exp.cli.shared.theme import EXP_THEME
from exp.optimize.build.contracts import BuildPlan, BuildStage
from exp.optimize.build.service import execute_build, plan_build

_console = Console(theme=EXP_THEME)


def dispatch(project: str, *, root: Path, stage: str | None, dry_run: bool) -> None:
    """Run the shared planner or executor without starting unavailable work.

    Args:
        project: Local project name.
        root: Artifact root.
        stage: One stage name, or None for the full pipeline.
        dry_run: Show readiness and cost information without execution or persistence.
    """
    selected = None if stage is None else BuildStage(stage)
    with usage_error(ValueError):
        if dry_run:
            plan = plan_build(project, root=root, stage=selected)
            render_plan(plan)
            if any(item.blockers for item in plan.stages):
                raise typer.Exit(1)
            return
        execute_build(project, root=root, stage=selected)


def render_plan(plan: BuildPlan) -> None:
    """Show each stage's readiness without presenting an unavailable estimate as zero."""
    _console.print(Text(f"Build preflight: {plan.project}", style="bold"))
    for item in plan.stages:
        _console.print(Text(f"  {item.stage.value}: {item.purpose}"))
        if item.input_pending and item.prerequisite is not None:
            _console.print(Text(f"    Input: planned {item.prerequisite.value} checkpoint"))
        estimate = (
            "unavailable" if item.estimated_cost_usd is None else f"${item.estimated_cost_usd:.6f}"
        )
        _console.print(Text(f"    Estimated cost: {estimate}"))
        for reason in item.blockers:
            _console.print(Text(f"    {reason}", style="yellow"))
    _console.print("Dry run: no provider calls, spend authorization, or checkpoints written.")
