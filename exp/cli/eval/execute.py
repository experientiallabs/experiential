"""Validate evaluation inputs, obtain consent and display content-free receipts."""

from __future__ import annotations

import math
import subprocess
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.text import Text

from exp.cli.shared.consent import require_spend_consent
from exp.common.config import load_env_file
from exp.common.models.unknown_outcome import DispatchOutcomeUnknown
from exp.eval.evidence import decode_json, read_input
from exp.eval.harbor import execute_harbor, plan_harbor
from exp.eval.judge import execute_judging, plan_judging
from exp.runtime.models.budget import SpendLimitReached
from exp.runtime.models.gateway import GatewaySettings, ModelKind
from exp.runtime.models.gateway_local import local_gateway_settings

_console = Console()


@contextmanager
def _errors() -> Iterator[None]:
    """Suppress private evidence and provider payloads when explaining a failed command."""
    try:
        yield
    except ValidationError as error:
        first = error.errors(include_input=False, include_url=False)[0]
        fields = ".".join(
            str(part) for part in first["loc"] if isinstance(part, str) and part.isidentifier()
        )
        raise typer.BadParameter(
            f"Invalid evaluation data at {fields or 'record'}. Check the format and IDs."
        ) from None
    except (
        DispatchOutcomeUnknown,
        SpendLimitReached,
        ValueError,
        OSError,
        subprocess.SubprocessError,
    ) as error:
        raise typer.BadParameter(str(error)) from None


def _settings(
    config: Path | None, root: Path, aliases: set[str], *, dry_run: bool
) -> GatewaySettings | None:
    """Pin all requested chat aliases from one credential-free authority."""
    if not aliases:
        return None
    if config:
        data = read_input(config)
        raw = tomllib.loads(data.decode()) if config.suffix == ".toml" else decode_json(data)
        return GatewaySettings.model_validate(raw)
    try:
        pins: dict[str, ModelKind] = {name: "chat" for name in sorted(aliases)}
        return local_gateway_settings(root, GatewaySettings(), pins)
    except ValueError as error:
        if not dry_run:
            raise
        _console.print(Text(f"Price unavailable. {error}"))
        return None


def _authorize(
    command: str,
    root: Path,
    estimate: float | None,
    max_usd: float | None,
    *,
    paid: bool,
    dry_run: bool,
    yes: bool,
) -> bool:
    """Show the cumulative quote before reading any credential file or starting clients."""
    if max_usd is not None and (not math.isfinite(max_usd) or max_usd < 0):
        raise ValueError("Choose a finite nonnegative spending limit.")
    allowance = min(estimate, max_usd) if estimate is not None and max_usd is not None else estimate
    if allowance is None:
        _console.print("Model cost unavailable. Supply pinned prices with --gateway.")
    else:
        _console.print(f"Model cost upper bound ${estimate:.6f}")
        if max_usd is not None:
            _console.print(f"Cumulative limit ${max_usd:.6f}")
    if dry_run:
        _console.print("Dry run complete. No trials, inference or files written.")
        return False
    if paid:
        if allowance is None or (allowance == 0 and estimate):
            raise ValueError("Provide pinned prices and a positive allowance before execution.")
        if not require_spend_consent(
            _console, root=root, yes=yes, estimated_cost_usd=allowance, command=command
        ):
            raise typer.Exit(1)
        load_env_file()
    return True


def judge_recordings(
    rubric: Path,
    rollout: Path,
    offline: bool,
    judge_model: str | None,
    gateway: Path | None,
    root: Path,
    out: Path | None,
    max_usd: float | None,
    dry_run: bool,
    yes: bool,
) -> None:
    """Grade deterministic checks locally unless a gateway judge is explicitly selected."""
    with _errors():
        if offline and (judge_model is not None or gateway is not None):
            raise ValueError("Use --offline alone or omit it to select a gateway judge.")
        if (gateway or judge_model is not None) and not judge_model:
            raise ValueError("Name a --judge-model to authorize remote grading.")
        settings = _settings(
            gateway, root, {judge_model} if judge_model else set(), dry_run=dry_run
        )
        plan = plan_judging(
            rubric, rollout, judge_model=judge_model if settings else None, gateway=settings
        )
        _console.print(f"Recorded attempts {len(plan.rollouts)}")
        if judge_model:
            _console.print(
                Text(f"Judge {judge_model} receives rubric, reference, messages, answer and state.")
            )
            if settings:
                _console.print(f"Judge calls at most {plan.requests}")
        else:
            _console.print("Offline grading. No model requests.")
        if not _authorize(
            "exp eval judge",
            root,
            None if judge_model and not settings else plan.estimated_cost_usd,
            max_usd,
            paid=bool(plan.requests),
            dry_run=dry_run,
            yes=yes,
        ):
            return
        target = out or root / "eval" / plan.identity
        rows = execute_judging(plan, out=target, max_usd=max_usd, approved=True)
        scored = [row for row in rows if row.reward is not None]
        _console.print(f"Scored {len(scored)}/{len(rows)} attempts")
        for row in rows[:10]:
            summary = f"reward {row.reward:.4f}" if row.reward is not None else "unscored"
            _console.print(Text(f"{row.rollout_id}  {summary}"))
        if len(scored) != len(rows):
            _console.print(
                "Inspect missing evidence in the judgments. Free-text questions need a grader."
            )
        _console.print(Text(f"Judgments saved to {target / 'judgments.jsonl'}"))


def run_comparison(
    source: Path,
    models: str,
    judge_model: str | None,
    repeats: int,
    concurrency: int,
    max_turns: int,
    timeout_seconds: int,
    gateway: Path | None,
    root: Path,
    out: Path | None,
    max_usd: float | None,
    dry_run: bool,
    yes: bool,
) -> None:
    """Quote a complete frozen matrix and launch isolated trials after approval."""
    with _errors():
        names = tuple(n.strip() for n in models.split(","))
        initial = plan_harbor(
            source,
            names,
            judge_model=judge_model,
            repeats=repeats,
            concurrency=concurrency,
            max_turns=max_turns,
            timeout_seconds=timeout_seconds,
        )
        aliases = set(names) - {"nop", "oracle"}
        aliases.update(t.simulator for t in initial.tasks if t.simulator)
        if judge_model:
            aliases.add(judge_model)
        settings = _settings(gateway, root, aliases, dry_run=dry_run)
        plan = (
            initial
            if not settings
            else plan_harbor(
                source,
                names,
                judge_model=judge_model,
                repeats=repeats,
                concurrency=concurrency,
                max_turns=max_turns,
                timeout_seconds=timeout_seconds,
                gateway=settings,
            )
        )
        _console.print(Text(f"Harbor dataset {plan.dataset_sha256}"))
        _console.print(
            f"{len(plan.tasks)} tasks x {len(names)} models "
            f"x {repeats} repeats = {len(plan.trials)} trials"
        )
        _console.print(Text(f"Candidates {', '.join(names)}"))
        for alias in sorted({t.simulator for t in plan.tasks if t.simulator}):
            revision = plan.simulator_revisions.get(alias)
            binding = f"{alias}@{revision}" if revision else f"{alias} (unresolved)"
            _console.print(Text(f"Simulator {binding}"))
        for alias in sorted({t.judge_model for t in plan.trials if t.judge_model}):
            revision = plan.judge_revisions.get(alias)
            binding = f"{alias}@{revision}" if revision else f"{alias} (unresolved)"
            _console.print(Text(f"Judge {binding}"))
        if aliases:
            _console.print(
                "The gateway receives actor inputs and private simulator and grading context."
            )
        if not _authorize(
            "exp eval run",
            root,
            plan.estimated_cost_usd,
            max_usd,
            paid=bool(aliases),
            dry_run=dry_run,
            yes=yes,
        ):
            return
        target = out or root / "eval" / plan.identity

        def report_progress(completed: int, total: int) -> None:
            """Display durable progress only."""
            _console.print(f"Trials {completed}/{total}")

        report = execute_harbor(
            plan, out=target, approved=True, max_usd=max_usd, progress=report_progress
        )
        for row in report.models:
            reward = f"{row.mean_reward:.4f}" if row.mean_reward is not None else "unavailable"
            _console.print(
                Text(
                    f"{row.model}  mean reward {reward}  scored {row.scored}/{row.attempted}  "
                    f"compared {row.compared}"
                )
            )
            for code, count in sorted(row.error_counts.items()):
                _console.print(Text(f"  {code}  {count} failed"))
            for category, summary in sorted(row.checks.items()):
                _console.print(
                    Text(
                        f"  {category}  passed {summary.passed}  failed {summary.failed}  "
                        f"unavailable {summary.unavailable}  "
                        f"critical failures {summary.critical_failures}"
                    )
                )
        _console.print(Text(f"Comparison saved to {target / 'report.json'}"))
        _console.print(Text(f"Rollouts saved to {target / 'rollouts.jsonl'}"))
        if any(row.errors for row in report.models):
            _console.print("Check failed rollouts and reconcile unknown spend before retrying.")
            raise typer.Exit(code=1)
