"""Preflight, authorize and display a single verified analysis operation."""

from __future__ import annotations

import sqlite3
import tomllib
from pathlib import Path

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.text import Text

from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.bundle import (
    inspect_analyze_bundle,
    restore_analyze_bundle,
    write_analyze_bundle,
)
from exp.build.analyze.contracts import AnalysisReport, AnalyzeInput, AnalyzePlan
from exp.build.analyze.tagging.questions import load_question_bank
from exp.build.base.contracts import BuildStage
from exp.build.service import execute_build, plan_build
from exp.cli.build.execute import render_spend
from exp.cli.shared.consent import require_spend_consent
from exp.cli.shared.options import usage_error
from exp.cli.shared.theme import EXP_THEME
from exp.common.core.artifacts import ArtifactInput, validate_artifact_id
from exp.common.core.files import write_text_atomic
from exp.common.core.locks import FileLockTimeout
from exp.common.project import ArtifactStoreError, ProjectStore, ProjectStoreError, artifact_input
from exp.common.traces.sqlite_schema import TraceStoreError

_console = Console(theme=EXP_THEME)


def _settings(
    config: Path | None,
    bank: Path | None,
    mode: str | None,
    decision_model: str | None,
    llm_model: str | None,
    seed: int | None,
    max_usd: float | None,
    rerun_from: str | None,
) -> AnalyzeInput:
    """Resolve trusted TOML, then validate any explicit overrides as one typed input."""
    try:
        data = tomllib.loads(config.read_text(encoding="utf-8")) if config else {}
    except (OSError, ValueError):
        raise ValueError(
            "Cannot read analysis configuration. Check the TOML file and permissions."
        ) from None
    if "rerun_from" in data:
        raise ValueError("Use --rerun-from explicitly to authorize recomputation.")
    tagging = data.setdefault("tagging", {})
    if not isinstance(tagging, dict):
        raise ValueError("Use a [tagging] table in analysis TOML.")
    if bank is not None:
        tagging["bank"] = load_question_bank(bank)
    elif isinstance(tagging.get("bank"), str) and config:
        tagging["bank"] = load_question_bank(config.parent / tagging["bank"])
    if mode is not None:
        tagging["mode"] = mode
    if seed is not None:
        tagging["seed"] = seed
    for option, value in (
        ("decision_model", decision_model),
        ("llm_model", llm_model),
        ("max_usd", max_usd),
        ("rerun_from", rerun_from),
    ):
        if value is not None:
            data[option] = value
    try:
        return AnalyzeInput.model_validate(data)
    except ValidationError as exc:
        details = exc.errors(include_input=False, include_context=False, include_url=False)[0]
        field = next(
            (
                key
                for key in AnalyzeInput.model_fields
                if details["loc"] and key == details["loc"][0]
            ),
            "analysis settings",
        )
        raise ValueError(
            f"Invalid {field}. {details['msg']}. See exp build analyze --help."
        ) from None


def checkpoint_reference(store: ProjectStore, value: str, owner: str) -> ArtifactInput:
    """Use only a supplied checkpoint, optionally checking an independent manifest pin."""
    name, sep, digest = value.partition("@")
    validate_artifact_id(name)
    if not store.artifacts.exists(name):
        raise ValueError(
            f"{owner.capitalize()} checkpoint missing. Use the saved ID in this project."
        )
    ref = artifact_input(store.artifacts.read(name).manifest)
    if sep and digest != ref.sha256:
        raise ValueError(
            f"{owner.capitalize()} checkpoint digest changed. Verify the input before spending."
        )
    return ref


def render_analysis_preview(plan: AnalyzePlan, *, verbose: bool) -> None:
    """Show the remaining allowance separately from projected maximum work."""
    preview = plan.preview
    _console.print(Text(f"Input: {preview.upstream.artifact_id} sha256:{preview.upstream.sha256}"))
    _console.print(Text(f"Operation: {preview.operation_id}"))
    _console.print(Text(f"Requests: {preview.requests}   Leakage groups: {preview.groups}"))
    if preview.checkpoint:
        _console.print(Text(f"Reuse: exact completed checkpoint {preview.checkpoint.artifact_id}"))
    elif preview.pending_output:
        _console.print("Verified saved analysis. Only the completion marker remains to write.")
    elif preview.baseline:
        _console.print(
            Text(f"Rerun from {preview.rerun_from} using {preview.baseline.artifact_id}")
        )
    if preview.completed_calls:
        _console.print(Text(f"Verified model calls: {preview.completed_calls}"))
    if preview.estimates:
        _console.print(
            "Expected costs assume one successful pass. Bounds allow repairs and rechecks."
        )
        if any(row.role.endswith(".pilot") for row in preview.estimates):
            _console.print(
                "Discovery assumes filled question budgets split evenly across eligible levels."
            )
        if verbose:
            _console.print(
                "Families are projected from tool inventories unless already reviewed. "
                "Large call, action and observation populations use deterministic samples."
            )
        for role in preview.estimates:
            _console.print(
                Text(
                    f"  {role.role} ({role.alias}): expected ${role.expected_usd:.6f} "
                    f"({role.expected_calls} calls), up to ${role.max_usd:.6f} ({role.calls} calls)"
                )
            )
    if verbose:
        _console.print(Text(f"Binding: {preview.binding_sha256}"))
        _console.print(Text(f"Planned output: {plan.planned_output_id}"))
    render_spend(preview)


def _receipt(
    store: ProjectStore, ref: ArtifactInput, report: AnalysisReport, *, verbose: bool
) -> None:
    """Provide content-free counts and an accessible report beside the immutable result."""
    path = store.paths.runtime_directory / "build-analyze" / report.operation_id / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, report.model_dump_json(indent=2) + "\n")
    _console.print(Text(f"Checkpoint: {ref.artifact_id} sha256:{ref.sha256}"))
    _console.print(
        Text(
            f"Families: {len(report.families)}  Clusters: {report.clusters} "
            f" Features: {report.dimensions}"
        )
    )
    _console.print(
        Text(
            f"Accepted: {report.assigned}  Rejected: {report.rejected} "
            f" Uncertain: {report.uncertain}"
        )
    )
    if verbose:
        for key, count in sorted(report.families.items()):
            _console.print(
                Text(f"  {key}: {count} requests, {report.family_questions[key]} extra errors")
            )
    _console.print(Text(f"Operation spend: ${report.spent_usd:.6f}   Report: {path}"))


def dispatch_analysis(
    project: str,
    *,
    root: Path,
    checkpoint: str | None,
    config: Path | None,
    bank: Path | None,
    mode: str | None,
    decision_model: str | None,
    llm_model: str | None,
    seed: int | None,
    max_usd: float | None,
    rerun_from: str | None,
    bundle_out: Path | None,
    restore: Path | None,
    yes: bool,
    verbose: bool,
    dry_run: bool,
) -> None:
    """Authorize an exact analysis estimate or verify one complete transfer.

    Args:
        project: Local project name.
        root: Local EXP root.
        checkpoint: Explicit preparation marker.
        config: Optional trusted TOML input.
        bank: Explicit question bank file override.
        mode: Bank selection override.
        decision_model: Gateway decision alias.
        llm_model: Gateway generation alias.
        seed: Sampling and clustering seed.
        max_usd: Optional absolute cap for the operation.
        rerun_from: Requested deliberate recomputation scope.
        bundle_out: Optional private transfer destination.
        restore: Verified bundle in place of a new analysis.
        yes: Authorization of the displayed estimate.
        verbose: Show additional evidence references.
        dry_run: Report readiness and cost without writes or provider calls.
    """
    with usage_error(
        ValueError, ArtifactStoreError, ProjectStoreError, TraceStoreError, FileLockTimeout
    ):
        store = ProjectStore(root, project)
        try:
            if restore:
                if any(
                    x is not None
                    for x in (
                        checkpoint,
                        config,
                        bank,
                        mode,
                        decision_model,
                        llm_model,
                        seed,
                        max_usd,
                        rerun_from,
                        bundle_out,
                    )
                ):
                    raise ValueError(
                        "Use --restore with PROJECT, --root, --verbose or --dry-run only."
                    )
                if dry_run:
                    ref, report = inspect_analyze_bundle(restore)
                    _console.print(
                        Text(
                            f"Verified checkpoint: {ref.artifact_id}   Requests: {report.requests}"
                        )
                    )
                    _console.print("Estimated cost: $0.000000. Dry run: no writes.")
                    return
                ref = restore_analyze_bundle(store, restore)
            else:
                if not checkpoint:
                    _console.print(
                        "Analyze requires --input PREPARE_CHECKPOINT. Run exp build prepare."
                    )
                    _console.print("Estimated cost: unavailable")
                    _console.print("No model calls or checkpoints written.")
                    raise typer.Exit(1)
                options = _settings(
                    config, bank, mode, decision_model, llm_model, seed, max_usd, rerun_from
                )
                upstream = checkpoint_reference(store, checkpoint, "prepare")
                plan = plan_build(
                    project,
                    root=root,
                    stage=BuildStage.ANALYZE,
                    input_checkpoint=upstream,
                    analyze_input=options,
                ).stages[0]
                if not isinstance(plan, AnalyzePlan) or plan.blockers:
                    raise ValueError(
                        "Cannot analyze this preparation. Check the input and model settings."
                    )
                render_analysis_preview(plan, verbose=verbose)
                if dry_run:
                    _console.print("Dry run: no model calls or checkpoints written.")
                    return
                if not (
                    plan.preview.checkpoint or plan.preview.pending_output
                ) and not require_spend_consent(
                    _console,
                    root=root,
                    yes=yes,
                    estimated_cost_usd=plan.estimated_cost_usd,
                    command="exp build analyze",
                ):
                    raise typer.Exit(1)
                (ref,) = execute_build(
                    project,
                    root=root,
                    stage=BuildStage.ANALYZE,
                    input_checkpoint=upstream,
                    analyze_input=options,
                    approved_analysis=plan.preview,
                )
                if bundle_out:
                    write_analyze_bundle(store, ref, bundle_out)
                    _console.print(Text(f"Private bundle: {bundle_out}"))
            _receipt(store, ref, load_analyzed_corpus(store, ref).report, verbose=verbose)
        except ValidationError:
            raise ValueError(
                "Analysis evidence failed validation. Restore verified evidence and retry."
            ) from None
        except (OSError, sqlite3.Error):
            raise ValueError(
                "Cannot access analysis storage. Check space and permissions before resuming."
            ) from None
