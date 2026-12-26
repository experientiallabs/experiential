"""Preflight, authorize and display a single verified analysis operation."""

from __future__ import annotations

import sqlite3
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
from exp.build.analyze.contracts import STATE_ROLE, AnalysisPolicy, AnalysisReport, AnalyzePlan
from exp.build.analyze.errors.contracts import ERROR_ROLES
from exp.build.analyze.regroup import SavedFeatures
from exp.build.base.contracts import BuildStage
from exp.build.service import execute_build, plan_build
from exp.cli.build.analysis_settings import analysis_settings, read_analysis_config
from exp.cli.build.execute import render_spend
from exp.cli.shared.consent import require_spend_consent
from exp.cli.shared.options import usage_error
from exp.cli.shared.theme import EXP_THEME
from exp.common.core.artifacts import ArtifactInput, JsonObject, validate_artifact_id
from exp.common.core.files import write_text_atomic
from exp.common.core.locks import FileLockTimeout
from exp.common.project import ArtifactStoreError, ProjectStore, ProjectStoreError, artifact_input
from exp.common.traces.sqlite_schema import TraceStoreError

_console = Console(theme=EXP_THEME)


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


def _render_policy(policy: AnalysisPolicy) -> None:
    """Show the effective clustering choices, including inherited offline settings."""
    _console.print(
        Text(
            f"Tools: {policy.tool_clustering} at {policy.tool_similarity:g}   "
            f"Families: {policy.family_clustering} at {policy.family_similarity:g}   "
            f"Errors: {policy.errors}"
        )
    )
    if policy.tool_clustering == "dbscan":
        _console.print(Text(f"Tool minimum neighbors: {policy.min_neighbors}"))
    if policy.family_clustering == "dbscan":
        _console.print(Text(f"Family minimum neighbors: {policy.family_min_neighbors}"))
    if policy.decision_roles:
        _console.print(Text(f"Decision model: {policy.decision_model}"))
    if policy.errors == "decision":
        low, high = policy.error_ambiguity
        _console.print(Text(f"Request errors: unknown [{low:g}, {high:g}]"))
    if policy.state_enabled:
        encoding = (
            f"unknown [{policy.state_ambiguity[0]:g}, {policy.state_ambiguity[1]:g}]"
            if policy.state_ambiguity
            else f"binary cutoff {policy.state_threshold:g}"
        )
        mode = (
            "strict"
            if policy.strict_state
            else ("pooled" if policy.state_weight is None else f"weight {policy.state_weight:g}")
        )
        limit = policy.max_state_contradictions
        cap = f"   Contradiction limit: {limit}" if limit is not None else ""
        _console.print(Text(f"State: {encoding}   {mode}{cap}"))


def render_analysis_preview(plan: AnalyzePlan, *, verbose: bool) -> None:
    """Show the remaining allowance separately from projected maximum work."""
    preview = plan.preview
    _render_policy(preview.policy)
    if preview.state_route_threshold is not None:
        _console.print(
            Text(
                f"State depth: {preview.state_depth}   "
                f"Parent cutoff: {preview.state_route_threshold:g}"
            )
        )
        if any(item.role == STATE_ROLE for item in preview.estimates):
            _console.print("State estimates include all reachable follow-ups for uncached parents.")
    _console.print(Text(f"Input: {preview.upstream.artifact_id} sha256:{preview.upstream.sha256}"))
    _console.print(Text(f"Operation: {preview.operation_id}"))
    _console.print(Text(f"Requests: {preview.requests}   Leakage groups: {preview.groups}"))
    if preview.checkpoint:
        _console.print(Text(f"Reuse: exact completed checkpoint {preview.checkpoint.artifact_id}"))
    elif preview.pending_output:
        _console.print("Verified saved analysis. Only the completion marker remains to write.")
    _console.print(
        Text(f"Eligible inventories: {preview.eligible}   Unique tools: {preview.tools}")
    )
    if preview.completed_calls:
        _console.print(Text(f"Verified model calls: {preview.completed_calls}"))
    if any(role.role in ERROR_ROLES for role in preview.estimates):
        _console.print(
            "Actor checks send sanitized instructions, arguments, full tool results and replies "
            "to the gateway. Pending request checks reserve a full context. "
            "Personal data may remain."
        )
    if preview.estimates:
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


def _render_state_levels(report: AnalysisReport) -> None:
    """Separate clustering features from simulator-only evidence in the receipt."""
    for row in report.state_levels:
        label = {1: "broad", 2: "components", 3: "mechanics"}[row.level]
        _console.print(
            Text(
                f"  L{row.level} {label}: {row.requests} requests, {row.questions} answers, "
                f"{row.batches} distinct batches"
            )
        )


def _render_error_checks(report: AnalysisReport, *, verbose: bool) -> None:
    """Show the same decision coverage on publication and offline threshold trials."""
    checks = report.error_checks
    if checks is None:
        return
    conflicts = sum(row.get("conflict", 0) for row in checks.verdicts.values())
    _console.print(
        Text(
            f"Assessed requests: {checks.requests}   Candidate conflicts: {conflicts}"
            f"   Missing results: {checks.unassessable}"
        )
    )
    _console.print(
        Text(
            f"Intact results: {checks.intact_results}   Tagged results: {checks.turns}"
            f"   Requests using tags: {checks.shortened_requests}"
        )
    )
    for reason, count in sorted(checks.abstentions.items()):
        _console.print(Text(f"Unassessed ({reason}): {count}"))
    if checks.shortened_turns:
        _console.print(Text(f"Shortened action inputs: {checks.shortened_turns}"))
    if verbose:
        for tag, count in sorted(checks.tags.items()):
            _console.print(Text(f"  {tag}: {count} turns"))
        for check, counts in checks.verdicts.items():
            labels = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
            _console.print(Text(f"  {check}: {labels or 'no comparisons'}"))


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
            f"Families: {len(report.families)}   Capabilities: {report.dimensions}"
            f"   Tools: {report.tools}"
        )
    )
    _console.print(
        Text(f"Assigned: {report.assigned}   Unassigned: {report.requests - report.assigned}")
    )
    if report.state_dimensions:
        _console.print(
            Text(
                f"State features: {report.state_dimensions}"
                f"   Scored requests: {report.state_requests}"
            )
        )
    _console.print(
        Text(
            f"Signals: {sum(report.signals.values())}   Incidents: {sum(report.incidents.values())}"
        )
    )
    _render_state_levels(report)
    _render_error_checks(report, verbose=verbose)
    if verbose:
        for key, count in sorted(report.families.items()):
            _console.print(Text(f"  {key}: {count} requests"))
        for reason, count in sorted(report.exclusions.items()):
            _console.print(Text(f"  {reason}: {count} requests"))
    _console.print(Text(f"Operation spend: ${report.spent_usd:.6f}   Report: {path}"))


def dispatch_analysis(
    project: str,
    *,
    root: Path,
    checkpoint: str | None,
    config: Path | None,
    reuse_features: str | None,
    overrides: JsonObject,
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
        reuse_features: Verified Analyze checkpoint for offline regrouping.
        overrides: Explicit command options with unset fields left as None.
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
            report = None
            if restore:
                if any(
                    x is not None
                    for x in (checkpoint, config, reuse_features, bundle_out, *overrides.values())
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
            elif reuse_features:
                if checkpoint:
                    raise ValueError(
                        "Choose --reuse-features or --input. Saved features pin the Prepare input."
                    )
                original = checkpoint_reference(store, reuse_features, "analyze")
                saved = SavedFeatures(store, original)
                policy = analysis_settings(
                    read_analysis_config(config), overrides, saved=saved.policy, config_path=config
                )
                _console.print(
                    Text(f"Offline features: {original.artifact_id}   New model calls: 0")
                )
                _render_policy(policy)
                if dry_run:
                    trial = saved.regroup(policy)
                    _render_state_levels(trial.report)
                    _render_error_checks(trial.report, verbose=verbose)
                    _console.print(
                        Text(
                            f"Families: {len(trial.result.families)}"
                            f"   Assigned: {trial.report.assigned}"
                            f"   Unassigned: {trial.report.requests - trial.report.assigned}"
                        )
                    )
                    _console.print("Estimated cost: $0.000000. Dry run: no writes.")
                    return
                ref, report = saved.publish(policy)
                del saved
            else:
                if not checkpoint:
                    _console.print(
                        "Analyze requires --input PREPARE_CHECKPOINT. Run exp build prepare."
                    )
                    _console.print("Estimated cost: unavailable")
                    _console.print("No model calls or checkpoints written.")
                    raise typer.Exit(1)
                options = analysis_settings(
                    read_analysis_config(config), overrides, config_path=config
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
            _receipt(store, ref, report or load_analyzed_corpus(store, ref).report, verbose=verbose)
        except ValidationError:
            raise ValueError(
                "Analysis evidence failed validation. Restore verified evidence and retry."
            ) from None
        except (OSError, sqlite3.Error):
            raise ValueError(
                "Cannot access analysis storage. Check space and permissions before resuming."
            ) from None
