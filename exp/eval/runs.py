"""Persist and resume comparisons using project records and immutable evidence."""

import json
from collections.abc import Sequence

from exp.common.core.artifacts import (
    canonical_json_bytes,
    envelope_matches_manifest,
    sha256_json,
    stable_id,
)
from exp.common.core.locks import file_write_lock
from exp.common.models import ModelCatalog
from exp.common.progress import ProgressHook, report
from exp.common.project import ProjectStore, artifact_input
from exp.common.project.paths import validate_local_id
from exp.common.project.records import ProjectRecords
from exp.common.tasks import TaskCase
from exp.eval.contracts import EvaluationProtocol, EvaluationRuntime
from exp.eval.execution import compare
from exp.eval.export import ReportEvidence, load_report_evidence
from exp.eval.prepare import (
    EvaluationDefaults,
    EvaluationRun,
    PreparedModelEvaluation,
    prepare_model_evaluation,
    run_directory,
)
from exp.runtime.models.budget import SpendLimitReached


def _run_records(project: ProjectStore) -> ProjectRecords:
    """Select the durable evaluation-run namespace."""
    return ProjectRecords(project.paths.root, project.paths.project_id, "evaluation-runs")


def _run_id(project: ProjectStore, plan: PreparedModelEvaluation) -> str:
    """Bind the execution namespace to all frozen inputs, including the preparation time."""
    return stable_id("eval", {"project": project.paths.project_id, "plan": sha256_json(plan)})


def _write_run(project: ProjectStore, run: EvaluationRun, *, exclusive: bool = False) -> None:
    """Save the small run index while keeping the frozen inputs in the artifact store."""
    payload = canonical_json_bytes(run.model_dump(mode="json", exclude={"prepared"}))
    _run_records(project).write(run.run_id, payload, exclusive=exclusive)


def prepare_run(
    project: ProjectStore,
    catalog: ModelCatalog,
    defaults: EvaluationDefaults,
    *,
    tasks: Sequence[TaskCase],
    protocol: EvaluationProtocol,
    code_revision: str,
    progress: ProgressHook | None = None,
) -> EvaluationRun:
    """Freeze and save a reproducible task, model and repeat matrix without provider calls.

    Args:
        project: Project receiving the immutable plan and execution records.
        catalog: Secret-free candidate metadata for pricing and model identity.
        defaults: Candidate aliases, scenario selection and limits.
        tasks: Prepared scenarios with exact task IDs, weights and grading references.
        protocol: Identity and cost bounds of the supplied environment and verifier.
        code_revision: Implementation identity included in replay evidence.
        progress: Optional observer of preparation progress.

    Returns:
        An independently addressable run ready for review and spend authorization.
    """
    report(progress, "Loading scenarios")
    prepared = prepare_model_evaluation(
        catalog, defaults, tasks=tasks, protocol=protocol, code_revision=code_revision
    )
    run_id = _run_id(project, prepared)
    report(progress, "Saving evaluation")
    with _run_records(project).transaction():
        manifest = project.artifacts.write_json(
            artifact_id=run_id,
            artifact_type="evaluation-plan",
            envelope=prepared,
            files={"plan.json": prepared},
        )
        run = EvaluationRun(run_id=run_id, plan=artifact_input(manifest), prepared=prepared)
        _write_run(project, run, exclusive=True)
    return run


def load_run(project: ProjectStore, run_id: str) -> EvaluationRun:
    """Verify the selected execution receipt and its immutable plan before reuse."""
    validate_local_id(run_id, label="evaluation run ID")
    payload = _run_records(project).read(run_id)
    if payload is None:
        raise ValueError("evaluation run does not exist, select a saved run")
    manifest = project.artifacts.read(run_id).manifest
    plan = PreparedModelEvaluation.model_validate_json(
        project.artifacts.read_bytes(run_id, "plan.json")
    )
    run = EvaluationRun.model_validate({**json.loads(payload), "prepared": plan})
    if (
        manifest.artifact_type != "evaluation-plan"
        or run.run_id != run_id
        or _run_id(project, plan) != run_id
        or run.plan != artifact_input(manifest)
        or not envelope_matches_manifest(plan, manifest)
        or (run.status == "completed") != (run.result is not None)
    ):
        raise ValueError("evaluation run identity differs from its saved plan")
    return run


def list_runs(project: ProjectStore) -> tuple[EvaluationRun, ...]:
    """List saved runs newest first without constructing provider clients."""
    runs = (load_run(project, run_id) for run_id in _run_records(project).list_ids())
    return tuple(sorted(runs, key=lambda run: run.prepared.created_at, reverse=True))


def save_run(project: ProjectStore, run: EvaluationRun) -> None:
    """Change only the authorized spending limit of a saved unfinished comparison.

    Args:
        project: Store containing the frozen plan.
        run: Loaded receipt with the intended spending limit.

    Raises:
        ValueError: The receipt changed, inputs differ or a completed run would change.
    """
    with file_write_lock(run_directory(project, run.run_id) / "execution", what="evaluation run"):
        current = load_run(project, run.run_id)
        if run == current:
            return
        if (
            current.status == "completed"
            or current.model_copy(update={"spending_limit_usd": run.spending_limit_usd}) != run
        ):
            raise ValueError(
                "evaluation inputs and completed results are immutable, reload the run"
            )
        _write_run(project, EvaluationRun.model_validate_json(run.model_dump_json()))


def execute_run(
    project: ProjectStore,
    run: EvaluationRun,
    runtime: EvaluationRuntime,
    *,
    provider_spend_consented: bool,
    progress: ProgressHook | None = None,
) -> ReportEvidence:
    """Execute or resume a saved plan under one owner, preserving completed paid work.

    Args:
        project: Store containing the saved plan.
        run: Selected receipt with its approved spending limit.
        runtime: Prepared environment and verifier for the exact saved protocol.
        provider_spend_consented: Explicit authorization before new trial or grading work.
        progress: Optional observer of per-phase progress.

    Returns:
        The verified comparison, per-cell outcomes and recorded final answers.

    Raises:
        ValueError: Authorization is absent or the supplied inputs differ from the saved run.
        SpendLimitReached: The next operation exceeds the remaining allowance.
    """
    path = run_directory(project, run.run_id)
    with file_write_lock(path / "execution", what="evaluation run", timeout_s=0.1):
        saved = load_run(project, run.run_id)
        if (run.plan, run.prepared, run.spending_limit_usd) != (
            saved.plan,
            saved.prepared,
            saved.spending_limit_usd,
        ):
            raise ValueError("evaluation inputs or allowance changed, reload the saved run")
        if saved.status == "completed":
            return load_report_evidence(project, saved)
        if not provider_spend_consented:
            raise ValueError("review the evaluation estimate and give consent before execution")
        if runtime.protocol != saved.prepared.protocol:
            raise ValueError("evaluation protocol changed, prepare a new run")
        _write_run(project, saved.model_copy(update={"status": "running"}))
        try:
            evidence = compare(project, saved, runtime, progress)
            with _run_records(project).transaction():
                manifest = project.artifacts.write_or_verify_exact(
                    artifact_id=evidence.report.report_id,
                    artifact_type="model-evaluation-report",
                    envelope=evidence.report,
                    files={"report.json": canonical_json_bytes(evidence)},
                )
                completed = saved.model_copy(
                    update={"status": "completed", "result": artifact_input(manifest)}
                )
                _write_run(project, completed)
        except SpendLimitReached:
            _write_run(project, saved.model_copy(update={"status": "paused"}))
            raise
        except BaseException:
            _write_run(project, saved.model_copy(update={"status": "interrupted"}))
            raise
        return evidence
