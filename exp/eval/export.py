"""Verified comparison evidence and portable JSON exports."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from exp.common.core.artifacts import ArtifactId, ContractModel, envelope_matches_manifest
from exp.common.core.files import write_text_atomic
from exp.common.models import ModelSnapshot
from exp.common.project import ProjectStore, artifact_input
from exp.common.tasks import TaskCase
from exp.eval.contracts import Rollout
from exp.eval.prepare import EvaluationRun, run_directory
from exp.eval.report import EvaluationRow, ModelEvaluationReport


class RolloutArtifact(Rollout):
    """One execution result bound to the candidate and task that produced it.

    Attributes:
        rollout_id: Content-derived identity of the attempt and its result.
        candidate: Frozen provider and model identity.
        task_id: Scenario executed by this candidate.
        repeat: Zero-based repetition within the comparison.
    """

    rollout_id: ArtifactId
    candidate: ModelSnapshot
    task_id: ArtifactId
    repeat: int = Field(ge=0)


class ReportEvidence(ContractModel):
    """Self-contained model comparison with per-trial outcomes.

    Attributes:
        schema_version: Serialized evidence format.
        project: Project namespace owning the run.
        run_id: Saved execution identity.
        report: Aggregate metrics on the shared cohort.
        judgment_status: Calibration status declared by the prepared evaluator.
        world_model: Environment identity supplied for this run.
        judge_model: Grader identity supplied for this run.
        tasks: Scenarios included in this evaluation.
        rows: One result per candidate, task and repeat, including failures.
        rollouts: Recorded attempts with final answers and tool calls.
        simulation_cost_usd: Total trial spend including the candidate and environment.
        judge_cost_usd: Total spend on grading.
    """

    schema_version: Literal[1] = 1
    project: ArtifactId
    run_id: ArtifactId
    report: ModelEvaluationReport
    judgment_status: Literal["provisional", "human_calibrated"]
    world_model: str
    judge_model: str
    tasks: tuple[TaskCase, ...]
    rows: tuple[EvaluationRow, ...]
    rollouts: tuple[RolloutArtifact, ...]
    simulation_cost_usd: float = Field(ge=0, allow_inf_nan=False)
    judge_cost_usd: float = Field(ge=0, allow_inf_nan=False)


def load_report_evidence(project: ProjectStore, run: EvaluationRun) -> ReportEvidence:
    """Read the immutable report and verify its exact project, plan and result references."""
    if run.status != "completed" or run.result is None:
        raise ValueError("this evaluation has no report yet, resume the saved run")
    stored = project.artifacts.read(run.result.artifact_id)
    if (
        stored.manifest.artifact_type != "model-evaluation-report"
        or artifact_input(stored.manifest) != run.result
        or stored.manifest.inputs != (run.plan,)
        or run.plan != artifact_input(project.artifacts.read(run.run_id).manifest)
    ):
        raise ValueError("evaluation manifests differ from the selected run")
    evidence = ReportEvidence.model_validate_json(
        project.artifacts.read_bytes(run.result.artifact_id, "report.json")
    )
    if (
        evidence.run_id != run.run_id
        or evidence.project != project.paths.project_id
        or evidence.report.report_id != run.result.artifact_id
        or evidence.tasks != run.prepared.tasks
        or not envelope_matches_manifest(evidence.report, stored.manifest)
    ):
        raise ValueError("report evidence belongs to a different evaluation")
    return evidence


def export_report(project: ProjectStore, run: EvaluationRun) -> tuple[Path, Path]:
    """Export verified evidence without invoking the evaluator.

    Args:
        project: Project owning the comparison.
        run: Completed execution receipt.

    Returns:
        Paths to the full JSON report and one JSONL record per rollout.
    """
    evidence = load_report_evidence(project, run)
    root = run_directory(project, run.run_id)
    report_path = root / "report.json"
    rollouts_path = root / "rollouts.jsonl"
    write_text_atomic(rollouts_path, "".join(r.model_dump_json() + "\n" for r in evidence.rollouts))
    write_text_atomic(report_path, evidence.model_dump_json())
    return report_path, rollouts_path
