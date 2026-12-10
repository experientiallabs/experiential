"""Durable judgment-budget ledger tests beside its evaluation owner."""

from __future__ import annotations

from pathlib import Path

import pytest

from exp.common.evaluations import build_evaluation_plan
from exp.common.judging import Judgment, verify_persisted_calibration
from exp.common.project import artifact_input
from exp.optimize.evaluation.contracts import EvaluationJudge
from exp.optimize.evaluation.errors import ModelEvaluationError
from exp.optimize.evaluation.grounding.simulation_spec import build_evaluation_simulation_spec
from exp.optimize.evaluation.judgment_budget import complete_cell_evidence
from exp.optimize.evaluation.service_test import _Judge, _prepared
from exp.optimize.evaluation.simulation import run_or_load_simulation
from exp.optimize.evaluation.tests.simulation_fixtures_test import _TIME, _SimulatorFactory


def test_judgment_budget_resumes_interrupted_dispatch_without_widening_budget(
    tmp_path: Path,
) -> None:
    """Resume an interrupted paid dispatch under its reserved slot and stay budget-bound.

    Args:
        tmp_path: Isolated project root for durable judgment reservations.
    """
    project, setup = _prepared(tmp_path)
    judge = _Judge()
    judge.fail_on_call = 3
    completed = project.load_project().build
    assert completed is not None
    protocol = setup.simulation_protocol
    calibration, calibration_input = verify_persisted_calibration(
        project, protocol.judge_calibration_id
    )
    plan = build_evaluation_plan(
        project.artifacts,
        task_set_id=completed.task_set.artifact_id,
        candidate_snapshots=setup.candidates,
        pricing_snapshot_id=setup.pricing_snapshot_id,
        observed_cells=(),
        repeats=(0,),
        additional_inputs=(calibration_input,),
        created_at=_TIME,
        code_revision="test-revision",
    )
    plan_input = artifact_input(project.artifacts.read(plan.plan_id).manifest)
    spec = build_evaluation_simulation_spec(
        plan,
        plan_input,
        completed.task_set,
        setup,
        10.0,
        _TIME,
        "test-revision",
        plan.cells,
        phase="evaluation",
        stop_on_overspend=True,
    )
    simulated = run_or_load_simulation(project, plan, spec, _SimulatorFactory())
    review = EvaluationJudge(calibration.rubric_id, calibration.calibration_id)

    def reject_overspend(_stop: bool, error: str, _detail: str) -> None:
        """Refuse a judgment that would exceed the finite provider allowance."""
        raise ModelEvaluationError(error)

    def complete() -> None:
        """Resume the actual judgment ledger under the same three-dispatch ceiling."""
        complete_cell_evidence(
            project,
            plan_input,
            plan.cells,
            simulated.artifact_ids,
            setup,
            review,
            judge,
            3,
            remaining_cost_usd=10.0,
            stop_on_overspend=True,
            spend_ceiling_crossed=reject_overspend,
        )

    with pytest.raises(RuntimeError, match="judgment dispatch interruption"):
        complete()
    assert judge.calls == 3
    assert (
        sum(
            project.artifacts.read(artifact_id).manifest.artifact_type == "judgment-dispatch"
            for artifact_id in project.artifacts.list_ids()
        )
        == 3
    )

    with pytest.raises(ModelEvaluationError, match="judgment dispatch budget exhausted"):
        complete()
    assert judge.calls == 4
    assert (
        sum(
            project.artifacts.read(artifact_id).manifest.artifact_type == "judgment-dispatch"
            for artifact_id in project.artifacts.list_ids()
        )
        == 3
    )

    first_judgment_id = next(
        artifact_id
        for artifact_id in project.artifacts.list_ids()
        if project.artifacts.read(artifact_id).manifest.artifact_type == "judgment"
    )
    first_judgment = Judgment.model_validate_json(
        project.artifacts.read_bytes(first_judgment_id, "judgment.json")
    )
    forged = first_judgment.model_copy(
        update={
            "judgment_id": "judgment-forged-cross-plan",
            "judge_prompt_sha256": "f" * 64,
        }
    )
    project.artifacts.write_json(
        artifact_id=forged.judgment_id,
        artifact_type="judgment",
        envelope=forged,
        files={"judgment.json": forged},
    )
    with pytest.raises(ModelEvaluationError, match="exact plan review pins"):
        complete()
    assert judge.calls == 4
