"""Offline evaluation through the public package and the real project store."""

from collections import Counter
from pathlib import Path

import pytest

from exp.common.core.artifacts import FailureCode, StructuredFailure
from exp.common.models import (
    AssistantAction,
    BillingSource,
    ConnectionConfig,
    ModelCapabilities,
    ModelCatalog,
    ModelRecord,
    NumericMeasurement,
    OperationEconomics,
    Usage,
)
from exp.common.project import ProjectStore
from exp.common.tasks import TaskCase
from exp.eval import (
    EvaluationCell,
    EvaluationDefaults,
    EvaluationProtocol,
    Judgment,
    ModelEvaluationOptions,
    ReportEvidence,
    Rollout,
    StopReason,
    execute_run,
    export_report,
    list_runs,
    load_report_evidence,
    load_run,
    prepare_run,
    save_run,
)
from exp.eval.evidence import read_rollouts
from exp.runtime.models.budget import SpendLimitReached


def _catalog() -> ModelCatalog:
    """Give the two candidates different prices for the same token count."""
    return ModelCatalog(
        connections={"local": ConnectionConfig(provider="openai")},
        models={
            name: ModelRecord(
                connection="local",
                model=name,
                billing_source=BillingSource.HOST_MANAGED,
                capabilities=ModelCapabilities(
                    input_cost_per_million_tokens_usd=price,
                    output_cost_per_million_tokens_usd=price,
                ),
            )
            for name, price in (("alpha", 1.0), ("beta", 2.0))
        },
    )


def _tasks() -> tuple[TaskCase, ...]:
    """Use two explicit tasks with unequal weights and a private expected answer."""
    return (
        TaskCase(
            task_id="refund",
            lineage_group_id="order",
            partition="fit",
            instruction="Refund this order",
            origin="authored",
            reference_answer="Original payment method",
            workload_weight=3,
        ),
        TaskCase(
            task_id="lookup",
            lineage_group_id="tracking",
            partition="held_out",
            instruction="Look up this shipment",
            source_trace_ids=("request-17",),
            workload_weight=1,
        ),
    )


class _Runtime:
    """Supply prepared trial behavior and an independent verifier without network calls."""

    protocol = EvaluationProtocol(
        revision="orders-v1",
        world_model="orders",
        judge_model="verifier",
        maximum_rollout_cost_usd=1,
        maximum_judgment_cost_usd=0.5,
    )

    def __init__(self) -> None:
        """Track every executed cell and grading call across resumes."""
        self.calls: Counter[str] = Counter()

    def rollout(self, cell: EvaluationCell) -> Rollout:
        """Record a model attempt, with one incomplete repeat for beta."""
        assert cell.task.reference_answer is None
        self.calls[cell.cell_id] += 1
        incomplete = (
            cell.candidate.alias == "beta" and cell.task.task_id == "refund" and cell.repeat == 1
        )
        return Rollout(
            stop_reason=StopReason.MAXIMUM_STEPS if incomplete else StopReason.COMPLETED,
            final_output=AssistantAction(content="Done"),
            cost_usd=1,
            calls=(
                OperationEconomics(
                    usage=Usage(input_tokens=8, output_tokens=2),
                    latency_seconds=NumericMeasurement(value=0.2, provenance="observed"),
                ),
            ),
        )

    def judge(self, cell: EvaluationCell, rollout: Rollout) -> Judgment:
        """Use the reference only at grading time and score the two tasks differently."""
        assert rollout.stop_reason == StopReason.COMPLETED
        self.calls["judge"] += 1
        return Judgment(score=float(cell.task.reference_answer is not None), cost_usd=0.5)


def test_resume_and_export_comparable_evidence(tmp_path: Path) -> None:
    """Resume at judging, retain partial results and compare only shared measured pairs."""
    project = ProjectStore(tmp_path, "support")
    runtime = _Runtime()
    defaults = EvaluationDefaults(
        models=("alpha", "beta"),
        minimum_scenarios=2,
        options=ModelEvaluationOptions(repeats=2, maximum_concurrency=1),
    )
    run = prepare_run(
        project,
        _catalog(),
        defaults,
        tasks=_tasks(),
        protocol=runtime.protocol,
        code_revision="test",
    )
    assert run.prepared.cost.estimated_cost_usd == 12
    with pytest.raises(ValueError, match="consent"):
        execute_run(project, run, runtime, provider_spend_consented=False)
    assert not runtime.calls
    run = run.model_copy(update={"spending_limit_usd": 8.0})
    save_run(project, run)
    with pytest.raises(SpendLimitReached):
        execute_run(project, run, runtime, provider_spend_consented=True)
    assert len(runtime.calls) == 8
    reopened = ProjectStore(tmp_path, "support")
    (paused,) = list_runs(reopened)
    assert paused.status == "paused"
    resumed = paused.model_copy(update={"spending_limit_usd": 12.0})
    save_run(reopened, resumed)
    execute_run(reopened, resumed, runtime, provider_spend_consented=True)
    saved = load_run(reopened, run.run_id)
    assert saved.status == "completed"
    evidence = load_report_evidence(reopened, saved)
    assert len(evidence.rows) == len(evidence.rollouts) == 8
    assert evidence.report.compared_cells == 3
    assert evidence.report.excluded_cells == 1
    assert evidence.report.frontier_aliases == ("alpha",)
    alpha, beta = evidence.report.models
    assert alpha.quality == beta.quality == 0.75
    assert alpha.operating_cost_usd == pytest.approx(0.00001)
    assert beta.incomplete_cells == 1
    assert evidence.simulation_cost_usd == 8
    assert evidence.judge_cost_usd == 3.5
    assert runtime.calls.pop("judge") == 7
    assert set(runtime.calls.values()) == {1}
    before = runtime.calls.copy()
    execute_run(reopened, saved, runtime, provider_spend_consented=True)
    assert runtime.calls == before
    report, _ = export_report(reopened, saved)
    assert ReportEvidence.model_validate_json(report.read_bytes()) == evidence
    attempts = read_rollouts(report.with_name("rollouts.jsonl"))
    assert [a.rollout_id for a in attempts] == [a.rollout_id for a in evidence.rollouts]
    assert sum(a.answer == "Done" for a in attempts) == 7
    assert all("tools" in a.unavailable for a in attempts)
    (incomplete,) = [a for a in attempts if a.status == "unscored"]
    assert incomplete.answer is None and incomplete.stop_reason == "maximum_steps"


def test_failed_rollouts_never_become_scores(tmp_path: Path) -> None:
    """Keep a structured provider failure without comparing its successful peer alone."""

    class FailedTrial(_Runtime):
        """Return a known failure from the second model."""

        def rollout(self, cell: EvaluationCell) -> Rollout:
            """Save an explicit provider failure unless the first candidate is running."""
            if cell.candidate.alias == "alpha":
                return super().rollout(cell)
            return Rollout(
                stop_reason=StopReason.FAILURE,
                error=StructuredFailure(code=FailureCode.PROVIDER, message="Refused"),
                cost_usd=0,
            )

    runtime = FailedTrial()
    project = ProjectStore(tmp_path, "support")
    run = prepare_run(
        project,
        _catalog(),
        EvaluationDefaults(
            models=("alpha", "beta"),
            minimum_scenarios=1,
            options=ModelEvaluationOptions(include_mined=False),
        ),
        tasks=_tasks(),
        protocol=runtime.protocol,
        code_revision="test",
    )
    evidence = execute_run(project, run, runtime, provider_spend_consented=True)
    assert len(evidence.tasks) == 1
    assert evidence.report.compared_cells == 0
    assert all(model.quality is None for model in evidence.report.models)
    assert evidence.report.models[1].failed_cells == 1
    assert evidence.rows[1].error is not None and evidence.rows[1].score is None
    assert runtime.calls["judge"] == 1
