"""Execute and replay bounded candidate trials and judgments for a frozen comparison."""

import math
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from exp.common.core.artifacts import sha256_json, stable_id
from exp.common.models import CandidateTokenPrice, NumericMeasurement, combine_economics
from exp.common.progress import ProgressHook, report
from exp.common.project import ProjectStore
from exp.eval.contracts import EvaluationCell, EvaluationRuntime, Judgment, Rollout, StopReason
from exp.eval.export import ReportEvidence, RolloutArtifact
from exp.eval.prepare import EvaluationRun
from exp.eval.report import EvaluationRow, build_model_evaluation_report, candidate_usage_cost
from exp.runtime.models.budget import RequestBudget


def _phase[Item, Result](
    items: Sequence[Item],
    operation: Callable[[Item], Result],
    *,
    stage: str,
    concurrency: int,
    progress: ProgressHook | None,
) -> list[Result]:
    """Keep at most one batch in flight and present completed results in plan order."""
    report(progress, stage, completed=0, total=len(items))
    results: list[Result] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending = deque(pool.submit(operation, item) for item in items[:concurrency])
        remaining = iter(items[concurrency:])
        while pending:
            results.append(pending.popleft().result())
            report(progress, stage, completed=len(results), total=len(items))
            if len(results) + len(pending) < len(items):
                pending.append(pool.submit(operation, next(remaining)))
    return results


def _trial(
    runtime: EvaluationRuntime, budget: RequestBudget, maximum: float, cell: EvaluationCell
) -> RolloutArtifact:
    """Expose only candidate-visible inputs and replay exactly one recorded attempt."""
    visible = cell.model_copy(
        update={"task": cell.task.model_copy(update={"reference_answer": None}, deep=True)}
    )
    with budget.scope(cell.cell_id):
        result = budget.call(
            role="rollout",
            fingerprint=sha256_json(cell),
            maximum_cost_usd=maximum,
            operation=lambda: runtime.rollout(visible),
            encode=Rollout.model_dump_json,
            decode=Rollout.model_validate_json,
            charge=lambda value: value.cost_usd,
        )
    return RolloutArtifact(
        rollout_id=stable_id("rollout", {"cell": cell.cell_id, "result": sha256_json(result)}),
        task_id=cell.task.task_id,
        candidate=cell.candidate.model,
        repeat=cell.repeat,
        calls=result.calls,
        cost_usd=result.cost_usd,
        stop_reason=result.stop_reason,
        final_output=result.final_output,
        error=result.error,
    )


def _grade(
    runtime: EvaluationRuntime,
    budget: RequestBudget,
    maximum: float,
    pair: tuple[EvaluationCell, RolloutArtifact],
) -> Judgment:
    """Bind each grading receipt to the exact completed output it scored."""
    cell, rollout = pair
    with budget.scope(cell.cell_id):
        return budget.call(
            role="judge",
            fingerprint=sha256_json(rollout),
            maximum_cost_usd=maximum,
            operation=lambda: runtime.judge(
                cell.model_copy(deep=True), rollout.model_copy(deep=True)
            ),
            encode=Judgment.model_dump_json,
            decode=Judgment.model_validate_json,
            charge=lambda value: value.cost_usd,
        )


def _row(
    run_id: str,
    protocol_id: str,
    cell: EvaluationCell,
    rollout: RolloutArtifact,
    price: CandidateTokenPrice,
    judgment: Judgment | None,
) -> EvaluationRow:
    """Keep candidate-only cost separate from trial spending and preserve missing measurements."""
    costs = [candidate_usage_cost(call.usage, price) for call in rollout.calls]
    cost = None
    if costs and all(item is not None for item in costs):
        cost = NumericMeasurement(
            value=math.fsum(item.value for item in costs if item is not None),
            provenance="estimated",
        )
    score = judgment.score if judgment else None
    return EvaluationRow(
        cell_id=cell.cell_id,
        task_id=cell.task.task_id,
        candidate_alias=cell.candidate.alias,
        repeat=cell.repeat,
        protocol_id=protocol_id,
        purpose=cell.task.partition,
        source_run_id=run_id,
        status="failed" if rollout.error else "incomplete" if score is None else "completed",
        rollout_id=rollout.rollout_id,
        judgment_id=stable_id("judgment", {"rollout": rollout.rollout_id, "score": score})
        if score is not None
        else None,
        score=score,
        candidate_cost_usd=cost,
        candidate_latency_seconds=combine_economics(rollout.calls).latency_seconds,
        judge_cost_usd=NumericMeasurement(value=judgment.cost_usd, provenance="observed")
        if judgment
        else None,
        error=rollout.error,
    )


def compare(
    project: ProjectStore,
    run: EvaluationRun,
    runtime: EvaluationRuntime,
    progress: ProgressHook | None,
) -> ReportEvidence:
    """Run the selected matrix under one shared ledger and compare its paired measurements.

    Each cell has independent trial and judging coordinates. A resumed pass reads successful
    responses from the ledger and refuses to repeat any dispatch whose outcome is unknown.
    """
    plan = run.prepared
    options = plan.options
    budget = RequestBudget(
        project, identity=run.plan.sha256, maximum_cost_usd=run.spending_limit_usd
    )
    cells = [
        EvaluationCell(
            cell_id=stable_id(
                "cell",
                {
                    "run": run.run_id,
                    "task": task.task_id,
                    "model": candidate.alias,
                    "repeat": repeat,
                },
            ),
            task=task,
            candidate=candidate,
            repeat=repeat,
            options=options,
        )
        for task in plan.tasks
        for candidate in plan.candidates
        for repeat in range(options.repeats)
    ]
    rollouts = _phase(
        cells,
        partial(_trial, runtime, budget, plan.protocol.maximum_rollout_cost_usd),
        stage="simulation",
        concurrency=options.maximum_concurrency,
        progress=progress,
    )
    pairs = list(zip(cells, rollouts, strict=True))
    eligible = [pair for pair in pairs if pair[1].stop_reason == StopReason.COMPLETED]
    grades = _phase(
        eligible,
        partial(_grade, runtime, budget, plan.protocol.maximum_judgment_cost_usd),
        stage="judging",
        concurrency=options.maximum_concurrency,
        progress=progress,
    )
    by_id = {cell.cell_id: grade for (cell, _), grade in zip(eligible, grades, strict=True)}
    prices = {price.candidate_alias: price for price in plan.prices}
    protocol_id = stable_id("protocol", plan.protocol)
    rows = tuple(
        _row(
            run.run_id,
            protocol_id,
            cell,
            rollout,
            prices[cell.candidate.alias],
            by_id.get(cell.cell_id),
        )
        for cell, rollout in pairs
    )
    report(progress, "report")
    comparison = build_model_evaluation_report(
        evaluation_id=stable_id("evaluation", [sha256_json(row) for row in rows]),
        plan=run.plan,
        tasks=plan.tasks,
        candidates=plan.candidates,
        repeats=options.repeats,
        rows=rows,
        created_at=plan.created_at,
        code_revision=plan.code_revision,
    )
    return ReportEvidence(
        project=project.paths.project_id,
        run_id=run.run_id,
        report=comparison,
        judgment_status=plan.protocol.judgment_status,
        world_model=plan.protocol.world_model,
        judge_model=plan.protocol.judge_model,
        tasks=plan.tasks,
        rows=rows,
        rollouts=tuple(rollouts),
        simulation_cost_usd=math.fsum(trial.cost_usd for trial in rollouts),
        judge_cost_usd=math.fsum(grade.cost_usd for grade in grades),
    )
