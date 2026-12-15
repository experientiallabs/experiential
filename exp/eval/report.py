"""Workload-weighted model comparisons over shared, measured task and repeat pairs."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from datetime import datetime
from typing import Literal

from pydantic import Field, field_validator, model_validator

from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactId,
    ArtifactInput,
    ContractModel,
    StructuredFailure,
    stable_id,
)
from exp.common.models import (
    CandidateTokenPrice,
    ModelAlias,
    NumericMeasurement,
    RoutedCandidateSnapshot,
    Usage,
)
from exp.common.models.token_cost import schedule_usage_cost_nano_usd
from exp.common.tasks import TaskCase


class EvaluationRow(ContractModel):
    """One sparse, explicit task, candidate, and repeat measurement.

    Attributes:
        cell_id: Immutable trial coordinate.
        task_id: Task selected for this trial.
        candidate_alias: Configured model name.
        repeat: Zero-based trial number.
        protocol_id: Frozen environment and grading protocol.
        source_run_id: Owning run, absent before execution.
        purpose: Partition of the task.
        status: Observed production, completed scored, failed, incomplete or unrun evidence.
            Failed and incomplete rows retain their execution costs but cannot carry scores.
        rollout_id: Recorded attempt identity, absent when no rollout was produced.
        judgment_id: Recorded grade identity, present exactly when a score exists.
        score: Normalized rubric score if available.
        candidate_cost_usd: Candidate-only cost under the frozen per-request tariff.
        candidate_latency_seconds: Total candidate latency when all calls were measured.
        world_model_cost_usd: Simulator charge when separately measured.
        retrieval_cost_usd: Retrieval charge when separately measured.
        sandbox_cost_usd: Sandbox charge when separately measured.
        orchestration_cost_usd: Orchestration charge when separately measured.
        judge_cost_usd: Grading charge if grading ran.
        error: Structured failure for a failed trial.
    """

    cell_id: ArtifactId
    task_id: ArtifactId
    candidate_alias: ModelAlias
    repeat: int = Field(ge=0)
    protocol_id: ArtifactId
    source_run_id: str | None = Field(default=None, max_length=512)
    purpose: Literal["fit", "held_out", "fidelity"]
    status: Literal["observed", "completed", "failed", "incomplete", "not_run"]
    rollout_id: ArtifactId | None = None
    judgment_id: ArtifactId | None = None
    score: float | None = Field(default=None, ge=0, le=1)
    candidate_cost_usd: NumericMeasurement | None = None
    candidate_latency_seconds: NumericMeasurement | None = None
    world_model_cost_usd: NumericMeasurement | None = None
    retrieval_cost_usd: NumericMeasurement | None = None
    sandbox_cost_usd: NumericMeasurement | None = None
    orchestration_cost_usd: NumericMeasurement | None = None
    judge_cost_usd: NumericMeasurement | None = None
    error: StructuredFailure | None = None

    @field_validator("score")
    @classmethod
    def _require_finite_score(cls, value: float | None) -> float | None:
        """Refuse non-finite scores before aggregation."""
        if value is not None and not math.isfinite(value):
            raise ValueError("evaluation scores must be finite")
        return value

    @model_validator(mode="after")
    def _require_status_consistency(self) -> EvaluationRow:
        """Require status-specific evidence and economics fields to remain consistent.

        Returns:
            The validated row when its status agrees with every execution field.

        Raises:
            ValueError: Required evidence is absent or forbidden evidence is present.
        """
        if self.status == "failed" and self.error is None:
            raise ValueError("failed evaluation rows require a structured error")
        if self.status != "failed" and self.error is not None:
            raise ValueError("only failed evaluation rows may contain a structured error")
        if self.status in {"completed", "observed"} and self.rollout_id is None:
            raise ValueError("completed and observed rows require a rollout_id")
        if self.status != "not_run" and self.source_run_id is None:
            raise ValueError("started evaluation rows require a source_run_id")
        if (self.judgment_id is None) != (self.score is None):
            raise ValueError("evaluation scores and judgment IDs must be set together")
        if self.status in {"failed", "incomplete"} and (
            self.judgment_id is not None or self.score is not None
        ):
            raise ValueError(
                "failed or incomplete evaluation rows must not contain a judgment or score"
            )
        if self.status == "not_run":
            mutable_fields = (
                self.rollout_id,
                self.judgment_id,
                self.score,
                self.error,
                self.source_run_id,
                self.candidate_cost_usd,
                self.candidate_latency_seconds,
                self.world_model_cost_usd,
                self.retrieval_cost_usd,
                self.sandbox_cost_usd,
                self.orchestration_cost_usd,
                self.judge_cost_usd,
            )
            if any(value is not None for value in mutable_fields):
                raise ValueError("not-run rows must not contain execution evidence")
        return self


class ModelEvaluationMetrics(ContractModel):
    """One worker measured on the same cells as every other reported worker.

    Attributes:
        candidate: Frozen worker identity.
        planned_cells: Positive number of planned scenario/repeat coordinates.
        scored_cells: Number of valid judgments.
        failed_cells: Number of failed cells, distinct from incomplete cells.
        incomplete_cells: Budget or length-limited cells, default 0.
        not_run_cells: Cells without execution evidence.
        compared_cells: Cells in the shared valid comparison cohort.
        quality: Weighted unit-interval quality, or None without a shared cohort.
        operating_cost_usd: Weighted candidate-only cost, or None without a shared cohort.
        latency_seconds: Weighted candidate latency, or None when unavailable.
        operating_cost_estimated: Whether any included cost is estimated, default False.
    """

    candidate: RoutedCandidateSnapshot
    planned_cells: int = Field(ge=1)
    scored_cells: int = Field(ge=0)
    failed_cells: int = Field(ge=0)
    incomplete_cells: int = Field(default=0, ge=0)
    not_run_cells: int = Field(ge=0)
    compared_cells: int = Field(ge=0)
    quality: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    operating_cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    latency_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    operating_cost_estimated: bool = False


class ModelEvaluationReport(ArtifactEnvelope):
    """A descriptive Pareto comparison, with no router policy or activation authority.

    Attributes:
        report_id: Content-derived immutable report identity.
        evaluation_id: Source evaluation dataset identity.
        compared_cells: Number of common valid scenario/repeat coordinates.
        excluded_cells: Coordinates excluded from every worker's comparison.
        models: Worker metrics with identical comparison denominators.
        frontier_aliases: Non-dominated workers on the cost-quality frontier.
    """

    report_id: ArtifactId
    evaluation_id: ArtifactId
    compared_cells: int = Field(ge=0)
    excluded_cells: int = Field(ge=0)
    models: tuple[ModelEvaluationMetrics, ...]
    frontier_aliases: tuple[str, ...]


def candidate_usage_cost(
    usage: Usage | None, price: CandidateTokenPrice
) -> NumericMeasurement | None:
    """Apply frozen catalog rates to recorded tokens without hypothetical retry charges.

    Args:
        usage: Successful rollout's cumulative assistant usage, excluding invalid attempts.
        price: Frozen ordinary, cached-read, cache-write, and output list prices.

    Returns:
        Catalog-priced cost, or unavailable when required usage or cache rates are absent.
        Undeclared cache tokens receive the ordinary input rate; no discount is invented.
    """
    if usage is None:
        return None
    if price.token_prices is not None:
        cost = schedule_usage_cost_nano_usd(price.token_prices, usage)
        return (
            None
            if cost is None
            else NumericMeasurement(value=cost / 1_000_000_000, provenance="estimated")
        )
    cached = usage.cached_input_tokens or 0
    written = usage.cache_write_input_tokens or 0
    if cached + written > usage.input_tokens:
        return None
    if (cached and price.cached_input_usd_per_million_tokens is None) or (
        written and price.cache_write_usd_per_million_tokens is None
    ):
        return None
    cost = (
        (usage.input_tokens - cached - written) * price.input_usd_per_million_tokens
        + cached * (price.cached_input_usd_per_million_tokens or 0)
        + written * (price.cache_write_usd_per_million_tokens or 0)
        + usage.output_tokens * price.output_usd_per_million_tokens
    ) / 1_000_000
    return NumericMeasurement(value=cost, provenance="estimated")


def build_model_evaluation_report(
    *,
    evaluation_id: ArtifactId,
    plan: ArtifactInput,
    tasks: tuple[TaskCase, ...],
    candidates: tuple[RoutedCandidateSnapshot, ...],
    repeats: int,
    rows: tuple[EvaluationRow, ...],
    created_at: datetime,
    code_revision: str,
) -> ModelEvaluationReport:
    """Compare candidates only on the same measured task and repeat pairs.

    Missing grades or prices exclude the coordinate for everyone. Each surviving
    task keeps its workload weight even if only some of its repeats survive.
    """
    weights = {task.task_id: task.workload_weight for task in tasks}
    planned = {
        (task.task_id, repeat, task.partition) for task in tasks for repeat in range(repeats)
    }
    indexed: dict[str, dict[tuple[str, int, str], EvaluationRow]] = {
        candidate.alias: {} for candidate in candidates
    }
    for row in rows:
        key = (row.task_id, row.repeat, row.purpose)
        if row.candidate_alias not in indexed or key not in planned or row.status == "observed":
            raise ValueError("unexpected evaluation row outside the planned comparison")
        if key in indexed[row.candidate_alias]:
            raise ValueError("model comparison repeats a task and repeat coordinate")
        indexed[row.candidate_alias][key] = row
    if not planned or any(set(rows) != planned for rows in indexed.values()):
        raise ValueError("model comparison workers need identical planned scenarios")
    common = tuple(
        sorted(key for key in planned if all(_comparable(rows[key]) for rows in indexed.values()))
    )
    models = tuple(
        _metrics(candidate, indexed[candidate.alias], common, weights) for candidate in candidates
    )
    frontier = tuple(
        model.candidate.alias
        for model in models
        if model.quality is not None
        and model.operating_cost_usd is not None
        and not any(_dominates(other, model) for other in models)
    )
    return ModelEvaluationReport(
        schema_version=1,
        created_at=created_at,
        inputs=(plan,),
        code_revision=code_revision,
        report_id=stable_id("model-report", {"plan": plan.sha256, "evaluation": evaluation_id}),
        evaluation_id=evaluation_id,
        compared_cells=len(common),
        excluded_cells=len(planned) - len(common),
        models=models,
        frontier_aliases=frontier,
    )


def _comparable(row: EvaluationRow) -> bool:
    """Require a completed score and finite nonnegative candidate-only cost."""
    cost = row.candidate_cost_usd
    return (
        row.status == "completed"
        and row.score is not None
        and cost is not None
        and cost.provenance in {"observed", "estimated"}
        and math.isfinite(cost.value)
        and cost.value >= 0
    )


def _metrics(
    candidate: RoutedCandidateSnapshot,
    rows: Mapping[tuple[str, int, str], EvaluationRow],
    common: tuple[tuple[str, int, str], ...],
    weights: dict[str, float],
) -> ModelEvaluationMetrics:
    """Aggregate independently normalized scenario weights over the common measured cohort."""
    selected = tuple(rows[key] for key in common)
    # Repeats divide a scenario's workload weight; extra repetitions never overweight it.
    repeats = Counter(key[0] for key in common)
    row_weights = tuple(weights[row.task_id] / repeats[row.task_id] for row in selected)
    total = math.fsum(row_weights)
    quality = None
    cost = None
    latency = None
    if selected:
        quality = (
            math.fsum(
                weight * row.score
                for row, weight in zip(selected, row_weights, strict=True)
                if row.score is not None
            )
            / total
        )
        cost = (
            math.fsum(
                weight * row.candidate_cost_usd.value
                for row, weight in zip(selected, row_weights, strict=True)
                if row.candidate_cost_usd is not None
            )
            / total
        )
        if all(
            row.candidate_latency_seconds is not None
            and row.candidate_latency_seconds.provenance in {"observed", "estimated"}
            and row.candidate_latency_seconds.value >= 0
            for row in selected
        ):
            latency = (
                math.fsum(
                    weight * row.candidate_latency_seconds.value
                    for row, weight in zip(selected, row_weights, strict=True)
                    if row.candidate_latency_seconds is not None
                )
                / total
            )
    return ModelEvaluationMetrics(
        candidate=candidate,
        planned_cells=len(rows),
        scored_cells=sum(row.score is not None for row in rows.values()),
        failed_cells=sum(row.status == "failed" for row in rows.values()),
        incomplete_cells=sum(row.status == "incomplete" for row in rows.values()),
        not_run_cells=sum(row.status == "not_run" for row in rows.values()),
        compared_cells=len(common),
        quality=quality,
        operating_cost_usd=cost,
        latency_seconds=latency,
        operating_cost_estimated=any(
            row.candidate_cost_usd is not None and row.candidate_cost_usd.provenance == "estimated"
            for row in selected
        ),
    )


def _dominates(left: ModelEvaluationMetrics, right: ModelEvaluationMetrics) -> bool:
    """Use weak cost/quality ordering with at least one strict improvement."""
    if (
        left.quality is None
        or right.quality is None
        or left.operating_cost_usd is None
        or right.operating_cost_usd is None
    ):
        return False
    return (
        left.quality >= right.quality
        and left.operating_cost_usd <= right.operating_cost_usd
        and (left.quality > right.quality or left.operating_cost_usd < right.operating_cost_usd)
    )
