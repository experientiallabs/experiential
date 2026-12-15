"""Freeze a model comparison over explicit task inputs without provider calls."""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from exp.common.core.artifacts import ArtifactEnvelope, ArtifactId, ArtifactInput, ContractModel
from exp.common.models import CandidateTokenPrice, ModelAlias, ModelCatalog, RoutedCandidateSnapshot
from exp.common.project import ProjectStore
from exp.common.project.paths import validate_local_id
from exp.common.tasks import TaskCase
from exp.eval.contracts import EvaluationProtocol, ModelEvaluationOptions
from exp.runtime.models import RuntimeModelCatalog


class EvaluationDefaults(ContractModel):
    """Choices for a new comparison.

    Attributes:
        models: At least two distinct candidate aliases from one catalog.
        options: Execution limits, selection and repeat count shared by all candidates.
        minimum_scenarios: Minimum distinct selected tasks, default twenty.
    """

    models: tuple[ModelAlias, ...] = Field(min_length=2)
    options: ModelEvaluationOptions = Field(default_factory=ModelEvaluationOptions)
    minimum_scenarios: int = Field(default=20, ge=1)

    @model_validator(mode="after")
    def distinct_models(self) -> Self:
        """Reject duplicate model aliases before taking snapshots."""
        if len(set(self.models)) != len(self.models):
            raise ValueError("choose distinct candidate aliases for the comparison")
        return self


class EvaluationCostPlan(ContractModel):
    """Conservative preflight for the complete comparison.

    Attributes:
        judgment_count: Maximum number of judgments across tasks, models and repeats.
        estimated_cost_usd: Upper bound assuming every rollout runs and is graded.
    """

    judgment_count: int = Field(gt=0)
    estimated_cost_usd: float = Field(ge=0, allow_inf_nan=False)


class PreparedModelEvaluation(ArtifactEnvelope):
    """Complete provider-free inputs of an independently replayable evaluation.

    Attributes:
        tasks: Selected tasks in execution order, including private grading references.
        candidates: Model snapshots in comparison order.
        prices: Per-candidate schedules in the same order as the snapshots.
        options: Bounds enforced by the runner and supplied runtime.
        protocol: Frozen evaluator, environment, rubric and cost bounds.
        cost: Total allowance needed to run the full matrix at the quoted bounds.
    """

    tasks: tuple[TaskCase, ...] = Field(min_length=1)
    candidates: tuple[RoutedCandidateSnapshot, ...] = Field(min_length=2)
    prices: tuple[CandidateTokenPrice, ...]
    options: ModelEvaluationOptions
    protocol: EvaluationProtocol
    cost: EvaluationCostPlan


class EvaluationRun(ContractModel):
    """Saved comparison with separately authorized execution limits.

    Attributes:
        run_id: Immutable plan artifact identity.
        plan: Exact manifest and digest of the prepared run.
        prepared: Verified inputs and cost bound for every trial.
        spending_limit_usd: Explicit aggregate cap, or None to authorize uncapped accounting.
        status: Current lifecycle state, initially prepared.
        result: Immutable evidence manifest, set on completion.
    """

    run_id: ArtifactId
    plan: ArtifactInput
    prepared: PreparedModelEvaluation
    spending_limit_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    status: Literal["prepared", "running", "paused", "interrupted", "completed"] = "prepared"
    result: ArtifactInput | None = None


def run_directory(project: ProjectStore, run_id: str) -> Path:
    """Resolve the private report directory for a validated evaluation identity."""
    validate_local_id(run_id, label="evaluation run ID")
    return project.paths.runtime_directory / "evaluations" / run_id


def prepare_model_evaluation(
    catalog: ModelCatalog,
    defaults: EvaluationDefaults,
    *,
    tasks: Sequence[TaskCase],
    protocol: EvaluationProtocol,
    code_revision: str,
) -> PreparedModelEvaluation:
    """Validate explicit scenarios, resolve candidate metadata and quote every trial.

    Args:
        catalog: Credential-free candidate metadata and prices.
        defaults: Candidate selection, repeats and execution bounds.
        tasks: Already prepared scenarios with stable identities.
        protocol: Exact evaluator revision and per-operation cost bounds.
        code_revision: Implementation identity for the saved evidence.

    Returns:
        A plan with no open provider clients or references to mutable source files.

    Raises:
        ValueError: Tasks repeat, too few qualify, or candidate pricing is incomplete.
    """
    selected = tuple(
        task for task in tasks if defaults.options.include_mined or task.origin == "authored"
    )
    if len({task.task_id for task in selected}) != len(selected):
        raise ValueError("duplicate task IDs in evaluation, select distinct scenarios")
    if len(selected) < defaults.minimum_scenarios:
        raise ValueError(
            f"only {len(selected)} scenarios selected, supply at least {defaults.minimum_scenarios}"
        )
    for task in selected:
        if len({tool.name for tool in task.tools}) != len(task.tools):
            raise ValueError(f"scenario {task.task_id} has duplicate tool names, fix its tools")
    static = RuntimeModelCatalog(catalog, environment={})
    candidates: list[RoutedCandidateSnapshot] = []
    prices: list[CandidateTokenPrice] = []
    for alias in defaults.models:
        model, capabilities = static.snapshot(alias)
        if capabilities.supports_completions is False:
            raise ValueError(f"{alias} cannot complete requests, choose a candidate model")
        input_price = capabilities.input_cost_per_million_tokens_usd
        output_price = capabilities.output_cost_per_million_tokens_usd
        if input_price is None or output_price is None:
            raise ValueError(f"configure input and output prices for {alias} before evaluation")
        candidates.append(RoutedCandidateSnapshot(alias=alias, model=model))
        prices.append(
            CandidateTokenPrice(
                candidate_alias=alias,
                token_prices=catalog.models[alias].token_prices,
                input_usd_per_million_tokens=input_price,
                output_usd_per_million_tokens=output_price,
                cached_input_usd_per_million_tokens=capabilities.cached_input_cost_per_million_tokens_usd,
                cache_write_usd_per_million_tokens=capabilities.cache_write_cost_per_million_tokens_usd,
            )
        )
    count = len(selected) * len(candidates) * defaults.options.repeats
    return PreparedModelEvaluation(
        schema_version=1,
        created_at=datetime.now(UTC),
        code_revision=code_revision,
        tasks=selected,
        candidates=tuple(candidates),
        prices=tuple(prices),
        options=defaults.options,
        protocol=protocol,
        cost=EvaluationCostPlan(
            judgment_count=count,
            estimated_cost_usd=count
            * (protocol.maximum_rollout_cost_usd + protocol.maximum_judgment_cost_usd),
        ),
    )
