"""Inputs and results exchanged with an already prepared evaluation environment."""

from enum import StrEnum
from typing import Literal, Protocol, Self

from pydantic import Field, model_validator

from exp.common.core.artifacts import ArtifactId, ContractModel, StructuredFailure
from exp.common.models import AssistantAction, OperationEconomics, RoutedCandidateSnapshot
from exp.common.tasks import TaskCase


class ModelEvaluationOptions(ContractModel):
    """Controls shared by all model attempts in one comparison.

    Attributes:
        maximum_steps: Candidate turn ceiling per episode, default 100.
        maximum_rollout_output_tokens: Total output token ceiling per episode.
        maximum_concurrency: Simultaneous attempts per phase, default eight.
        repeats: Independent trials per model and task, default one.
        maximum_judge_output_tokens: Output token ceiling for each grading request.
        include_mined: Include mined tasks alongside authored tasks by default.
    """

    maximum_steps: int = Field(default=100, ge=1)
    maximum_rollout_output_tokens: int = Field(default=1_000_000, gt=0)
    maximum_concurrency: int = Field(default=8, ge=1)
    repeats: int = Field(default=1, ge=1)
    maximum_judge_output_tokens: int = Field(default=8192, gt=0)
    include_mined: bool = True


class EvaluationProtocol(ContractModel):
    """Frozen identity and cost bounds of the supplied evaluation runtime.

    Attributes:
        revision: Caller-owned identity covering the exact environment, rubric and evaluator.
        world_model: Simulator identity for the report.
        judge_model: Grader identity for the report.
        judgment_status: Whether the rubric has human calibration, provisional by default.
        maximum_rollout_cost_usd: Maximum charge per trial, including retries and environment.
        maximum_judgment_cost_usd: Maximum charge for grading a trial, including retries.
    """

    revision: str = Field(min_length=1)
    world_model: str = Field(min_length=1)
    judge_model: str = Field(min_length=1)
    judgment_status: Literal["provisional", "human_calibrated"] = "provisional"
    maximum_rollout_cost_usd: float = Field(ge=0, allow_inf_nan=False)
    maximum_judgment_cost_usd: float = Field(ge=0, allow_inf_nan=False)


class StopReason(StrEnum):
    """Terminal reason captured for an agent episode."""

    COMPLETED = "completed"
    AGENT_STOP = "agent_stop"
    MAXIMUM_STEPS = "maximum_steps"
    MAXIMUM_OUTPUT_TOKENS = "maximum_output_tokens"
    MAXIMUM_TIME = "maximum_time"
    MAXIMUM_COST = "maximum_cost"
    CONTEXT_OVERFLOW = "context_overflow"
    LENGTH = "length"
    FAILURE = "failure"
    CANCELLED = "cancelled"


class EvaluationCell(ContractModel):
    """One independently addressable trial.

    Attributes:
        cell_id: Stable identifier for the run, candidate, task and repeat.
        task: Selected task. Only the judge receives its reference answer.
        candidate: Exact candidate identity from the planning catalog.
        repeat: Zero-based independent trial number.
        options: Frozen execution limits the runtime must enforce.
    """

    cell_id: ArtifactId
    task: TaskCase
    candidate: RoutedCandidateSnapshot
    repeat: int = Field(ge=0)
    options: ModelEvaluationOptions


class Rollout(ContractModel):
    """Observable result of one candidate episode.

    Attributes:
        stop_reason: Actual termination condition. Only completed trials are graded.
        final_output: Final visible reply or tool calls, absent when unavailable.
        calls: Per-request candidate meters in order, excluding environment and judge calls.
        cost_usd: Whole trial charge, including environment work and retries.
        error: Structured explanation required for failed attempts.
    """

    stop_reason: StopReason
    final_output: AssistantAction | None = None
    calls: tuple[OperationEconomics, ...] = ()
    cost_usd: float = Field(ge=0, allow_inf_nan=False)
    error: StructuredFailure | None = None

    @model_validator(mode="after")
    def validate_failure(self) -> Self:
        """Require a failure explanation exactly when execution failed."""
        if (self.stop_reason == StopReason.FAILURE) != (self.error is not None):
            raise ValueError("supply a structured error only for failed rollouts")
        return self


class Judgment(ContractModel):
    """Grade against the supplied rubric.

    Attributes:
        score: Normalized score, or None when the grader could not score the episode.
        cost_usd: Total grading charge, including unsuccessful attempts.
    """

    score: float | None = Field(ge=0, le=1, allow_inf_nan=False)
    cost_usd: float = Field(ge=0, allow_inf_nan=False)


class EvaluationRuntime(Protocol):
    """Execute prepared scenarios and grade them with the caller's frozen rubric.

    Implementations must be safe up to the selected concurrency, honor the selected model
    and per-call limits, and isolate each trial. Each method must enforce its own quoted
    bound before incurring costs. Return known failures as results. An exception during
    a dispatch leaves its charge unresolved and blocks automatic redispatch.
    """

    @property
    def protocol(self) -> EvaluationProtocol:
        """Identify this runtime and its retry-inclusive bounds before dispatch."""
        ...

    def rollout(self, cell: EvaluationCell) -> Rollout:
        """Execute one candidate trial in a fresh environment within the approved limits."""
        ...

    def judge(self, cell: EvaluationCell, rollout: Rollout) -> Judgment:
        """Grade the completed trial using its private reference and the frozen rubric."""
        ...
