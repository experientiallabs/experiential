"""Execution contract for one independently admitted Harbor trial."""

from __future__ import annotations

from typing import Literal, Protocol, Self

from pydantic import Field, StrictBool, model_validator

from exp.common.core.artifacts import ArtifactId, ContractModel, JsonObject, Sha256
from exp.runtime.harbor.tasks import TaskIdentity, TaskSnapshot


class Trial(ContractModel):
    """A single frozen actor, task and repeat.

    Attributes:
        attempt_id: Deterministic identity for the task, actor and repeat.
        task: Exact package contents and simulator binding.
        model: Candidate gateway alias or built-in baseline.
        repeat: Zero-based repetition.
        agent: Runner behavior. A portable task executes its actor in the verifier.
        max_turns: Hard bound for candidate model dispatches.
        timeout_seconds: Overall timeout including sandbox setup.
        maximum_cost_usd: Total authorized upper bound, absent for externally metered trials.
        gateway_revision: Pinned gateway settings digest for model-backed trials.
    """

    attempt_id: Sha256
    task: TaskIdentity
    model: ArtifactId
    repeat: int = Field(ge=0)
    agent: Literal["portable", "terminus-2", "nop", "oracle"]
    max_turns: int = Field(ge=1, le=10000)
    timeout_seconds: int = Field(ge=1, le=86400)
    maximum_cost_usd: float | None = Field(ge=0, allow_inf_nan=False)
    gateway_revision: Sha256 | None = None


class TrialResult(ContractModel):
    """Original Harbor outcome, with only authorized actor-side evidence.

    Attributes:
        status: Separate scored, unavailable and infrastructure outcomes.
        reward: A normalized scalar only for a scored attempt.
        passed: Optional explicit pass decision.
        error_code: Required content-free reason for a missing score.
        messages: Optional ordered actor-visible trajectory.
        final_answer: Optional final text when available separately.
        stop_reason: Recorded termination reason, if known.
        usage: Candidate token counts, absent when unmeasured.
        cost_usd: Whole trial spend when measured, including grading.
        latency_seconds: Trial wall time if measured.
        unavailable: Evidence withheld from the reader.
    """

    status: Literal["scored", "unscored", "error"]
    reward: float | None = Field(default=None, ge=0, le=1, strict=True, allow_inf_nan=False)
    passed: StrictBool | None = None
    error_code: ArtifactId | None = None
    messages: tuple[JsonObject, ...] = Field(default=(), repr=False)
    final_answer: str | None = Field(default=None, repr=False)
    stop_reason: str | None = None
    usage: dict[str, int] | None = None
    cost_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    latency_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    unavailable: tuple[Literal["messages", "tools", "answer", "state"], ...] = ()

    @model_validator(mode="after")
    def _valid_score(self) -> Self:
        """Refuse ambiguous failures and fabricated zero rewards."""
        if self.status == "scored":
            if self.reward is None or self.error_code is not None:
                raise ValueError("A scored trial requires its original numeric reward.")
        elif self.reward is not None or self.passed is not None or not self.error_code:
            raise ValueError("An unscored trial requires a reason and no reward.")
        return self


class TrialExecutor(Protocol):
    """Caller-owned single-attempt runner bound to a particular execution revision.

    Each call runs one isolated task or returns its verified existing receipt.
    Implementations must enforce the trial limits and authorization, clean up
    sandboxes, never retry uncertain spend and raise on an unresolved dispatch.
    """

    @property
    def revision(self) -> str:
        """Identify the complete harness, deployment and pricing policy."""
        ...

    def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
        """Run exactly the supplied snapshot, returning only permitted evidence."""
        ...
