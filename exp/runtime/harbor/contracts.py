"""Execution contract for one independently admitted Harbor trial."""

from __future__ import annotations

from typing import Literal, Protocol, Self

from pydantic import Field, StrictBool, model_validator

from exp.common.core.artifacts import ArtifactId, ContractModel, JsonObject, Sha256, sha256_json
from exp.runtime.harbor.tasks import TaskIdentity, TaskSnapshot
from exp.runtime.simulation.driver import Completion, Episode, EpisodeResult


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
        simulator_revision: Effective simulator revision pinned for tool actions.
        judge_model: Terminal grading alias. Defaults to the portable task's simulator.
        judge_revision: Authorized judge deployment. The simulator pin applies only
            when the same alias handles both roles.
        rubric_sha256: Exact wire rubric digest for checking the terminal request.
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
    simulator_revision: str | None = None
    judge_model: ArtifactId | None = Field(default_factory=lambda data: data["task"].simulator)
    judge_revision: str | None = Field(
        default_factory=lambda data: (
            data["simulator_revision"] if data["judge_model"] == data["task"].simulator else None
        ),
        min_length=1,
        max_length=256,
        pattern=r"^[A-Za-z0-9_.:-]+$",
    )
    rubric_sha256: Sha256 | None = None

    def require_simulator_pin(self) -> None:
        """Check the effective deployment before admitting a portable trial."""
        if self.task.simulator and not self.simulator_revision:
            raise ValueError("Missing simulator revision. Pin the deployment with --gateway.")
        if self.task.simulator_revision and self.simulator_revision != self.task.simulator_revision:
            raise ValueError("Simulator revision changed. Select the frozen deployment.")
        if not self.task.simulator:
            if self.judge_model or self.judge_revision:
                raise ValueError("Only a portable simulation may select a judge.")
            return
        if not self.judge_model or not self.judge_revision:
            raise ValueError("Missing judge revision. Pin the judge with --gateway.")
        if (
            self.judge_model == self.task.simulator
            and self.judge_revision != self.simulator_revision
        ):
            raise ValueError("Simulator revision and judge pin differ for the same alias.")

    def run_episode(self, task: TaskSnapshot, complete: Completion) -> EpisodeResult:
        """Run the approved actor and both private roles through a trusted host callback.

        Args:
            task: Exact verified portable snapshot authorized for this attempt.
            complete: Host transport enforcing the named alias, pin and cost on each call.

        Returns:
            Scalar credit and the terminal findings for TrialGrade.from_episode.

        Raises:
            ValueError: Missing pins, changed tasks or malformed observations or findings.
        """
        if self.agent != "portable" or task.identity != self.task or not self.task.simulator:
            raise ValueError("Supply the authorized portable task for this trial.")
        self.require_simulator_pin()
        definition = task.definition()
        if definition["simulator_model"] != self.task.simulator or definition.get(
            "simulator_revision"
        ) not in (None, self.simulator_revision):
            raise ValueError("Simulator revision changed. Restore the verified task.")
        if self.rubric_sha256 and sha256_json(definition["rubric"]) != self.rubric_sha256:
            raise ValueError("Judge rubric differs from the approved task.")
        definition["simulator_revision"] = self.simulator_revision
        definition["max_turns"] = min(self.task.turns, self.max_turns)
        return Episode(
            definition,
            complete,
            judge_model=self.judge_model,
            judge_revision=self.judge_revision,
        ).run_with_grade(actor=self.model)


class TrialGrade(ContractModel):
    """Final verifier findings with no simulator transcript or grading prose.

    Attributes:
        rubric_sha256: Digest of the exact rubric sent for this final operation.
        results: One raw, strictly typed finding for each presented criterion.
        overall: Optional final verdict for a purely diagnostic rubric.
        judge_model: Actual grading alias. Required for a separate judge.
        judge_revision: Actual authorized revision of the grading alias.
    """

    rubric_sha256: Sha256
    results: dict[str, StrictBool | None] = Field(min_length=1, repr=False)
    overall: StrictBool | None = None
    judge_model: ArtifactId | None = None
    judge_revision: str | None = None

    @classmethod
    def from_episode(cls, outcome: EpisodeResult) -> Self:
        """Retain only the original findings and deployment from a pinned embedded run."""
        if not outcome.judge_revision:
            raise ValueError("Supply the trial judge and its revision when starting the episode.")
        return cls(
            rubric_sha256=outcome.rubric_sha256,
            results=outcome.results,
            overall=outcome.overall,
            judge_model=outcome.judge_model,
            judge_revision=outcome.judge_revision,
        )


class TrialResult(ContractModel):
    """Original Harbor outcome with separate actor evidence and private findings.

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
        grade: Optional per-check result for a completed portable grading operation.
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
    grade: TrialGrade | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def _valid_score(self) -> Self:
        """Refuse ambiguous failures and fabricated zero rewards."""
        if self.status == "error" and self.grade is not None:
            raise ValueError("Failed trials cannot carry a verifier grade.")
        if self.status == "scored":
            if self.reward is None or self.error_code is not None:
                raise ValueError("A scored trial requires its original numeric reward.")
        elif self.reward is not None or self.passed is not None or not self.error_code:
            raise ValueError("An unscored trial requires a reason and no reward.")
        return self


class TrialDispatchError(RuntimeError):
    """Expose safe partial evidence while retaining the full trial reservation."""

    def __init__(self, result: TrialResult) -> None:
        """Carry a failed trial without claiming to know its total cost."""
        if result.status != "error":
            raise ValueError("An unresolved dispatch must carry an error without a reward.")
        self.result = result.model_copy(update={"cost_usd": None})
        super().__init__("Harbor trial interrupted. Check its receipts and reconcile spend.")


class TrialExecutor(Protocol):
    """Caller-owned single-attempt runner bound to a particular execution revision.

    Each call runs one isolated task or returns its verified existing receipt.
    Implementations must enforce the trial limits and authorization, clean up
    sandboxes and never retry uncertain spend. Raise TrialDispatchError on an
    unresolved trial to retain its reservation and allow independent trials to proceed.
    """

    @property
    def revision(self) -> str:
        """Identify the complete harness, deployment and pricing policy."""
        ...

    def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
        """Run exactly the supplied snapshot, returning only permitted evidence."""
        ...
