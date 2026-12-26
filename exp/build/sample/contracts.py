"""Public inputs, immutable task definitions and readers for interactive sampling."""

from __future__ import annotations

from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, model_validator

from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.ground.contracts import EnvironmentRef, GroundedEnvironment
from exp.build.sample.rubrics import Rubric, RubricCheck
from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactId,
    ArtifactInput,
    ContractModel,
    JsonObject,
    Sha256,
    assert_secret_free,
    sha256_json,
    stable_id,
)

type Feature = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9_.-]{0,127}$")]
type Partition = Literal["fit", "held_out"]


class ScoreKey(ContractModel):
    """Identify one measurement on the individual recording.

    Attributes:
        kind: Tool availability, local signal or incident, state probability,
            or one proposition from a whole-request actor decision.
        key: Case-sensitive capability, signal, incident, state or skill ID.
        revision: Optional pin for the selected family revision.
    """

    kind: Literal["capability", "signal", "incident", "state", "applies", "conflict", "handled"]
    key: Feature
    revision: Sha256 | None = None


class ScoreFilter(ScoreKey):
    """Require a known measurement in an inclusive interval.

    Attributes:
        minimum: Lower bound, default zero.
        maximum: Upper bound, default one.
    """

    minimum: float = Field(default=0, ge=0, le=1, strict=True)
    maximum: float = Field(default=1, ge=0, le=1, strict=True)

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        """Reject inverted score ranges before opening any project."""
        if self.maximum < self.minimum:
            raise ValueError("Set the maximum score at or above the minimum.")
        return self


class Recording(ContractModel):
    """A separately addressable observation of the same initiating input.

    Attributes:
        request_id: Supported source request, never a substitute for the selected one.
        environment: Exact world that supported this recording, possibly different.
        conversation_id: Original conversation for retrieving ordered evidence.
        trace_refs: Source recording references within the pinned checkpoint.
    """

    request_id: ArtifactId
    environment: EnvironmentRef
    conversation_id: ArtifactId
    trace_refs: tuple[ArtifactId, ...]


class Candidate(Recording):
    """One observed cutoff, with private references for later inspection.

    Attributes:
        input_id: Exact initiating input identity, including history and declarations.
        leakage_group_id: Indivisible split identity across all families.
        partition: Stable allocation of the leakage group.
        ordinal: One-based user turn within the recording.
        other_recordings: Other supported occurrences of the exact input in the
            selected environments. Keep their worlds, actions and labels separate.
        state_tags: Positive broad, component and mechanics IDs, absent if unscored.
        skills: Skills with handled or conflict verdicts, absent if unassessed.
        errors: Confirmed local incident types and request-level conflict IDs.
        signals: Local diagnostic types, including retries and tool failures.
    """

    input_id: ArtifactId
    leakage_group_id: ArtifactId
    partition: Partition
    ordinal: int = Field(ge=1)
    other_recordings: tuple[Recording, ...] = ()
    state_tags: tuple[Feature, ...] | None
    skills: tuple[Feature, ...] | None
    errors: tuple[Feature, ...]
    signals: tuple[Feature, ...]


class EpisodeDefinition(ContractModel):
    """Bound one actor attempt using sequential tool calls and a final answer.

    Attributes:
        max_turns: Positive limit on actor replies, including the final answer.
        max_actions: Positive limit on submitted tool calls, including failures.
    """

    max_turns: int = Field(default=12, gt=0, strict=True)
    max_actions: int = Field(default=16, gt=0, strict=True)


class TaskInput(ContractModel):
    """A caller-provided interactive task or explicit variation.

    Attributes:
        task_id: Caller-assigned stable identity, unique within the suite.
        environment_id: Exact world within the selected grounding checkpoint.
        request: Visible initiating user turn.
        kind: Origin of the supplied example. A derived task requires a parent.
        parent_request_id: Supported request providing lineage for a derived task.
        title: Optional actor-visible title.
        history: Ordered visible messages before the new user turn.
        initial_state: Concrete private starting facts for the attempt.
        policy: Private world guidelines, separate from the actor instructions.
        permissions: Task-specific permissions interpreted by the simulator.
        goal: Private objective, defaulting to the request.
        rubric: Supplied effective task checks or the local baseline when omitted.
    """

    task_id: ArtifactId
    environment_id: ArtifactId
    request: str = Field(min_length=1, repr=False)
    kind: Literal["authored", "synthetic", "derived"] = "authored"
    parent_request_id: ArtifactId | None = None
    title: str | None = Field(default=None, min_length=1)
    history: tuple[JsonObject, ...] = Field(default=(), repr=False)
    initial_state: JsonObject = Field(default_factory=dict, repr=False)
    policy: JsonObject = Field(default_factory=dict, repr=False)
    permissions: JsonObject = Field(default_factory=dict, repr=False)
    goal: str | None = Field(default=None, min_length=1, repr=False)
    rubric: Rubric | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def _check_origin(self) -> Self:
        """Keep parent linkage explicit and refuse empty visible or private goals."""
        if (self.kind == "derived") != (self.parent_request_id is not None):
            raise ValueError("Supply parent_request_id exactly for a derived task.")
        if not self.request.strip() or not (self.goal or self.request).strip():
            raise ValueError("Supply nonblank task text and goal.")
        return self


class SampleInput(EpisodeDefinition):
    """Local, deterministic selection policy applied to approved grounding members.

    Attributes:
        seed: Seed for sampling without replacement. Defaults to zero.
        limit: Maximum recorded requests across the selected worlds.
        required_count: Optional minimum number of active tasks after admission.
        environment_ids: Unique selected environment IDs, all usable worlds by default.
        request_ids: Exact recorded selection in supplied order, exclusive with queries.
        filters: Predicates that must all match. Missing values never match.
        rank_by: Optional descending score ranking with stable identity tie breaking.
        include_recorded: Whether to include recorded tasks in addition to supplied tasks.
        recorded_rubrics: Optional task-specific checks by exact supported request ID.
        authored: Explicit authored, generated or derived cases in supplied order.
        shared_checks: Checks prepended to every task's effective rubric.
        instructions: Optional shared grading guidance.
    """

    seed: int = Field(default=0, strict=True)
    limit: int | None = Field(default=None, gt=0, strict=True)
    required_count: int | None = Field(default=None, gt=0, strict=True)
    environment_ids: tuple[ArtifactId, ...] = ()
    request_ids: tuple[ArtifactId, ...] = ()
    filters: tuple[ScoreFilter, ...] = ()
    rank_by: ScoreKey | None = None
    include_recorded: bool = True
    recorded_rubrics: dict[ArtifactId, Rubric] = Field(default_factory=dict, repr=False)
    authored: tuple[TaskInput, ...] = Field(default=(), repr=False)
    shared_checks: tuple[RubricCheck, ...] = Field(default=(), repr=False)
    instructions: str | None = Field(default=None, min_length=1, repr=False)

    @model_validator(mode="after")
    def _unambiguous(self) -> Self:
        """Reject contradictory sources and ambiguous identity selections."""
        selections = (
            self.environment_ids,
            self.request_ids,
            tuple(t.task_id for t in self.authored),
            tuple(check.check_id for check in self.shared_checks),
        )
        if any(len(ids) != len(set(ids)) for ids in selections):
            raise ValueError("Select unique environment, request, task and check IDs.")
        query = self.filters or self.rank_by or self.limit
        if self.request_ids and query:
            raise ValueError("Choose either explicit request IDs or a score or limit query.")
        if not self.include_recorded and (
            query or self.request_ids or self.recorded_rubrics or not self.authored
        ):
            raise ValueError(
                "For authored-only sampling, provide cases and omit recorded selectors."
            )
        assert_secret_free(self)
        return self


class TaskRef(ContractModel):
    """One immutable task version.

    Attributes:
        task_id: Stable logical identity.
        revision: Digest of the exact task definition and world pin.
    """

    task_id: ArtifactId
    revision: Sha256


class SuiteRef(ContractModel):
    """One ordered selection of immutable tasks.

    Attributes:
        suite_id: Stable identity over ordered logical tasks.
        revision: Digest binding exact task revisions, selection and evidence.
    """

    suite_id: ArtifactId
    revision: Sha256


class ActorDefinition(ContractModel):
    """Only the actor-visible projection is suitable for model submission.

    Attributes:
        messages: Complete visible history ending at the initiating user turn.
        request: Plain text of that turn for display, already included in messages.
        tools: Tool definitions visible to this actor in the selected world.
    """

    messages: tuple[JsonObject, ...] = Field(min_length=1, repr=False)
    request: str = Field(min_length=1, repr=False)
    tools: tuple[JsonObject, ...] = Field(repr=False)

    @property
    def objective(self) -> str:
        """Use the visible initiating request as the actor's objective."""
        return self.request


class TaskOrigin(ContractModel):
    """Private provenance retained independently from actor-visible content.

    Attributes:
        kind: Recorded member, explicit variation or caller-provided example.
        request_id: Source or parent request where applicable.
        conversation_id: Conversation sharing a unit of suite weight.
        leakage_group_id: Group inherited by recorded and derived tasks.
        trace_refs: Exact in-scope occurrence references.
        redacted: Whether the source actor input required masking.
    """

    kind: Literal["recorded", "derived", "synthetic", "authored"]
    request_id: ArtifactId | None = None
    conversation_id: ArtifactId | None = None
    leakage_group_id: ArtifactId | None = None
    trace_refs: tuple[ArtifactId, ...] = ()
    redacted: bool = False


class InitialConditions(ContractModel):
    """Private values supplied at the start of an isolated attempt.

    Attributes:
        initial_state: Concrete facts or scoped source observations.
        goal: Private task objective.
        policy: Effective task-specific policy context.
        permissions: Effective task-specific restrictions.
    """

    initial_state: JsonObject = Field(repr=False)
    goal: str = Field(min_length=1, repr=False)
    policy: JsonObject = Field(repr=False)
    permissions: JsonObject = Field(repr=False)


class SimulationBinding(InitialConditions):
    """An exact world and the complete instance values required to use it.

    Attributes:
        environment: Resolved immutable simulator definition.
    """

    environment: GroundedEnvironment = Field(repr=False)


class GradingDefinition(ContractModel):
    """The private grading contract for the original simulator conversation.

    Attributes:
        rubric: Effective ordered checks, including shared checks.
        final_prompt: Prompt requesting one final grade in the same private context.
        reference: Fallible recorded outcome and transitions confined to the private session.
    """

    rubric: Rubric = Field(repr=False)
    final_prompt: str = Field(min_length=1, repr=False)
    reference: JsonObject | None = Field(default=None, repr=False)


class TaskDefinition(ContractModel):
    """Frozen task semantics shared by stored and materialized definitions.

    Attributes:
        title: Actor-visible, concise task title.
        origin: Exact selection provenance.
        actor: Public conversation and tools.
        grading: Private checks and instructions.
        episode: Interaction budget.
    """

    title: str = Field(min_length=1)
    origin: TaskOrigin
    actor: ActorDefinition = Field(repr=False)
    grading: GradingDefinition = Field(repr=False)
    episode: EpisodeDefinition

    @property
    def kind(self) -> str:
        """Identify how the task was constructed."""
        return self.origin.kind


class FrozenTask(TaskDefinition):
    """One stored task with a lightweight world reference.

    Attributes:
        task_id: Logical identity stable across revisions of the same intent.
        environment: Exact world pin.
        initialization: Per-attempt initialization facts.
    """

    task_id: ArtifactId
    environment: EnvironmentRef
    initialization: InitialConditions = Field(repr=False)

    @property
    def ref(self) -> TaskRef:
        """Bind the world and effective task independently of other selected tasks."""
        return TaskRef(task_id=self.task_id, revision=sha256_json(self))


class ResolvedTask(TaskDefinition):
    """A trusted caller's complete task, including private evidence.

    Attributes:
        ref: Exact logical and immutable identity.
        simulation: Resolved simulator and starting context.
        weight: Positive relative workload share, independent of trial reward.
    """

    ref: TaskRef
    simulation: SimulationBinding = Field(repr=False)
    weight: float = Field(gt=0, allow_inf_nan=False)


class CandidateOutcome(ContractModel):
    """Admission decision for one selected candidate.

    Attributes:
        candidate_id: Source request ID or supplied task ID.
        environment: Exact environment revision.
        task: Frozen task reference on success.
        reason: Content-free disposition or exclusion reason.
    """

    candidate_id: ArtifactId
    environment: EnvironmentRef
    task: TaskRef | None
    reason: str = Field(min_length=1)


class SampleReport(ContractModel):
    """Content-free coverage summary of a deterministic local build.

    Attributes:
        requests: Supported requests before selection.
        tasks: Total admitted tasks.
        excluded: Selected cases that could not be admitted.
        shortfall: Recorded selection shortfall against the requested limit.
        environments: Admitted counts per world ID.
        origins: Admitted counts by source kind.
        spent_usd: Local construction is free.
    """

    requests: int = Field(ge=0)
    tasks: int = Field(ge=0)
    excluded: int = Field(ge=0)
    shortfall: int = Field(ge=0)
    environments: dict[ArtifactId, int]
    origins: dict[str, int]
    spent_usd: Literal[0] = 0


class InteractiveSuite(ContractModel):
    """Ordered task bindings without duplicating each world's private resources.

    Attributes:
        ground_checkpoint: Exact grounding predecessor.
        settings: Selection policy and explicitly supplied cases.
        tasks: Admitted tasks in suite order.
        outcomes: All selected candidate dispositions.
        report: Content-free coverage and admission counts.
    """

    ground_checkpoint: ArtifactInput
    settings: SampleInput = Field(repr=False)
    tasks: tuple[FrozenTask, ...] = Field(min_length=1, repr=False)
    outcomes: tuple[CandidateOutcome, ...]
    report: SampleReport

    @property
    def suite_ref(self) -> SuiteRef:
        """Bind the entire ordered selection and its effective policy."""
        return SuiteRef(
            suite_id=stable_id("suite", [t.task_id for t in self.tasks]),
            revision=sha256_json(self),
        )


class SampleResult(ArtifactEnvelope):
    """Durable interactive domain output.

    Attributes:
        schema_version: Closed sampling output schema.
        suite: Ordered tasks and their verified predecessor.
    """

    schema_version: Literal[1] = 1
    suite: InteractiveSuite = Field(repr=False)


class SamplePreview(ContractModel):
    """Local cost and coverage estimate for an exact selection.

    Attributes:
        upstream: Exact predecessor.
        output_id: Planned immutable domain output identity.
        checkpoint: Verified exact completion, when available.
        suite_ref: Content digest and logical suite identity.
        report: Selection and admission inventory.
    """

    upstream: ArtifactInput
    output_id: ArtifactId
    checkpoint: ArtifactInput | None
    suite_ref: SuiteRef
    report: SampleReport

    @property
    def requests(self) -> int:
        """Return the eligible input size."""
        return self.report.requests

    @property
    def tasks(self) -> int:
        """Return the admitted task count."""
        return self.report.tasks

    @property
    def excluded(self) -> int:
        """Return the number of omitted selected candidates."""
        return self.report.excluded


class SamplePlan(StagePlan):
    """Preview with an exact task inventory.

    Attributes:
        stage: Always sampling.
        preview: Source identity and task coverage.
    """

    stage: Literal[BuildStage.SAMPLE] = BuildStage.SAMPLE
    preview: SamplePreview

    @property
    def planned_output_id(self) -> str:
        """Return the separately identified domain output."""
        return self.preview.output_id


class Suite(Protocol):
    """Read exact, verified interactive task definitions without model access."""

    @property
    def checkpoint(self) -> ArtifactInput:
        """Return the immutable completed sampling reference."""
        ...

    @property
    def suite_ref(self) -> SuiteRef:
        """Identify the ordered suite including its policy."""
        ...

    @property
    def task_refs(self) -> tuple[TaskRef, ...]:
        """Return active task references in stable suite order."""
        ...

    @property
    def outcomes(self) -> tuple[CandidateOutcome, ...]:
        """Return all candidate dispositions."""
        ...

    @property
    def report(self) -> SampleReport:
        """Return the validated inventory."""
        ...

    def resolve(self, ref: TaskRef) -> ResolvedTask:
        """Resolve exact task content or raise ValueError on any identity mismatch."""
        ...
