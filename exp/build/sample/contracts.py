"""Selection policies and compact, evidence-bound candidate checkpoints."""

from __future__ import annotations

from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, JsonValue, model_validator

from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.ground.contracts import EnvironmentRef, GroundedEnvironment
from exp.build.sample.authoring.contracts import (
    MAX_GENERATED_CHECKS,
    Asset,
    Authoring,
    AuthoringReport,
    AuthorPin,
    Receipt,
)
from exp.build.sample.rubrics import Rubric, RubricCheck
from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactId,
    ArtifactInput,
    ContractModel,
    JsonObject,
    Sha256,
    assert_secret_free,
)
from exp.common.models import ReasoningEffort
from exp.runtime.models.gateway import GatewaySettings

type Strategy = Literal["representative", "balanced", "state", "error", "skill"]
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


class EpisodeDefinition(ContractModel):
    """Bound one actor attempt using sequential tool calls and a final answer.

    Attributes:
        max_turns: Positive limit on actor replies, including the final answer.
        max_actions: Positive limit on submitted tool calls, including failures.
    """

    max_turns: int = Field(default=12, gt=0, strict=True)
    max_actions: int = Field(default=16, gt=0, strict=True)


class Scenario(ContractModel):
    """One caller-defined episode, independent of any recorded request.

    Attributes:
        task_id: Stable public task identity, unique in the suite.
        request: Exact user message, including whitespace.
        initial_state: Private JSON facts at the start of the episode.
        tools: Only these normalized functions are granted. Empty requires a pinned world.
        environment: Exact usable Ground reference. Otherwise the tools must identify one world.
        policy: Private policy data for the simulator.
        permissions: Private actor access restrictions.
        expected_answer: Optional private reference disclosed only at grading.
        rubric: Complete case-specific policy in place of generated checks.
        episode: Maximum turns and actions for this case.
    """

    task_id: ArtifactId
    request: str = Field(min_length=1, repr=False)
    initial_state: JsonObject = Field(repr=False)
    tools: tuple[JsonObject, ...] = Field(default=(), repr=False)
    environment: EnvironmentRef | None = None
    policy: JsonObject = Field(default_factory=dict, repr=False)
    permissions: JsonObject = Field(default_factory=dict, repr=False)
    expected_answer: JsonValue = Field(default=None, repr=False)
    rubric: Rubric | None = Field(default=None, repr=False, exclude_if=lambda v: v is None)
    episode: EpisodeDefinition = Field(default_factory=EpisodeDefinition)

    @model_validator(mode="after")
    def _validate_case(self) -> Self:
        """Require an actionable request and prevent collisions with private replay data."""
        if not self.request.strip():
            raise ValueError("Supply a nonempty scenario request.")
        if not self.tools and not self.environment:
            raise ValueError("Supply tools or an exact usable Ground environment.")
        if self.initial_state.keys() & {"observation_catalog", "frozen_observations"}:
            raise ValueError("Move reserved replay fields under a named initial_state resource.")
        assert_secret_free(self)
        return self


class SampleInput(ContractModel):
    """Select grounded candidates and author private tasks by default.

    Attributes:
        scenarios: Exact caller cases in submission order, separate from recorded quotas.
        include_recorded: Select recorded requests too. Defaults to true only without scenarios.
        rubric: Complete grading policy for every task. Excludes generated checks and vetoes.
        extra_checks: Shared checks appended once to each generated rubric.
        instructions: Shared private instructions for generated rubrics.
        authoring: Task generation controls. Set None for free candidate selection.
        gateway: Runtime connection and pins, excluded from saved selections.
        max_usd: Optional cumulative generation cap, independent of selection identity.
        strategy: Frequency-weighted draw, equal environment coverage or coverage
            of positive state, confirmed errors or assessed skills.
        focus: Optional subset of state, error or skill IDs. Match any listed ID.
        turns: Auto suppresses recurring follow-up text across independent groups.
            Other modes select opening requests, follow-ups or all turns explicitly.
        partition: Restrict to the fixed fit or held-out groups, or include both.
        seed: Reproducible selection seed. Changing it never changes partitions.
        limit: Maximum candidates and accepted tasks per Ground family. Defaults
            to one for automatic selection. Explicit request IDs bypass the cap.
        max_attempts: Global cap on admission attempts, including failures.
            An explicit allowance above the initial draw permits replacements.
        required_count: Minimum recorded tasks for publication, one when recordings are enabled.
        environment_ids: Exact usable environment IDs, default all.
        request_ids: Exact recorded requests in order, bypassing automatic selection.
        filters: All measurements must match on the same recording.
        rank_by: Descending score with stable identity ties instead of a random draw.
    """

    scenarios: tuple[Scenario, ...] = Field(default=(), repr=False)
    include_recorded: bool = Field(
        default_factory=lambda data: not data.get("scenarios"), strict=True
    )
    rubric: Rubric | None = Field(default=None, repr=False, exclude_if=lambda v: v is None)
    extra_checks: tuple[RubricCheck, ...] = Field(default=(), repr=False)
    instructions: str | None = Field(default=None, min_length=1, repr=False)
    authoring: Authoring | None = Field(default_factory=Authoring)
    gateway: GatewaySettings = Field(default_factory=GatewaySettings, exclude=True)
    max_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False, exclude=True)
    strategy: Strategy = "representative"
    focus: tuple[Feature, ...] = ()
    turns: Literal["auto", "opening", "followup", "all"] = "auto"
    partition: Literal["all", "fit", "held_out"] = "all"
    seed: int = Field(default=0, ge=0, strict=True)
    max_attempts: int | None = Field(default=None, gt=0, strict=True)
    required_count: int | None = Field(default=None, gt=0, strict=True)
    environment_ids: tuple[ArtifactId, ...] = ()
    request_ids: tuple[ArtifactId, ...] = ()
    limit: int | None = Field(
        default_factory=lambda data: (
            1 if data.get("include_recorded") and not data.get("request_ids") else None
        ),
        gt=0,
        strict=True,
    )
    filters: tuple[ScoreFilter, ...] = ()
    rank_by: ScoreKey | None = None

    @property
    def needs_authoring(self) -> bool:
        """Return whether any task needs state authoring or a generated rubric."""
        return self.authoring is not None and (
            self.include_recorded or any(not (self.rubric or s.rubric) for s in self.scenarios)
        )

    @model_validator(mode="after")
    def _composition(self) -> Self:
        """Reject conflicting input sources and grading policies before metered work."""
        if not self.include_recorded:
            if not self.scenarios:
                raise ValueError("Supply at least one scenario or enable recorded selection.")
            if (
                self.limit
                or self.max_attempts
                or self.required_count
                or self.request_ids
                or self.filters
                or self.rank_by
                or self.focus
                or self.strategy != "representative"
                or self.turns != "auto"
                or self.partition != "all"
            ):
                raise ValueError("Remove recorded selection controls or enable include_recorded.")
        if len({s.task_id for s in self.scenarios}) != len(self.scenarios):
            raise ValueError("Supply unique scenario task IDs.")
        individual = any(s.rubric for s in self.scenarios)
        shared = bool(self.extra_checks or self.instructions)
        if self.rubric and individual:
            raise ValueError("Choose a complete suite rubric or individual scenario rubrics.")
        generated = self.include_recorded or any(case.rubric is None for case in self.scenarios)
        if shared and (self.rubric or not generated):
            raise ValueError("Choose complete rubrics or shared additions to generated rubrics.")
        if self.instructions and not self.instructions.strip():
            raise ValueError("Supply nonempty grading instructions.")
        if self.authoring is None and (
            (self.include_recorded and (self.scenarios or self.rubric or shared))
            or any(not (self.rubric or s.rubric) for s in self.scenarios)
        ):
            raise ValueError("Enable authoring for generated tasks or missing rubrics.")
        if len({c.check_id for c in self.extra_checks}) != len(self.extra_checks):
            raise ValueError("Supply unique shared check IDs.")
        reserved = {f"check-{i}" for i in range(1, MAX_GENERATED_CHECKS + 1)}
        if any(c.check_id in reserved for c in self.extra_checks):
            raise ValueError("IDs check-1 through check-32 are reserved for generated checks.")
        return self

    @model_validator(mode="after")
    def _selection(self) -> Self:
        """Require one unambiguous selection order and reachable count bounds."""
        if any(
            len(ids) != len(set(ids))
            for ids in (self.request_ids, self.environment_ids, self.focus)
        ):
            raise ValueError("Choose unique request, environment and focus IDs.")
        if self.request_ids and (
            self.limit
            or self.max_attempts
            or self.filters
            or self.rank_by
            or self.strategy != "representative"
            or self.turns != "auto"
        ):
            raise ValueError("Choose either explicit requests or automatic sampling.")
        if self.focus and self.strategy not in ("state", "error", "skill"):
            raise ValueError("Use focus with the state, error or skill strategy.")
        if self.rank_by and self.strategy != "representative":
            raise ValueError("Choose either rank_by or a coverage strategy.")
        if self.limit and self.max_attempts and self.max_attempts < self.limit:
            raise ValueError("Set max_attempts at least as high as limit.")
        bound = self.max_attempts or len(self.request_ids)
        if bound and self.required_count and self.required_count > bound:
            raise ValueError("Reduce required_count to fit the selection.")
        if (
            not self.authoring
            and not self.scenarios
            and (self.max_usd is not None or self.gateway != GatewaySettings())
        ):
            raise ValueError("Remove gateway and spend settings when Sample runs locally.")
        assert_secret_free(self)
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


class SampleReport(ContractModel):
    """Content-free selection funnel measured in requests and distinct inputs.

    Attributes:
        strategy: Selection policy requested by the caller.
        requests: Supported requests across selected environments before filtering.
        skipped: Counts by mutually exclusive exclusion reason before admission.
        eligible: Distinct automatic candidates or explicitly requested recordings.
        attempted: Candidates checked for usable initiating inputs.
        rejected: Attempted candidates with incomplete or unusable inputs.
        selected: Number of candidates retained.
        shortfall: Unfilled candidate slots summed across the scoped Ground families.
        environments: Selected counts by environment.
        partitions: Selected counts by leakage partition.
        coverage: Counts for the state, skill or error IDs targeted by the strategy.
        spent_usd: Local selection never calls a provider.
    """

    strategy: Strategy
    requests: int = Field(ge=0)
    skipped: dict[str, int]
    eligible: int = Field(ge=0)
    attempted: int = Field(ge=0)
    rejected: int = Field(ge=0)
    selected: int = Field(ge=0)
    shortfall: int = Field(ge=0)
    environments: dict[ArtifactId, int]
    partitions: dict[Partition, int]
    coverage: dict[Feature, int]
    spent_usd: Literal[0] = 0


class Selection(ContractModel):
    """Ordered candidate inventory without copied transcripts or task definitions.

    Attributes:
        ground_checkpoint: Exact predecessor containing private source evidence.
        settings: Complete deterministic selection policy.
        candidates: Approved cutoffs in the order selected.
        rejected_ids: Attempted cutoffs excluded by local validation.
        report: Selection and coverage totals.
    """

    ground_checkpoint: ArtifactInput
    settings: SampleInput
    candidates: tuple[Candidate, ...]
    rejected_ids: tuple[ArtifactId, ...]
    report: SampleReport


class SamplePreview(ContractModel):
    """Exact local selection before publication.

    Attributes:
        upstream: Verified Ground checkpoint.
        output_id: Deterministic result ID.
        checkpoint: Existing completion when available.
        selection_sha256: Digest of the ordered candidates, settings and report.
        report: Counts for the requested selection.
        blockers: Reasons the preview cannot be published.
        calls: Remaining author calls including possible repairs and replacements.
        estimated_cost_usd: Maximum additional authorized cost.
        ceiling_usd: Cumulative operation allowance.
        accounted_usd: Previously settled charges for this operation.
        supplied: Caller cases validated separately from the recorded selection.
        author_model: Generation alias, absent when no generation is required.
        author_reasoning_effort: Requested effort, or None for the deployment setting.
        author_input_tokens: Prompt ceiling including the schema, zero for local selection.
        author_completion_tokens: Joint reasoning and JSON limit, zero for local selection.
    """

    upstream: ArtifactInput
    output_id: ArtifactId
    checkpoint: ArtifactInput | None
    selection_sha256: Sha256
    report: SampleReport
    blockers: tuple[str, ...]
    calls: int = 0
    estimated_cost_usd: float = 0
    ceiling_usd: float = 0
    accounted_usd: float = 0
    supplied: int = Field(default=0, ge=0)
    author_model: str | None = None
    author_reasoning_effort: ReasoningEffort | None = None
    author_input_tokens: int = Field(default=0, ge=0)
    author_completion_tokens: int = Field(default=0, ge=0)


class SamplePlan(StagePlan):
    """Bind the exact selection to pipeline preflight.

    Attributes:
        stage: Always Sample.
        preview: Exact coverage and candidate digest.
    """

    stage: Literal[BuildStage.SAMPLE] = BuildStage.SAMPLE
    preview: SamplePreview

    @property
    def planned_output_id(self) -> str:
        """Return the exact output for the authorized selection."""
        return self.preview.output_id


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
        reference: Optional private evidence or supplied answer shown only for final grading.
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


class Suite(Protocol):
    """Minimum contract for packaging runnable tasks."""

    @property
    def suite_ref(self) -> SuiteRef:
        """Identify the ordered suite including its policy."""
        ...

    @property
    def task_refs(self) -> tuple[TaskRef, ...]:
        """Return active task references in stable suite order."""
        ...

    def resolve(self, ref: TaskRef) -> ResolvedTask:
        """Resolve exact task content or raise ValueError on any identity mismatch."""
        ...


class FrozenTask(TaskDefinition):
    """Private per-task bindings without repeated world definitions or payloads.

    Attributes:
        environment: Verified Ground definition.
        initialization: Private startup facts, policy and task permissions.
        assets: Reference labels mapped to reusable initial observations.
        ref: Immutable identity of the bound definition.
    """

    environment: EnvironmentRef
    initialization: InitialConditions = Field(repr=False)
    assets: dict[str, Asset] = Field(repr=False)
    ref: TaskRef


class AuthoredSuite(ContractModel):
    """Frozen output of task authoring, reproducible without gateway access.

    Attributes:
        pin: Deployment and prices, absent for entirely caller-supplied tasks and checks.
        receipts: Ordered decisions, including explicit rejections.
        tasks: Admitted task definitions in selection order.
        payloads: Deduplicated exact initial values referenced by the tasks.
        report: Admission and metering totals.
    """

    pin: AuthorPin | None
    receipts: tuple[Receipt, ...] = Field(repr=False)
    tasks: tuple[FrozenTask, ...] = Field(repr=False)
    payloads: dict[Sha256, JsonValue] = Field(repr=False)
    report: AuthoringReport


class SampleResult(ArtifactEnvelope):
    """Exact selection and optional generated tasks.

    Attributes:
        schema_version: Closed Sample output format.
        selection: Recorded candidate pool, private settings and verified Ground predecessor.
        authored: Frozen supplied and generated tasks, absent for selection alone.
    """

    schema_version: Literal[4] = 4
    selection: Selection
    authored: AuthoredSuite | None = Field(default=None, repr=False)
