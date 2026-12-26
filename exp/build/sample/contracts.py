"""Selection policies and compact, evidence-bound candidate checkpoints."""

from __future__ import annotations

from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, JsonValue, model_validator

from exp.build.base.contracts import BuildStage, StagePlan
from exp.build.ground.contracts import EnvironmentRef, GroundedEnvironment
from exp.build.sample.authoring.contracts import (
    Asset,
    Authoring,
    AuthoringReport,
    AuthorPin,
    Receipt,
)
from exp.build.sample.rubrics import Rubric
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


class SampleInput(ContractModel):
    """Select grounded candidates and author private tasks by default.

    Attributes:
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
        required_count: Global minimum admitted count for publication, one by default.
        environment_ids: Exact usable environment IDs, default all.
        request_ids: Exact supported requests in order, bypassing automatic selection.
        filters: All measurements must match on the same recording.
        rank_by: Descending score with stable identity ties instead of a random draw.
    """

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
        default_factory=lambda data: None if data.get("request_ids") else 1, gt=0, strict=True
    )
    filters: tuple[ScoreFilter, ...] = ()
    rank_by: ScoreKey | None = None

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
        if not self.authoring and (self.max_usd is not None or self.gateway != GatewaySettings()):
            raise ValueError("Configure an authoring model before setting a gateway or cost cap.")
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
        author_model: Generation alias, absent for selection alone.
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


class EpisodeDefinition(ContractModel):
    """Bound one actor attempt using sequential tool calls and a final answer.

    Attributes:
        max_turns: Positive limit on actor replies, including the final answer.
        max_actions: Positive limit on submitted tool calls, including failures.
    """

    max_turns: int = Field(default=12, gt=0, strict=True)
    max_actions: int = Field(default=16, gt=0, strict=True)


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
        pin: Gateway deployment and pricing used for this run.
        receipts: Ordered decisions, including explicit rejections.
        tasks: Admitted task definitions in selection order.
        payloads: Deduplicated exact initial values referenced by the tasks.
        report: Admission and metering totals.
    """

    pin: AuthorPin
    receipts: tuple[Receipt, ...] = Field(repr=False)
    tasks: tuple[FrozenTask, ...] = Field(repr=False)
    payloads: dict[Sha256, JsonValue] = Field(repr=False)
    report: AuthoringReport


class SampleResult(ArtifactEnvelope):
    """Exact selection and optional generated tasks.

    Attributes:
        schema_version: Closed Sample output format.
        selection: Ordered candidate pool and its verified Ground predecessor.
        authored: Private task assets for a paid authoring build.
    """

    schema_version: Literal[3] = 3
    selection: Selection
    authored: AuthoredSuite | None = Field(default=None, repr=False)
