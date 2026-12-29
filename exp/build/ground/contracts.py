"""Typed configuration, private world definitions and public grounding reader."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Literal, Protocol

from pydantic import Field, JsonValue, ValidationInfo, field_validator

from exp.build.analyze.contracts import (
    Capability,
    RecordedAction,
    RecordedInput,
)
from exp.build.analyze.contracts import (
    ErrorKind as ErrorKind,
)
from exp.build.analyze.contracts import (
    RequestEvidence as RequestEvidence,
)
from exp.build.analyze.contracts import (
    SignalKind as SignalKind,
)
from exp.build.base.contracts import DEFAULT_CHAT_MODEL, BuildStage, StagePlan
from exp.build.ground.world.contracts import Compilation, CompilerPin
from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactId,
    ArtifactInput,
    ContractModel,
    JsonObject,
    Sha256,
    assert_text_secret_free,
    sha256_json,
)
from exp.common.models import ReasoningEffort
from exp.runtime.models.gateway import GatewaySettings

type ReviewMode = Literal["disabled", "advisory", "blocking"]
type ReviewStatus = Literal[
    "compiler_failed", "skipped", "not_applicable", "pass", "fail", "inconclusive"
]


class GroundInput(ContractModel):
    """Request private simulator definitions for approved families.

    Attributes:
        simulator_model: Build chat alias for simulation, replay review and grading.
        compiler_model: Chat alias for two-pass world compilation. Set None for local guides only.
        compiler_reasoning_effort: Low for the default DeepSeek compiler.
            Other aliases use their deployment setting unless overridden.
        seed: Fixed simulator and reviewer seed. Defaults to zero.
        review_mode: Skip paid probes by default. Advisory keeps flagged
            worlds available. Blocking admits only passing worlds.
        family_ids: Selected IDs in the specified analysis. Empty selects all.
        gateway: Non-secret deployment settings for compilation and optional replay.
        max_usd: Optional hard limit including any previous attempts.
        index_transitions: Build the local transition index by default. Disabling
            creation leaves existing files and the simulator identity unchanged.
    """

    simulator_model: ArtifactId = DEFAULT_CHAT_MODEL
    compiler_model: ArtifactId | None = DEFAULT_CHAT_MODEL
    compiler_reasoning_effort: ReasoningEffort | None = Field(
        default_factory=lambda data: (
            "low" if data.get("compiler_model") == DEFAULT_CHAT_MODEL else None
        )
    )
    seed: int = Field(default=0, ge=0, strict=True)
    review_mode: ReviewMode = "disabled"
    family_ids: tuple[ArtifactId, ...] = ()
    gateway: GatewaySettings = Field(default_factory=GatewaySettings)
    max_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    index_transitions: bool = Field(default=True, strict=True)

    @field_validator("simulator_model", "compiler_model")
    @classmethod
    def _validate_model(cls, value: str | None) -> str | None:
        """Keep credentials out of model selections and private artifacts."""
        if value is not None:
            assert_text_secret_free(value)
        return value

    @field_validator("compiler_reasoning_effort")
    @classmethod
    def _require_compiler(
        cls, value: ReasoningEffort | None, info: ValidationInfo
    ) -> ReasoningEffort | None:
        """Avoid ignoring a requested reasoning level during local-only construction."""
        if value is not None and info.data.get("compiler_model") is None:
            raise ValueError("Enable the compiler before setting its reasoning effort.")
        return value

    @field_validator("family_ids")
    @classmethod
    def _unique(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Do not accidentally double-count requests or spend."""
        if len(value) != len(set(value)):
            raise ValueError("Select unique approved family IDs.")
        return value


class FamilyRef(ContractModel):
    """One approved membership and its exact analysis revision.

    Attributes:
        family_id: Stable opaque membership identity.
        revision: Content digest of the approved family.
    """

    family_id: ArtifactId
    revision: Sha256


class GroundBinding(ContractModel):
    """Effective immutable inputs, without connection or account details.

    Attributes:
        families: Exact selection in approval order.
        simulator_model: Selected chat alias.
        model_revision: Alias revision when a deployment was bound.
        seed: Reproducible simulator sampling seed.
        review_mode: Review admission policy.
        gateway_sha256: Gateway configuration identity when paid work is enabled.
        compiler: Exact optional chat deployment that drafts and revises each world.
    """

    families: tuple[FamilyRef, ...] = Field(min_length=1)
    simulator_model: ArtifactId
    model_revision: str | None
    seed: int = Field(ge=0)
    review_mode: ReviewMode
    gateway_sha256: Sha256 | None
    compiler: CompilerPin | None = Field(default=None, exclude_if=lambda v: v is None)


class EnvironmentRef(ContractModel):
    """Identify an exact reusable simulator definition.

    Attributes:
        environment_id: Stable identity for the same logical family.
        revision: Exact effective behavior including source evidence.
        family_ref: Approved family and revision supporting the simulator.
    """

    environment_id: ArtifactId
    revision: Sha256
    family_ref: FamilyRef

    @property
    def family_id(self) -> str:
        """Return the source family identifier."""
        return self.family_ref.family_id


class Simulator(ContractModel):
    """Frozen private instructions for each isolated LLM attempt.

    Attributes:
        model: Experiential chat model.
        model_revision: Exact alias pin when available.
        seed: Fixed generation seed.
        temperature: Zero for deterministic sampling.
        system_prompt: Shared private rules for applying operation-specific evidence.
    """

    model: ArtifactId
    model_revision: str | None
    seed: int = Field(ge=0)
    temperature: Literal[0] = 0
    system_prompt: str = Field(min_length=1, repr=False)


class EvidenceRef(ContractModel):
    """Address one observation through the verified analysis reader.

    Attributes:
        request_id: Member containing the observed decision.
        group_id: Leakage group that supplied the observation.
        call_id: Exact model invocation within the member.
        action_id: Tool attempt, including repeated calls with the same arguments.
    """

    request_id: ArtifactId
    group_id: ArtifactId
    call_id: ArtifactId
    action_id: ArtifactId


class ResponseShape(ContractModel):
    """A bounded description of a result without customer values.

    Attributes:
        kind: Decoded container or scalar type.
        fields: Representative nested paths with value types, in stable order.
        truncated: Whether fields or text exceeded the inspection limit.
        error: General failure category when recognizable without storing raw messages.
    """

    kind: str
    fields: tuple[str, ...]
    truncated: bool
    error: str | None = None


def _placeholder(kind: str) -> JsonValue:
    """Represent an observed type without carrying the original value into a task."""
    if kind == "object":
        return {}
    if kind == "array":
        return []
    return None if kind == "null" else f"<{kind}>"


class OutcomePattern(ContractModel):
    """One observed response variant for an operation.

    Attributes:
        failed: Failure explicitly marked by the recorder.
        shape: Structural template for this class of result.
        count: Number of observed responses matching this template.
        example: One concrete supporting transition for private inspection.
    """

    failed: bool
    shape: ResponseShape
    count: int = Field(gt=0)
    example: EvidenceRef

    def template(self) -> JsonObject:
        """Expand the parent-first field paths into an example with typed placeholders."""
        root = _placeholder(self.shape.kind)
        nodes: dict[str, JsonValue] = {"": root}
        for field in self.shape.fields:
            path, kind = field.rsplit(":", 1)
            value = _placeholder(kind)
            if path.endswith("[]"):
                parent = nodes[path[:-2]]
                if isinstance(parent, list):
                    parent.append(value)
            else:
                prefix, _, name = path.rpartition(".")
                parent = nodes[prefix]
                if isinstance(parent, dict):
                    parent[name] = value
            nodes[path] = value
        return {
            "failed": self.failed,
            "result": root,
            "count": self.count,
            "error": self.shape.error,
            "partial": self.shape.truncated,
        }


class ValueLink(ContractModel):
    """An observed reuse of a returned identifier in a later action.

    Attributes:
        producer: Operation that returned the value.
        output_field: Field path in the earlier result.
        input_field: Field path in the later arguments.
        groups: Independent groups witnessing the link.
    """

    producer: ArtifactId
    output_field: str
    input_field: str
    groups: int = Field(ge=2)


class OperationSpec(ContractModel):
    """Private behavioral evidence for structurally compatible declarations.

    Attributes:
        operation_id: Stable local operation identity.
        capability_id: Analysis cluster suggesting the operation's aliases.
        names: Public aliases represented by the operation.
        declarations: Digests of the complete original normalized tool definitions.
        successes: Paired results without a recorded failure.
        failures: Explicitly failed results.
        missing: Attempts without a paired observation.
        groups: Independent construction groups with paired evidence.
        patterns: Bounded common success and failure shapes with provenance.
        profiles: Response variants for recurring argument forms, by profile digest.
        links: Repeated, directional cross-call identifier reuse.
        echoes: Same-named arguments consistently repeated in successful results.
    """

    operation_id: ArtifactId
    capability_id: ArtifactId
    names: tuple[str, ...] = Field(min_length=1)
    declarations: tuple[Sha256, ...] = Field(min_length=1)
    successes: int = Field(ge=0)
    failures: int = Field(ge=0)
    missing: int = Field(ge=0)
    groups: int = Field(ge=0)
    patterns: tuple[OutcomePattern, ...]
    profiles: dict[Sha256, OutcomePattern] = Field(repr=False)
    links: tuple[ValueLink, ...]
    echoes: tuple[str, ...]

    @property
    def status(self) -> Literal["observed", "failure_only", "unobserved"]:
        """Distinguish a witnessed failure from positive support for normal behavior."""
        if self.successes:
            return "observed"
        return "failure_only" if self.failures else "unobserved"

    def guide(self, visible: Mapping[str, str | list[str]]) -> JsonObject:
        """Expose response structure and the granted names of linked operations."""

        def granted(producer: str) -> list[str]:
            """Expand a named producer or its distinct visible aliases in stable order."""
            names = visible.get(producer, [])
            return [names] if isinstance(names, str) else sorted(set(names))

        return {
            "evidence": self.status,
            "independent_groups": self.groups,
            "observed_successes": self.successes,
            "observed_failures": self.failures,
            "echoed_arguments": list(self.echoes),
            "profiles": {key: p.template() for key, p in self.profiles.items()},
            "responses": [p.template() for p in self.patterns],
            "observed_value_reuse": [
                {
                    "from_tool": name,
                    "result": link.output_field,
                    "argument": link.input_field,
                    "groups": link.groups,
                }
                for link in self.links
                for name in granted(link.producer)
            ],
        }


class Coverage(ContractModel):
    """Local evidence inventory, separate from optional simulator evaluation.

    Attributes:
        operations: Total distinct operations, including those never called.
        observed: Operations with at least one successful observation.
        failure_only: Operations whose only paired observations were failures.
        unobserved: Operations with no paired observations.
        successes: Number of successful pairs.
        failures: Number of failed pairs.
        missing: Unpaired attempts of visible tools.
        unbound: Actions without a matching declaration at their cutoff.
        links: Number of supported cross-call dependencies.
        held_out_groups: Independent leakage groups excluded from construction.
    """

    operations: int
    observed: int
    failure_only: int
    unobserved: int
    successes: int
    failures: int
    missing: int
    unbound: int
    links: int
    held_out_groups: int


class Initialization(ContractModel):
    """Inputs used to instantiate each task against the shared world.

    Attributes:
        required_inputs: Per-attempt starting facts and objective.
        optional_inputs: Additional restrictions within the world's scope.
        reset: Each attempt begins with an isolated, fresh conversation.
    """

    required_inputs: tuple[str, ...] = ("initial_state", "goal")
    optional_inputs: tuple[str, ...] = ("policy", "permissions")
    reset: Literal["isolated"] = "isolated"


class GroundedEnvironment(ContractModel):
    """A world a trusted caller can bind to multiple independent tasks.

    Attributes:
        ref: Content-bound identity of the world.
        simulator: Executable LLM context.
        tools: Default public declarations with unambiguous names for authored cases.
        description: Shared behavior for this family.
        state: Compiled component names or locally identified paths and fields.
        initialization: Contract for binding a specific task.
        operations: Per-operation evidence and exact request bindings.
        coverage: Counts derived before optional model review.
        runtime_requirements: Capabilities the execution host must provide.
    """

    ref: EnvironmentRef
    simulator: Simulator
    tools: tuple[JsonObject, ...] = Field(repr=False)
    description: str
    state: tuple[str, ...]
    initialization: Initialization
    operations: tuple[OperationSpec, ...] = Field(repr=False)
    coverage: Coverage
    runtime_requirements: tuple[str, ...]

    def operations_for(self, tools: tuple[JsonObject, ...]) -> dict[str, OperationSpec]:
        """Resolve only the exact functions granted at the task cutoff."""
        index = {key: op for op in self.operations for key in op.declarations}
        selected: dict[str, OperationSpec] = {}
        for tool in tools:
            op = index.get(sha256_json(tool))
            fn = tool.get("function")
            name = fn.get("name") if isinstance(fn, dict) else None
            if op is None or not isinstance(name, str) or name not in op.names or name in selected:
                raise ValueError(
                    "Unbound tool declaration. Check the original request and grounding."
                )
            selected[name] = op
        return selected

    def guides_for(self, tools: tuple[JsonObject, ...]) -> dict[str, JsonObject]:
        """Limit each private task index to the operations granted to this actor."""
        selected = self.operations_for(tools)
        visible: dict[str, list[str]] = {}
        for name, op in selected.items():
            visible.setdefault(op.operation_id, []).append(name)
        return {name: op.guide(visible) for name, op in selected.items()}


class SamplingEvidence(ContractModel):
    """Resolved, supported members with exact feature and error vocabularies.

    Attributes:
        environment_ref: Simulator this evidence supports.
        requests: Permitted histories, actions, lineage and incident evidence.
        capabilities: Ordered binary feature vocabulary.
    """

    environment_ref: EnvironmentRef
    requests: tuple[RequestEvidence, ...] = Field(min_length=1, repr=False)
    capabilities: tuple[Capability, ...] = Field(repr=False)


class MemberSupport(ContractModel):
    """Support disposition independent of family-level review.

    Attributes:
        request_id: Exact request in the approved family.
        status: Whether the request can seed a task.
        reason: Content-free explanation.
    """

    request_id: ArtifactId
    status: Literal["supported", "unsupported", "uncertain"]
    reason: str


class Probe(ContractModel):
    """One recorded action and expected observable result.

    Attributes:
        request_id: Contributing family member.
        unit_id: Supporting tool action.
        group_id: Held-out leakage group.
        operation_id: Exact operation under review.
        action: Observed actor input or action.
        expected: Private structural and failure checks, never dispatched.
    """

    request_id: ArtifactId
    unit_id: ArtifactId
    group_id: ArtifactId
    operation_id: ArtifactId
    action: JsonObject = Field(repr=False)
    expected: JsonObject = Field(repr=False)


class ReviewObservation(ContractModel):
    """One simulated response to a held-out action.

    Attributes:
        failed: Whether the simulated call was rejected or failed.
        result: Returned structured value or plain text.
    """

    failed: bool = Field(strict=True)
    result: JsonValue = Field(repr=False)


class Replay(ContractModel):
    """One pass over held-out actions in submission order.

    Attributes:
        observations: Results for every probe across the pass.
    """

    observations: tuple[ReviewObservation, ...] = Field(repr=False)


class ReplayFailure(ContractModel):
    """A settled review batch without usable observations.

    Attributes:
        failure: Content-free cause of the failed review.
        count: Number of held-out probes in this batch.
    """

    failure: Literal["completion_limit", "invalid_response", "response_rejected"]
    count: int = Field(ge=1, le=6, strict=True)


class FidelityReview(ContractModel):
    """Private diagnostics, including the difference between skipped and passed.

    Attributes:
        status: Final review decision or explicit reason no review was attempted.
        reason: Content-free finding for the operator.
        candidate: Candidate under review, absent only when no world was constructed.
        probes: Scoped recorded examples compared with the simulation.
        replays: Interleaved pairs of bounded independent gateway responses.
        uncovered: Operation IDs lacking independent review evidence.
        revision: Digest binding these findings and reviewer context.
    """

    status: ReviewStatus
    reason: str
    candidate: EnvironmentRef | None
    probes: tuple[Probe, ...] = Field(repr=False)
    replays: tuple[Replay | ReplayFailure, ...] = Field(repr=False)
    uncovered: tuple[str, ...]
    revision: Sha256


class FamilyOutcome(ContractModel):
    """One terminal disposition, preserving unsupported requests and all warnings.

    Attributes:
        family_ref: Family inspected by this operation.
        status: Whether the candidate can be selected by sampling.
        reason: Concise diagnostic or acceptance basis.
        member_support: Exactly one decision per upstream member.
        coverage: Evidence summary, including excluded families.
        review_mode: Admission policy used by this operation.
        review: Exact fidelity diagnostics.
        environment: Usable definition, absent on exclusion.
        compilation: Structured simulator context, also available for excluded candidates.
    """

    family_ref: FamilyRef
    status: Literal["usable", "excluded"]
    reason: str
    member_support: tuple[MemberSupport, ...]
    coverage: Coverage
    review_mode: ReviewMode
    review: FidelityReview
    environment: GroundedEnvironment | None = Field(repr=False)
    compilation: Compilation | None = Field(
        default=None, repr=False, exclude_if=lambda v: v is None
    )

    @property
    def review_status(self) -> ReviewStatus:
        """Return the final fidelity status independently of admission."""
        return self.review.status


class GroundReport(ContractModel):
    """Content-free aggregate coverage and cost for the attempted set.

    Attributes:
        families: Number of selected families.
        usable: Published worlds.
        excluded: Deliberately excluded families.
        requests: Total approved member records before filtering.
        supported: Members supported by their candidate.
        unsupported: Members incompatible with the candidate.
        uncertain: Members with insufficient evidence.
        review_mode: Applied review policy.
        reviews: Review status by family.
        coverage: Evidence counts by selected family.
        spent_usd: Settled charges in the operation ledger.
        family_spend_usd: Compilation and replay charges paid by this operation per family.
        other_spend_usd: Charges for earlier unsuccessful attempts, such as malformed replies.
        reused_calls: Compilation passes and probe responses reused from other operations.
    """

    families: int
    usable: int
    excluded: int
    requests: int
    supported: int
    unsupported: int
    uncertain: int
    review_mode: ReviewMode
    reviews: dict[str, ReviewStatus]
    coverage: dict[ArtifactId, Coverage]
    spent_usd: float = Field(ge=0, allow_inf_nan=False)
    family_spend_usd: dict[ArtifactId, float]
    other_spend_usd: float = Field(ge=0, allow_inf_nan=False)
    reused_calls: int = Field(ge=0)


class EnvironmentSet(ArtifactEnvelope):
    """Grounding payload for a verified analysis, with all dispositions.

    Attributes:
        schema_version: Closed format revision.
        set_ref: Content identity over bindings and family results.
        binding: Frozen semantic settings and family scope.
        outcomes: All selected outcomes in approval order.
        report: Coverage and accounting.
    """

    schema_version: Literal[2] = 2
    set_ref: ArtifactInput
    binding: GroundBinding
    outcomes: tuple[FamilyOutcome, ...] = Field(min_length=1, repr=False)
    report: GroundReport


class Transition(ContractModel):
    """A private recorded action and its observation at one precise input cutoff.

    Attributes:
        family_id: Analyze family membership, even when the world was excluded.
        request_id: Logical request identity.
        conversation_id: Conversation identity, which can span multiple families.
        request_ordinal: One-based user turn within the source recording.
        leakage_group_id: Shared group for related histories.
        support: Whether the history could seed a Ground task.
        held_out: True when this group was reserved for the family's replay review.
        initial_state_id: Input at the initiating user request.
        trace_ref: Source recording of the model invocation.
        call_id: Invocation that emitted this action.
        call_index: Zero-based invocation position within the request.
        state_id: Actual input before this invocation, shared by sibling actions.
        action_index: Zero-based position in the invocation, without implying causality.
        operation_id: Bound Ground operation, absent for unbound or unsupported actions.
        action: Exact sanitized arguments, response, pairing identities and failure flag.
    """

    family_id: ArtifactId
    request_id: ArtifactId
    conversation_id: ArtifactId
    request_ordinal: int
    leakage_group_id: ArtifactId
    support: Literal["supported", "unsupported", "uncertain"]
    held_out: bool
    initial_state_id: ArtifactId
    trace_ref: ArtifactId
    call_id: ArtifactId
    call_index: int
    state_id: ArtifactId
    action_index: int
    operation_id: ArtifactId | None
    action: RecordedAction = Field(repr=False)


class TransitionReader(Protocol):
    """Query a private index attached to a verified Ground checkpoint."""

    @property
    def path(self) -> Path:
        """Return the database path for local read-only inspection."""
        ...

    @property
    def checkpoint(self) -> ArtifactInput:
        """Return the exact grounding identity."""
        ...

    def find(
        self,
        *,
        family_id: str | None = None,
        request_id: str | None = None,
        conversation_id: str | None = None,
        tool_name: str | None = None,
        operation_id: str | None = None,
    ) -> Iterator[Transition]:
        """Stream the intersection of filters, including unsupported and held-out evidence."""
        ...

    def state(self, state_id: str) -> RecordedInput:
        """Read the sanitized input at this cutoff or raise ValueError for an unknown ID."""
        ...


class Grounding(Protocol):
    """Access private evidence through an exact verified grounding snapshot."""

    @property
    def checkpoint(self) -> ArtifactInput:
        """Return the ground stage checkpoint."""
        ...

    @property
    def set_ref(self) -> ArtifactInput:
        """Return the content identity of this environment set."""
        ...

    @property
    def outcomes(self) -> tuple[FamilyOutcome, ...]:
        """Return final dispositions in the original selection order."""
        ...

    @property
    def report(self) -> GroundReport:
        """Return the operation coverage and spend report."""
        ...

    @property
    def usable_environments(self) -> tuple[EnvironmentRef, ...]:
        """Return only environments eligible for sampling."""
        ...

    def environment(self, ref: EnvironmentRef) -> GroundedEnvironment:
        """Resolve a usable definition or raise ValueError for a stale reference."""
        ...

    def transition_index(self) -> TransitionReader | None:
        """Open the existing index, returning None if absent and raising on digest mismatch."""
        ...

    def sampling_evidence(self, ref: EnvironmentRef) -> SamplingEvidence:
        """Resolve the supported members of exactly this environment."""
        ...

    def review(self, family_ref: FamilyRef) -> FidelityReview:
        """Resolve private review findings, including deliberate exclusions."""
        ...


class FamilyPreview(ContractModel):
    """Credential-free work estimate for one family.

    Attributes:
        family_ref: Pinned approved membership.
        requests: Full number of members.
        supported: Members available to contribute to the simulation.
        examples: Number of retained outcome templates.
        coverage: Local evidence availability by operation.
        probes: Number of held-out review cases.
        calls: Planned new compilation and replay calls before any repairs.
        compiler_calls: Subset of calls for missing world model passes.
        bound_usd: New maximum charge before the operation ceiling.
        expected_usd: Projected new spend for uncached compilation and replay requests.
    """

    family_ref: FamilyRef
    requests: int
    supported: int
    examples: int
    coverage: Coverage
    probes: int
    calls: int
    compiler_calls: int = 0
    bound_usd: float = Field(ge=0, allow_inf_nan=False)
    expected_usd: float = Field(ge=0, allow_inf_nan=False)


class GroundPreview(ContractModel):
    """Deterministic authorization bound to the exact operation.

    Attributes:
        upstream: Analysis checkpoint reference.
        output_id: Planned immutable result identity.
        selection: Per-family costs and scope.
        families: Selected family count.
        requests: Total member count.
        review_mode: Policy used for this invocation.
        compiler_model: Optional family world model compiler alias.
        compiler_reasoning_effort: Requested compiler reasoning or the deployment default.
        compiler_completion_tokens: Maximum tokens per completion, including reasoning.
        index_transitions: Whether to build a missing private transition index.
        blockers: Known reasons the selection cannot produce a checkpoint.
        checkpoint: Exact completed result if available.
        estimated_cost_usd: Additional maximum cost.
        accounted_usd: Previous operation charges.
        ceiling_usd: Total operation allowance including previous work.
    """

    upstream: ArtifactInput
    output_id: ArtifactId
    selection: tuple[FamilyPreview, ...]
    families: int
    requests: int
    review_mode: ReviewMode
    compiler_model: ArtifactId | None = None
    compiler_reasoning_effort: ReasoningEffort | None = None
    compiler_completion_tokens: int = Field(default=0, ge=0)
    index_transitions: bool = True
    blockers: tuple[str, ...] = ()
    checkpoint: ArtifactInput | None
    estimated_cost_usd: float
    accounted_usd: float
    ceiling_usd: float

    @property
    def expected_cost_usd(self) -> float:
        """Forecast remaining compilation and replay charges before the operation cap."""
        return math.fsum(item.expected_usd for item in self.selection)

    @property
    def upper_bound_usd(self) -> float:
        """Return maximum new charges before applying the operation cap."""
        return math.fsum(item.bound_usd for item in self.selection)


class GroundPlan(StagePlan):
    """Stage preview retaining the concrete ground authorization.

    Attributes:
        stage: Always ground.
        preview: Frozen scope, identity and cost.
    """

    stage: Literal[BuildStage.GROUND] = BuildStage.GROUND
    preview: GroundPreview

    @property
    def planned_output_id(self) -> str:
        """Return the exact result identity selected during planning."""
        return self.preview.output_id
