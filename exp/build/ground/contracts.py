"""Typed configuration, private world definitions and public grounding reader."""

from __future__ import annotations

import math
from typing import Literal, Protocol

from pydantic import Field, JsonValue, field_validator

from exp.build.analyze.contracts import (
    QuestionBank as QuestionBank,
)
from exp.build.analyze.contracts import (
    RequestEvidence as RequestEvidence,
)
from exp.build.analyze.contracts import (
    ScoredQuestion as ScoredQuestion,
)
from exp.build.base.contracts import DEFAULT_CHAT_MODEL, BuildStage, StagePlan
from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactId,
    ArtifactInput,
    ContractModel,
    JsonObject,
    Sha256,
    assert_text_secret_free,
)
from exp.runtime.models.gateway import GatewaySettings

type ReviewMode = Literal["disabled", "advisory", "blocking"]
type ReviewStatus = Literal["skipped", "not_applicable", "pass", "fail", "inconclusive"]


class GroundInput(ContractModel):
    """Request private simulator definitions for approved families.

    Attributes:
        simulator_model: Build chat alias for simulation, replay review and grading.
        seed: Fixed simulator and reviewer seed. Defaults to zero.
        review_mode: Skip paid probes by default. Advisory keeps flagged
            worlds available. Blocking admits only passing worlds.
        family_ids: Selected IDs in the specified analysis. Empty selects all.
        gateway: Non-secret deployment settings for the optional replay probes.
        max_usd: Optional hard limit including any previous attempts.
    """

    simulator_model: ArtifactId = DEFAULT_CHAT_MODEL
    seed: int = Field(default=0, ge=0, strict=True)
    review_mode: ReviewMode = "disabled"
    family_ids: tuple[ArtifactId, ...] = ()
    gateway: GatewaySettings = Field(default_factory=GatewaySettings)
    max_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @field_validator("simulator_model")
    @classmethod
    def _validate_model(cls, value: str) -> str:
        """Keep credentials out of model selections and private artifacts."""
        assert_text_secret_free(value)
        return value

    @field_validator("family_ids")
    @classmethod
    def _unique(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        """Do not accidentally double-count requests or spend."""
        if len(value) != len(set(value)):
            raise ValueError("Select unique approved family IDs.")
        return value


class FamilyRef(ContractModel):
    """One approved membership and its exact reviewed evidence revision.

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
        gateway_sha256: Gateway configuration identity when probes are enabled.
    """

    families: tuple[FamilyRef, ...] = Field(min_length=1)
    simulator_model: ArtifactId
    model_revision: str | None
    seed: int = Field(ge=0)
    review_mode: ReviewMode
    gateway_sha256: Sha256 | None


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
        system_prompt: Effective private simulator context with grounded examples.
    """

    model: ArtifactId
    model_revision: str | None
    seed: int = Field(ge=0)
    temperature: Literal[0] = 0
    system_prompt: str = Field(min_length=1, repr=False)


class GroundingResource(ContractModel):
    """Versioned, private material usable by a compatible simulation runtime.

    Attributes:
        resource_id: Opaque identity of this resource.
        kind: Extensible kind of guidance or evidence.
        version: Format revision for its consumer.
        digest: Exact content digest.
        content: Private payload consumed by the simulator.
        request_ids: Contributing member requests.
        permitted_uses: Authorized uses of the payload.
        capabilities: Required runtime features.
    """

    resource_id: ArtifactId
    kind: str
    version: int = Field(ge=1)
    digest: Sha256
    content: JsonObject = Field(repr=False)
    request_ids: tuple[ArtifactId, ...]
    permitted_uses: tuple[str, ...]
    capabilities: tuple[str, ...]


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
        tools: Available OpenAI function schemas, possibly empty.
        description: Shared behavior inferred during family review.
        state: Domains of state needed to simulate the family.
        initialization: Contract for binding a specific task.
        grounding_resources: Source-scoped, immutable private evidence.
        runtime_requirements: Capabilities the execution host must provide.
    """

    ref: EnvironmentRef
    simulator: Simulator
    tools: tuple[JsonObject, ...] = Field(repr=False)
    description: str
    state: tuple[str, ...]
    initialization: Initialization
    grounding_resources: tuple[GroundingResource, ...] = Field(repr=False)
    runtime_requirements: tuple[str, ...]


class SamplingEvidence(ContractModel):
    """Resolved, supported members with exact feature and error vocabularies.

    Attributes:
        environment_ref: Simulator this evidence supports.
        requests: Permitted histories, tool actions, lineage and scored questions.
        environment_bank: Ordered capability and state vocabulary.
        shared_error_bank: Corpus-wide actor mistake questions.
        family_error_bank: Actor mistake questions for this family alone.
    """

    environment_ref: EnvironmentRef
    requests: tuple[RequestEvidence, ...] = Field(min_length=1, repr=False)
    environment_bank: QuestionBank = Field(repr=False)
    shared_error_bank: QuestionBank = Field(repr=False)
    family_error_bank: QuestionBank = Field(repr=False)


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
        unit_id: Supporting invocation or tool action.
        action: Observed actor input or action.
        expected: Actual observation associated with that action.
    """

    request_id: ArtifactId
    unit_id: ArtifactId
    action: JsonObject = Field(repr=False)
    expected: JsonValue = Field(repr=False)


class Replay(ContractModel):
    """One clean-context replay of a bounded sequence of grounding probes.

    Attributes:
        observations: Results in the exact order of the probes.
        effects: Descriptions of the inferred state effects, in the same order.
    """

    observations: tuple[JsonValue, ...] = Field(repr=False)
    effects: tuple[JsonValue, ...] = Field(repr=False)


class FidelityReview(ContractModel):
    """Private diagnostics, including the difference between skipped and passed.

    Attributes:
        status: Final review decision or explicit reason no review was attempted.
        reason: Content-free finding for the operator.
        candidate: Candidate under review, absent only when no world was constructed.
        probes: Scoped recorded examples compared with the simulation.
        replays: Independent calls used to measure repeatability.
        uncovered: Tool capabilities without a recorded comparison.
        revision: Digest binding these findings and reviewer context.
    """

    status: ReviewStatus
    reason: str
    candidate: EnvironmentRef | None
    probes: tuple[Probe, ...] = Field(repr=False)
    replays: tuple[Replay, ...] = Field(repr=False)
    uncovered: tuple[str, ...]
    revision: Sha256


class FamilyOutcome(ContractModel):
    """One terminal disposition, preserving unsupported requests and all warnings.

    Attributes:
        family_ref: Family inspected by this operation.
        status: Whether the candidate can be selected by sampling.
        reason: Concise diagnostic or acceptance basis.
        member_support: Exactly one decision per upstream member.
        review_mode: Admission policy used by this operation.
        review: Exact fidelity diagnostics.
        environment: Usable definition, absent on exclusion.
    """

    family_ref: FamilyRef
    status: Literal["usable", "excluded"]
    reason: str
    member_support: tuple[MemberSupport, ...]
    review_mode: ReviewMode
    review: FidelityReview
    environment: GroundedEnvironment | None = Field(repr=False)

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
        spent_usd: Settled charges in the operation ledger.
        family_spend_usd: Successful probe charges paid by this operation per family.
        other_spend_usd: Charges for earlier unsuccessful attempts, such as malformed replies.
        reused_calls: Probe responses reused from completed work.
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

    schema_version: Literal[1] = 1
    set_ref: ArtifactInput
    binding: GroundBinding
    outcomes: tuple[FamilyOutcome, ...] = Field(min_length=1, repr=False)
    report: GroundReport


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
        examples: Number of recorded observations in the fixed context.
        calls: New probe dispatches expected.
        bound_usd: New maximum charge before the operation ceiling.
        expected_usd: Projected new spend for the uncached replay prompts and replies.
    """

    family_ref: FamilyRef
    requests: int
    supported: int
    examples: int
    calls: int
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
    checkpoint: ArtifactInput | None
    estimated_cost_usd: float
    accounted_usd: float
    ceiling_usd: float

    @property
    def expected_cost_usd(self) -> float:
        """Forecast the remaining replay spend independently of the operation cap."""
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
