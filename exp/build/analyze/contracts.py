"""Typed inputs, cost previews and verified results of environment analysis."""

from __future__ import annotations

import math
from typing import Literal, Protocol, Self

from pydantic import Field, JsonValue, model_validator

from exp.build.analyze.base import Level
from exp.build.analyze.families.contracts import (
    ClusteringConfig,
    ClusteringResult,
    EnvironmentFamily,
    FamilyReview,
    ReviewConfig,
)
from exp.build.analyze.tagging.contracts import (
    Probability,
    Question,
    QuestionBank,
    TaggingConfig,
    TaggingResult,
)
from exp.build.base.contracts import DEFAULT_CHAT_MODEL, BuildStage, StagePlan
from exp.build.prepare.evidence_records import CallStatus
from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactId,
    ArtifactInput,
    ContractModel,
    JsonObject,
    Sha256,
    sha256_json,
    stable_id,
)
from exp.runtime.models.gateway import GatewayModel, GatewaySettings

type RerunFrom = Literal["discovery", "tagging", "clustering", "review", "errors"]


type Disposition = Literal[
    "assigned",
    "missing_tools",
    "empty_tools",
    "invalid_tools",
    "conflicting_tools",
    "too_few_groups",
    "too_few_observations",
    "insufficient_state",
]


class AnalysisPolicy(ContractModel):
    """Settings for a reusable, model-independent analysis.

    Attributes:
        tagging: Discovery, question bank, pilot and scoring settings.
        clustering: Independently enabled clustering methods. Family review needs request rows.
        review: Proposal sample size and upper limit on memberships per call.
    """

    tagging: TaggingConfig = Field(default_factory=TaggingConfig)
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)
    review: ReviewConfig = Field(default_factory=ReviewConfig)


class AnalyzeInput(AnalysisPolicy):
    """An invocation with explicit aliases and optional controls for additional work.

    Attributes:
        gateway: Trusted gateway endpoint and pinned capabilities and prices.
        decision_model: Alias answering probability questions, default clef.
        llm_model: Alias for authoring, deduplication and review. Uses the build chat default.
        roles: Overrides by role, for example discovery.author or review.
        max_usd: Optional cumulative hard limit for this operation, including resumes.
        rerun_from: Intentionally recompute this step and its dependents.
    """

    gateway: GatewaySettings = Field(default_factory=GatewaySettings)
    decision_model: ArtifactId = "clef"
    llm_model: ArtifactId = DEFAULT_CHAT_MODEL
    roles: dict[str, ArtifactId] = Field(default_factory=dict)
    max_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    rerun_from: RerunFrom | None = None

    @property
    def policy(self) -> AnalysisPolicy:
        """Return semantic settings with connection and operation controls removed."""
        return AnalysisPolicy(tagging=self.tagging, clustering=self.clustering, review=self.review)


class ModelPin(ContractModel):
    """One resolved role's nonsecret gateway identity.

    Attributes:
        alias: Gateway alias receiving the request.
        model: Pinned revision, kind, prices and capacity.
    """

    alias: ArtifactId
    model: GatewayModel


class AnalysisBinding(ContractModel):
    """Exact reusable inputs with no runtime credential references.

    Attributes:
        upstream: Verified preparation checkpoint.
        producer: Installed execution revision of the analysis implementation.
        policy: All question, clustering and review settings.
        gateway_sha256: Connection and deployment digest.
        models: Resolved alias pins by analysis role.
    """

    upstream: ArtifactInput
    producer: str
    policy: AnalysisPolicy
    gateway_sha256: Sha256
    models: dict[str, ModelPin]

    @property
    def identity(self) -> str:
        """Bind the checkpoint, evidence settings and every model affecting execution."""
        return sha256_json(self)


class RoleEstimate(ContractModel):
    """Bounded model work for one stage role, including repair allowance.

    Attributes:
        role: Model role in the analysis.
        alias: Selected gateway alias.
        calls: Conservative count of logical calls, including conditional work.
        max_usd: Upper bound on new spend including possible repairs.
        expected_calls: Projected remaining logical calls under the planning assumptions.
        expected_usd: Projected remaining cost before applying the spending cap.
    """

    role: str
    alias: ArtifactId
    calls: int = Field(ge=0)
    max_usd: float = Field(ge=0, allow_inf_nan=False)
    expected_calls: int = Field(ge=0)
    expected_usd: float = Field(ge=0, allow_inf_nan=False)


class AnalyzePreview(ContractModel):
    """Credential-free estimate bound to one verified input and operation.

    Attributes:
        upstream: Exact preparation reference.
        binding_sha256: Resolved execution identity.
        requests: Total eligible logical requests in this corpus.
        groups: Leakage groups preserved in the analysis.
        estimates: Work by role before applying the hard ceiling.
        completed_calls: Previously verified call results in this operation.
        accounted_usd: Previous spend and retained reservations.
        ceiling_usd: Cumulative allowance including resumed work.
        operation_id: Active operation or the identity of a new invocation.
        baseline: Selected completed result for selective recomputation.
        checkpoint: Verified exact reuse if available.
        pending_output: Verified result awaiting publication of its completion marker.
        rerun_from: Explicit first step to repeat, otherwise ordinary reuse.
    """

    upstream: ArtifactInput
    binding_sha256: Sha256
    requests: int = Field(ge=1)
    groups: int = Field(ge=1)
    estimates: tuple[RoleEstimate, ...]
    completed_calls: int = Field(ge=0)
    accounted_usd: float = Field(ge=0, allow_inf_nan=False)
    ceiling_usd: float = Field(ge=0, allow_inf_nan=False)
    operation_id: ArtifactId
    baseline: ArtifactInput | None
    checkpoint: ArtifactInput | None
    pending_output: ArtifactInput | None
    rerun_from: RerunFrom | None

    @property
    def expected_cost_usd(self) -> float:
        """Forecast new spend for the remaining work, even if the cap is lower."""
        return math.fsum(item.expected_usd for item in self.estimates)

    @property
    def upper_bound_usd(self) -> float:
        """Return the conservative maximum for remaining work before the hard cap."""
        return math.fsum(item.max_usd for item in self.estimates)


class AnalyzePlan(StagePlan):
    """A preview with verified preparation, model pins and spend information.

    Attributes:
        stage: Always analysis.
        preview: Read-only evidence and authorization preview.
    """

    stage: Literal[BuildStage.ANALYZE] = BuildStage.ANALYZE
    preview: AnalyzePreview

    @property
    def planned_output_id(self) -> str:
        """Each operation can publish at most one immutable analysis artifact."""
        return stable_id("analyzed", self.preview.operation_id)


class AnalysisResult(ContractModel):
    """One whole-corpus clustering and the independent error evidence.

    Attributes:
        environment: Complete environment feature vectors and selection evidence.
        clusters: Cluster memberships and fit statistics per enabled level.
        review: Proposed descriptions and reconciled family memberships.
        shared: Actor-error matrix across the corpus.
        additions: Scoped actor-error results by approved family.
    """

    environment: TaggingResult
    clusters: dict[Level, ClusteringResult]
    review: FamilyReview
    shared: TaggingResult
    additions: dict[ArtifactId, TaggingResult]

    @model_validator(mode="after")
    def _scopes(self) -> Self:
        """Only publish scored, reviewed families with applicable error questions."""
        if (
            self.environment.purpose != "environment"
            or self.environment.family_id is not None
            or not self.environment.active_count
            or self.shared.purpose != "error"
            or self.shared.family_id is not None
            or "request" not in self.clusters
        ):
            raise ValueError("Incomplete environment analysis. Check banks and request clustering.")
        if set(self.additions) != {f.family_id for f in self.review.families}:
            raise ValueError("Missing family scores. Resume family error analysis.")
        for key, result in self.additions.items():
            if result.purpose != "error" or result.family_id != key:
                raise ValueError("Family error scores are misbound. Repeat error tagging.")
            if not self.shared.active_count and not result.active_count:
                raise ValueError(
                    f"No usable error questions for {key}. Supply a bank or revise discovery."
                )
        return self


class AnalysisReport(ContractModel):
    """Content-free coverage and expense receipt for one completed operation.

    Attributes:
        operation_id: Immutable output operation.
        upstream: Exact input for the report.
        binding_sha256: Digest of producer, settings, models and upstream.
        rerun_from: Deliberate recomputation scope if any.
        baseline: Prior result used for selective recomputation.
        requests: Number of reviewed requests.
        conversations: Conversation identities in the input.
        groups: Number of preserved leakage groups.
        dimensions: Width of each combined request vector.
        clusters: Predicted request clusters before review.
        families: Final accepted family sizes indexed by opaque ID.
        family_revisions: Exact evidence digest of each accepted family.
        selection_reasons: Counts of retained and discarded questions by decision reason.
        assigned: Accepted membership count.
        rejected: Incompatible requests set aside.
        uncertain: Requests with insufficient evidence, set aside.
        shared_questions: Global error question count.
        family_questions: Additional questions by family.
        calls: Fresh logical calls per role.
        reused: Reused calls per role.
        spend_by_alias: Settled charges grouped by priced gateway alias.
        spent_usd: Recorded settled provider spend including repair calls.
        ceiling_usd: Original or resumed cumulative hard ceiling.
    """

    operation_id: ArtifactId
    upstream: ArtifactInput
    binding_sha256: Sha256
    rerun_from: RerunFrom | None
    baseline: ArtifactInput | None
    requests: int = Field(gt=0)
    conversations: int = Field(gt=0)
    groups: int = Field(gt=0)
    dimensions: int = Field(gt=0)
    clusters: int = Field(gt=0)
    families: dict[ArtifactId, int]
    family_revisions: dict[ArtifactId, Sha256]
    selection_reasons: dict[str, int]
    assigned: int = Field(gt=0)
    rejected: int = Field(ge=0)
    uncertain: int = Field(ge=0)
    shared_questions: int = Field(ge=0)
    family_questions: dict[ArtifactId, int]
    calls: dict[str, int]
    reused: dict[str, int]
    spend_by_alias: dict[str, float]
    spent_usd: float = Field(ge=0, allow_inf_nan=False)
    ceiling_usd: float = Field(ge=0, allow_inf_nan=False)


class AnalyzedCorpus(ArtifactEnvelope):
    """Durable handoff to grounding. Load through load_analyzed_corpus.

    Attributes:
        schema_version: Closed initial analysis schema.
        binding: Exact input, configuration and deployment identity.
        result: Complete evidence needed to inspect the clustering and memberships.
        report: Cost, reuse, selection and coverage summary.
    """

    schema_version: Literal[1] = 1
    binding: AnalysisBinding
    result: AnalysisResult = Field(repr=False)
    report: AnalysisReport

    @model_validator(mode="after")
    def _lineage(self) -> Self:
        """Reject detached or mismatched preparation and execution references."""
        if (
            self.inputs != (self.binding.upstream,)
            or self.report.upstream != self.binding.upstream
            or self.code_revision != self.binding.producer
            or self.report.binding_sha256 != self.binding.identity
            or self.source is not None
        ):
            raise ValueError(
                "Analysis provenance differs from the binding. Restore verified evidence."
            )
        return self


class TraceOrigin(ContractModel):
    """Provenance of one occurrence, without the recording's other requests.

    Attributes:
        trace_ref: Source-qualified occurrence identity.
        source_id: Declared export label.
        trace_id: Recording identity within that source.
        trace_sha256: Digest of the sanitized recording.
    """

    trace_ref: ArtifactId
    source_id: ArtifactId
    trace_id: str
    trace_sha256: Sha256


class RecordedInput(ContractModel):
    """Sanitized input visible at one specific request or model invocation.

    Attributes:
        input_id: Identity of the observed input before sanitization.
        messages: Complete available ordered history, empty when missing.
        tools: Available tool schemas, including unused tools.
        instructions: Separately supplied instructions, when recorded.
        context: Additional recorded request settings.
        redacted: Whether sanitization changed the input.
        truncated: Whether the source reported missing content.
        missing: Whether the message list was unavailable.
        exact: Whether preparation could preserve the original input exactly.
    """

    input_id: ArtifactId
    messages: tuple[JsonObject, ...] = Field(repr=False)
    tools: JsonValue = Field(repr=False)
    instructions: JsonValue = Field(repr=False)
    context: JsonObject = Field(repr=False)
    redacted: bool
    truncated: bool
    missing: bool
    exact: bool


class RecordedAction(ContractModel):
    """An observed tool invocation and any linked response.

    Attributes:
        action_id: Scoring identity for the invocation.
        observation_id: Response scoring identity, absent for a missing observation.
        span_id: Invocation span within the source recording.
        result_span_id: Paired response span when recorded.
        tool_call_id: Original tool call identity when supplied.
        name: Tool name from the recording.
        arguments: Recorded arguments, including malformed values.
        result: Recorded response. An observed null still has an observation ID.
        failed: Whether the source marked the tool response as failed.
    """

    action_id: ArtifactId
    observation_id: ArtifactId | None
    span_id: str
    result_span_id: str | None
    tool_call_id: str | None
    name: str
    arguments: JsonValue = Field(repr=False)
    result: JsonValue = Field(repr=False)
    failed: bool


class RecordedCall(ContractModel):
    """One model invocation, with its own input even after a context change.

    Attributes:
        call_id: Scoring identity of this model call.
        trace_ref: Origin of this invocation among the request's occurrences.
        span_ids: Ordered source spans for this call.
        model_id: Recorded model identity when supplied.
        input: Input at dispatch, including any history compaction.
        output: Recorded answer when observed.
        status: Outcome reported for this invocation.
        actions: Tool attempts in invocation order.
    """

    call_id: ArtifactId
    trace_ref: ArtifactId
    span_ids: tuple[str, ...]
    model_id: str | None
    input: RecordedInput
    output: JsonValue = Field(repr=False)
    status: CallStatus
    actions: tuple[RecordedAction, ...]


class ScoredQuestion(ContractModel):
    """One original prediction with the exact proposition and supporting unit.

    Attributes:
        question: Wording, level, purpose and family scope.
        probability: Estimated probability of a positive answer.
        unit_id: Conversation, request, call, action or observation scored.
        evidence_sha256: Digest of the possibly compacted model input for scoring.
    """

    question: Question
    probability: Probability
    unit_id: ArtifactId
    evidence_sha256: Sha256


class RequestEvidence(ContractModel):
    """One approved request with resolved observations and separate score scopes.

    Attributes:
        request_id: Logical member identity.
        conversation_id: Conversation sharing the initial context.
        ordinal: One-based position in the recording.
        leakage_group_id: Original group identity across the entire corpus.
        traces: All source occurrences supporting this member.
        input: History and settings through the initiating user message.
        calls: Only this request's invocations, in recorded order.
        status: Final observed outcome, including unanswered requests.
        replayable: Whether the recording supplies a complete plain-chat exchange.
        review_reason: Evidence supporting the final acceptance.
        environment: Feature scores with inherited conversation scores first.
        environment_vector: Exact ordered vector used for request clustering.
        shared_errors: Corpus-wide error predictions applicable to this member.
        family_errors: Additional predictions specific to the approved family.
    """

    request_id: ArtifactId
    conversation_id: ArtifactId
    ordinal: int
    leakage_group_id: ArtifactId
    traces: tuple[TraceOrigin, ...]
    input: RecordedInput
    calls: tuple[RecordedCall, ...]
    status: CallStatus | Literal["unanswered"]
    replayable: bool
    review_reason: str = Field(repr=False)
    environment: tuple[ScoredQuestion, ...] = Field(repr=False)
    environment_vector: tuple[Probability, ...] = Field(repr=False)
    shared_errors: tuple[ScoredQuestion, ...] = Field(repr=False)
    family_errors: tuple[ScoredQuestion, ...] = Field(repr=False)


class FamilyEvidence(ContractModel):
    """A private, resolved view of one approved family from an exact checkpoint.

    Attributes:
        checkpoint: Analysis checkpoint pin, including its manifest digest.
        family: Reviewed membership, revision and shared tools and state description.
        requests: Approved records in the exact order of the family's member IDs.
        environment_bank: Ordered vocabulary of environment features.
        shared_error_bank: Error vocabulary shared across the corpus.
        family_error_bank: Additional error questions scoped to this family.
    """

    checkpoint: ArtifactInput
    family: EnvironmentFamily = Field(repr=False)
    requests: tuple[RequestEvidence, ...] = Field(repr=False)
    environment_bank: QuestionBank = Field(repr=False)
    shared_error_bank: QuestionBank = Field(repr=False)
    family_error_bank: QuestionBank = Field(repr=False)


class Analysis(Protocol):
    """Read approved families from one verified analysis without I/O or model calls."""

    @property
    def checkpoint(self) -> ArtifactInput:
        """Return the exact completed analysis reference for downstream lineage."""
        ...

    @property
    def approved_families(self) -> tuple[EnvironmentFamily, ...]:
        """Return only final approved families in review order."""
        ...

    def family_evidence(self, family_id: str, *, revision: str | None = None) -> FamilyEvidence:
        """Resolve one family's private evidence in member order.

        Args:
            family_id: Opaque identity from approved_families.
            revision: Optional digest to check when reusing an earlier selection.

        Returns:
            Member inputs, transitions and scores with independent JSON values.

        Raises:
            ValueError: The family is absent or its revision differs.
        """
        ...
