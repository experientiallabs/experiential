"""Evidence contracts for tool and state family assignment and localized actor errors."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal, Protocol, Self

from pydantic import Field, JsonValue, field_validator, model_validator

from exp.build.analyze.clusterers.interfaces import ClusteringMethod
from exp.build.analyze.errors.contracts import (
    ERROR_ROLES,
    ErrorEvidence,
    ErrorSummary,
    ErrorVocabulary,
    Probability,
)
from exp.build.analyze.state.contracts import (
    LevelCoverage,
    RouteThreshold,
    StateBatch,
    StateLevel,
    StateSummary,
    StateVocabulary,
)
from exp.build.base.contracts import BuildStage, StagePlan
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
from exp.common.models import Embedding
from exp.common.tasks import ToolSchema
from exp.runtime.models.gateway import GatewayModel, GatewaySettings

STATE_ROLE = "state.decide"
type ErrorMode = Literal["off", "local", "decision"]
type ErrorKind = Literal["invalid_arguments"]
type SignalKind = Literal[
    "failed_tool",
    "missing_result",
    "repeated_arguments",
    "successful_retry",
    "failure_streak",
    "unavailable_tool",
    "invalid_arguments",
    "unchecked_schema",
    "incomplete_call",
    "rare_transition",
    "long_trajectory",
]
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


DECISION_MODEL = "clef"


class AnalysisPolicy(ContractModel):
    """Reproducible grouping and independent actor checks with one decision model.

    Attributes:
        tool_clustering: Partition tool embeddings with DBSCAN by default.
        tool_similarity: Cosine threshold for tool neighbors or complete-link pairs.
        min_neighbors: Minimum tool definitions in a DBSCAN neighborhood, including self.
        family_clustering: Partition request inventories with greedy complete link by default.
        family_similarity: Jaccard threshold for inventory neighbors or complete-link pairs.
        family_min_neighbors: Minimum requests in a family DBSCAN neighborhood, including self.
        decision_model: Shared SystemOne alias. New decisions use clef. Offline
            regrouping retains the alias recorded with the evidence.
        state_enabled: Score environment state by default. Disable for tool-only families.
        state_threshold: Inclusive positive cutoff for binary decisions.
        state_ambiguity: Optional inclusive low and high limits for unknown state.
            Below this band is negative, above it is positive.
        max_state_contradictions: Maximum opposing signs per pair of members, or no cap.
        state_weight: Weight of state Jaccard. Omit to pool tool and state counts.
        strict_state: Require identical nonempty tags before comparing tool inventories.
        min_family_size: Required number of independent leakage groups, default six.
        min_observations: Minimum linked tool results or completed text-only replies in a family.
        errors: Review whole requests by default, tagging oversized results as
            needed. Local keeps deterministic checks. Off disables all checks.
        error_ambiguity: Inclusive unknown score band for each actor proposition.
            Defaults to 0.2 through 0.8. Has no effect on grouping.
    """

    tool_clustering: ClusteringMethod = Field(default="dbscan", exclude_if=lambda v: v == "dbscan")
    tool_similarity: float = Field(default=0.85, gt=0, le=1)
    min_neighbors: int = Field(default=2, ge=2, strict=True)
    family_clustering: ClusteringMethod = Field(
        default="complete_link", exclude_if=lambda v: v == "complete_link"
    )
    family_min_neighbors: int = Field(default=2, ge=2, strict=True, exclude_if=lambda v: v == 2)
    family_similarity: float = Field(default=0.85, gt=0, le=1)
    errors: ErrorMode = "decision"
    decision_model: ArtifactId = DECISION_MODEL
    state_enabled: bool = Field(default=True, strict=True)
    state_threshold: float = Field(default=0.5, gt=0, le=1, exclude_if=lambda v: v == 0.5)
    state_ambiguity: tuple[Probability, Probability] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    max_state_contradictions: int | None = Field(
        default=None, ge=0, strict=True, exclude_if=lambda v: v is None
    )
    state_weight: float | None = Field(default=None, ge=0, le=1, exclude_if=lambda v: v is None)
    strict_state: bool = Field(default=False, strict=True, exclude_if=lambda v: not v)
    min_family_size: int = Field(default=6, ge=1, strict=True)
    min_observations: int = Field(default=1, ge=0, strict=True)
    error_ambiguity: tuple[Probability, Probability] = Field(
        default=(0.2, 0.8), exclude_if=lambda v: v == (0.2, 0.8)
    )

    @property
    def decision_roles(self) -> tuple[str, ...]:
        """List the enabled roles sharing one decision deployment and gateway revision."""
        state = (STATE_ROLE,) if self.state_enabled else ()
        return state + (ERROR_ROLES if self.errors == "decision" else ())

    @model_validator(mode="after")
    def _check_errors(self) -> Self:
        """Reject unused or contradictory decision options."""
        if self.errors != "decision" and self.error_ambiguity != (0.2, 0.8):
            raise ValueError("Enable decision error checks before setting error ambiguity.")
        low, high = self.error_ambiguity
        if not 0 < low <= high < 1:
            raise ValueError("Supply an ordered error ambiguity band strictly inside (0, 1).")
        return self

    @model_validator(mode="after")
    def _state_policy(self) -> Self:
        """Reject unused state settings and ambiguous similarity definitions."""
        if not self.state_enabled and (
            self.state_weight is not None
            or self.strict_state
            or self.state_threshold != 0.5
            or self.state_ambiguity is not None
        ):
            raise ValueError("Enable state scoring before configuring state clustering.")
        if self.state_ambiguity is not None:
            low, high = self.state_ambiguity
            if low > high:
                raise ValueError("Supply state_ambiguity in ascending probability order.")
            if self.strict_state or self.state_threshold != 0.5:
                raise ValueError(
                    "Omit binary strict_state and state_threshold when setting state_ambiguity."
                )
        elif self.max_state_contradictions is not None:
            raise ValueError("Set state_ambiguity before limiting state contradictions.")
        if self.strict_state and self.state_weight is not None:
            raise ValueError("Use strict_state or state_weight, not both.")
        return self


class AnalyzeInput(AnalysisPolicy):
    """Analyze a verified preparation through pinned aliases.

    Attributes:
        state_ambiguity: Scores from 0.25 through 0.75 are unknown for new runs.
            An explicit binary threshold, strict matching or disabled state scoring
            suppresses this default. Use None to select binary scoring in Python.
        gateway: Local gateway or explicit remote alias pins, without credentials.
        embedding_model: Embedding alias for distinct tool definitions.
        state_vocabulary: TOML file for state questions. Omit for the packaged example.
        error_vocabulary: TOML file for actor checks. Omit for the packaged example.
        state_depth: Maximum question level for new state collection, default three.
        state_route_threshold: Inclusive parent score opening follow-ups, independent
            of the offline clustering cutoffs. Defaults to 0.5.
        max_usd: Optional cumulative spend cap, independent of output identity.
    """

    state_ambiguity: tuple[Probability, Probability] | None = (0.25, 0.75)
    gateway: GatewaySettings = Field(default_factory=GatewaySettings)
    embedding_model: ArtifactId = "text-embedding-3-small"
    state_vocabulary: Path | None = None
    error_vocabulary: Path | None = None
    state_depth: StateLevel = 3
    state_route_threshold: RouteThreshold = 0.5
    max_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def _state_defaults(cls, data: object) -> object:
        """Apply the band only to new inputs with no explicit binary selection."""
        if (
            isinstance(data, dict)
            and "state_ambiguity" not in data
            and (
                data.get("state_enabled") is False
                or data.get("strict_state")
                or "state_threshold" in data
            )
        ):
            return {**data, "state_ambiguity": None}
        return data

    @field_validator("decision_model")
    @classmethod
    def require_decision_alias(cls, value: str) -> str:
        """Pin fresh state and error collection to the same decision deployment."""
        if value != DECISION_MODEL:
            raise ValueError("Use clef for build decisions or omit decision_model.")
        return value

    @model_validator(mode="after")
    def _routing(self) -> Self:
        """Reject collection options which cannot affect an enabled level."""
        if not self.state_enabled and (self.state_depth != 3 or self.state_route_threshold != 0.5):
            raise ValueError("Enable state scoring before configuring the hierarchy.")
        if self.state_depth == 1 and self.state_route_threshold != 0.5:
            raise ValueError("Use state depth 2 or 3 with a routing threshold.")
        return self

    @property
    def policy(self) -> AnalysisPolicy:
        """Separate analysis policy from endpoint and spending configuration."""
        return AnalysisPolicy.model_validate(
            self.model_dump(include=set(AnalysisPolicy.model_fields))
        )


class ModelPin(ContractModel):
    """One resolved role's nonsecret gateway identity.

    Attributes:
        endpoint_sha256: Gateway endpoint identity, independent of unrelated model choices.
        alias: Gateway alias receiving the request.
        model: Pinned revision, kind, prices and capacity.
    """

    endpoint_sha256: Sha256
    alias: ArtifactId
    model: GatewayModel


class AnalysisBinding(ContractModel):
    """Exact reusable inputs with no runtime credential references.

    Attributes:
        upstream: Verified preparation checkpoint.
        producer: Installed execution revision of the analysis implementation.
        policy: Clustering thresholds and local error settings.
        gateway_sha256: Connection and deployment digest.
        models: Resolved alias pins by analysis role.
        error_vocabulary: Exact questions for optional actor decision checks.
        state_vocabulary: Frozen questions and definitions whenever state decisions are used.
        reused_from: Exact source of offline features, absent for normal gateway plans.
    """

    upstream: ArtifactInput
    producer: str
    policy: AnalysisPolicy
    gateway_sha256: Sha256
    models: dict[str, ModelPin]
    error_vocabulary: ErrorVocabulary | None = Field(default=None, exclude_if=lambda v: v is None)
    state_vocabulary: StateVocabulary | None = Field(default=None, exclude_if=lambda v: v is None)
    reused_from: ArtifactInput | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def _check_vocabulary(self) -> Self:
        """Refuse state evidence without a complete self-describing question bank."""
        if (self.policy.errors == "decision") != bool(self.error_vocabulary):
            raise ValueError("Error vocabulary missing or unexpected. Rebuild from Prepare.")
        if self.policy.state_enabled != bool(self.state_vocabulary):
            raise ValueError("State vocabulary missing or unexpected. Rebuild from Prepare.")
        return self

    @property
    def identity(self) -> str:
        """Bind the checkpoint, evidence settings and every model affecting execution."""
        return sha256_json(self)


class RoleEstimate(ContractModel):
    """Bounded model work for one stage role.

    Attributes:
        role: Model role in the analysis.
        alias: Selected gateway alias.
        calls: Conservative count of logical calls, including conditional work.
        max_usd: Upper bound on new spend for uncached inputs.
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
        requests: Total logical requests in this corpus.
        groups: Leakage groups preserved in the analysis.
        estimates: Work by role before applying the hard ceiling.
        completed_calls: Previously verified call results in this operation.
        accounted_usd: Previous spend and retained reservations.
        ceiling_usd: Cumulative allowance including resumed work.
        operation_id: Active operation or the identity of a new invocation.
        tools: Distinct declared definitions to embed before reuse.
        eligible: Requests with usable declarations or conversational context.
        checkpoint: Verified exact reuse if available.
        pending_output: Verified result awaiting publication of its completion marker.
        policy: Effective grouping and error controls, including any state interpretation.
        state_depth: Maximum enabled level, absent without state scoring.
        state_route_threshold: Parent gate for hierarchical state scoring.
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
    tools: int = Field(ge=0)
    eligible: int = Field(ge=0)
    checkpoint: ArtifactInput | None
    pending_output: ArtifactInput | None
    policy: AnalysisPolicy
    state_depth: StateLevel | None = None
    state_route_threshold: RouteThreshold | None = None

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


class Capability(ContractModel):
    """One binary dimension shared by equivalent definitions.

    Attributes:
        capability_id: Stable content-derived identity.
        representative: Definition ID of the cluster medoid.
        members: Original definition IDs, including the medoid.
    """

    capability_id: ArtifactId
    representative: ArtifactId
    members: tuple[ArtifactId, ...] = Field(min_length=1)


class Description(ContractModel):
    """Deterministic guidance for a family with or without explicit tool contracts.

    Attributes:
        description: Summary of observed capabilities and support.
        tools: Representative names for this family.
        aliases: Original operation names grouped by capability ID.
        state: Recorded schema fields the simulator may need to track.
    """

    description: str
    tools: tuple[str, ...]
    aliases: dict[ArtifactId, tuple[str, ...]]
    state: tuple[str, ...]


class FamilyStatistics(ContractModel):
    """Ordered tool usage among comparable requests in a family.

    Attributes:
        median_calls: Median number of recorded assistant decisions.
        attempts: Tool actions, including those without a result.
        failed: Explicit tool failures.
        retries_succeeded: Exact repeats succeeding after a failed invocation.
        transitions: Counts of ordered capability pairs across successive model calls.
    """

    median_calls: float
    attempts: int
    failed: int
    retries_succeeded: int
    transitions: tuple[tuple[ArtifactId, ArtifactId, int], ...]


class EnvironmentFamily(ContractModel):
    """Compatible requests meeting the configured support gates.

    Attributes:
        family_id: Identity of the ordered member set.
        revision: Digest of membership, similarity policy, tool and optional state evidence.
        members: Sorted original request IDs.
        description: Simulator-facing tool and state summary.
        groups: Independent leakage groups supporting the family.
        observations: Linked tool responses, or completed replies for text-only families.
        statistics: Optional local statistics when error analysis is enabled.
        state_summary: State support across all members, absent when decisions are disabled.
    """

    family_id: ArtifactId
    revision: Sha256
    members: tuple[ArtifactId, ...] = Field(min_length=1)
    description: Description
    groups: int = Field(ge=1)
    observations: int = Field(ge=0)
    statistics: FamilyStatistics | None = None
    state_summary: StateSummary | None = Field(default=None, exclude_if=lambda v: v is None)


class Signal(ContractModel):
    """Observable evidence, including failures that may be environmental.

    Attributes:
        kind: Local test or family-relative statistic.
        call_id: Recorded invocation, absent for a whole-request statistic.
        action_id: Specific action, absent for a call or request.
        related_action_id: Prior matching action when applicable.
    """

    kind: SignalKind
    call_id: ArtifactId | None = None
    action_id: ArtifactId | None = None
    related_action_id: ArtifactId | None = None


class Incident(ContractModel):
    """A recorded action that violates its declared input schema.

    Attributes:
        incident_id: Stable identity scoped to the request, action and error kind.
        origin: Local schema validation.
        kind: The observed argument violation.
        action_ids: The exact tool invocation that failed validation.
        description: Explanation independent of the recorded argument values.
        severity: Fixed medium severity for sampling.
    """

    incident_id: ArtifactId
    origin: Literal["local"] = "local"
    kind: ErrorKind = "invalid_arguments"
    action_ids: tuple[ArtifactId]
    description: str = Field(default="Arguments violate the declared input schema.", repr=False)
    severity: Literal["medium"] = "medium"


class StateDecision(ContractModel):
    """State evidence for one eligible request, independent of local error checks.

    Attributes:
        evidence_sha256: Digest of the scoped packet and first-level questions.
        followups: Deeper batches actually dispatched in order, including their IDs.
        probabilities: Scores for asked questions only, indexed by stable ID.
        tags: Sorted positive component IDs.
        negative_tags: Sorted negative IDs for ternary decisions. Absent in binary mode.
            IDs in neither set have unknown state.
    """

    evidence_sha256: Sha256
    probabilities: dict[str, Probability]
    followups: tuple[StateBatch, ...] = Field(default=(), max_length=2, exclude_if=lambda v: not v)
    tags: tuple[str, ...]
    negative_tags: tuple[str, ...] | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def ternary(self) -> dict[str, int] | None:
        """Return signed evidence by component or None when using a binary threshold."""
        if self.negative_tags is None:
            return None
        values = dict.fromkeys(self.probabilities, 0)
        values.update(dict.fromkeys(self.tags, 1))
        values.update(dict.fromkeys(self.negative_tags, -1))
        return values


class RequestProfile(ContractModel):
    """Sparse binary tool vector and separate incident evidence for one request.

    Attributes:
        request_id: Exact prepared request.
        definitions: Sorted union of original tool definitions available across calls.
        capabilities: Sorted active capability IDs, all other dimensions are zero.
        trajectory: Ordered capabilities of observed actions, null for undeclared names.
        disposition: Assignment or explicit reason for exclusion.
        family_id: Accepted family, absent on excluded requests.
        signals: Diagnostic evidence without an automatic attribution of fault.
        incidents: Confirmed schema violations with original action references.
        assessment: Whether local checks ran, independent of incident count.
        error_checks: Optional per-action tags and a request verdict for each skill.
        state: Optional state decisions. Missing when disabled or evidence is unavailable.
    """

    request_id: ArtifactId
    definitions: tuple[ArtifactId, ...]
    capabilities: tuple[ArtifactId, ...]
    trajectory: tuple[ArtifactId | None, ...]
    disposition: Disposition
    family_id: ArtifactId | None
    signals: tuple[Signal, ...] = ()
    incidents: tuple[Incident, ...] = ()
    assessment: Literal["disabled", "local"] = "disabled"
    error_checks: ErrorEvidence | None = Field(default=None, exclude_if=lambda v: v is None)
    state: StateDecision | None = Field(default=None, exclude_if=lambda v: v is None)


class AnalysisResult(ContractModel):
    """Reproducible vectors, memberships and incident evidence for the whole corpus.

    Attributes:
        definitions: Sanitized original declarations keyed by their content IDs.
        embeddings: Normalized vectors, one per distinct tool definition.
        capabilities: Stable binary vocabulary in column order.
        requests: Complete request partition in source order.
        families: Automatically accepted memberships.
    """

    definitions: dict[ArtifactId, ToolSchema] = Field(repr=False)
    embeddings: dict[ArtifactId, Embedding] = Field(repr=False)
    capabilities: tuple[Capability, ...]
    requests: tuple[RequestProfile, ...] = Field(repr=False)
    families: tuple[EnvironmentFamily, ...]


class AnalysisReport(ContractModel):
    """Content-free coverage and expense receipt.

    Attributes:
        operation_id: Immutable operation that produced this result.
        upstream: Exact prepared input.
        binding_sha256: Producer, model and policy identity.
        requests: Total requests, including exclusions.
        conversations: Count of independent recorded conversations.
        groups: Leakage groups across the corpus.
        tools: Number of distinct original definitions.
        dimensions: Number of representative capabilities.
        state_dimensions: Number of state columns for clustering, zero when disabled.
        state_levels: Coverage by question level for hierarchical runs.
        state_requests: Requests with first-level state evidence.
        families: Membership counts by family ID.
        family_revisions: Exact family evidence revisions.
        assigned: Requests in accepted families.
        exclusions: Unassigned requests by reason.
        signals: Counts of local evidence by signal type.
        incidents: Counts of localized errors by type.
        assessments: Counts by local check status.
        error_checks: Optional decision coverage and labels by check across all requests.
        calls: New logical calls by role.
        reused: Cached calls by role.
        spend_by_alias: Metered charges by alias.
        spent_usd: Total charged so far for this operation.
        ceiling_usd: Approved cumulative maximum.
    """

    operation_id: ArtifactId
    upstream: ArtifactInput
    binding_sha256: Sha256
    requests: int = Field(gt=0)
    conversations: int = Field(gt=0)
    groups: int = Field(gt=0)
    tools: int = Field(ge=0)
    dimensions: int = Field(ge=0)
    state_dimensions: int = Field(default=0, ge=0, exclude_if=lambda v: v == 0)
    state_levels: tuple[LevelCoverage, ...] = Field(default=(), exclude_if=lambda v: not v)
    state_requests: int = Field(default=0, ge=0, exclude_if=lambda v: v == 0)
    families: dict[ArtifactId, int]
    family_revisions: dict[ArtifactId, Sha256]
    assigned: int = Field(ge=0)
    exclusions: dict[str, int]
    signals: dict[str, int]
    incidents: dict[str, int]
    assessments: dict[str, int]
    error_checks: ErrorSummary | None = Field(default=None, exclude_if=lambda v: v is None)
    calls: dict[str, int]
    reused: dict[str, int]
    spend_by_alias: dict[str, float]
    spent_usd: float = Field(ge=0, allow_inf_nan=False)
    ceiling_usd: float = Field(ge=0, allow_inf_nan=False)


class AnalyzedCorpus(ArtifactEnvelope):
    """Durable handoff to grounding. Load through load_analyzed_corpus.

    Attributes:
        schema_version: Tool-based analysis schema.
        binding: Exact input, configuration and deployment identity.
        result: Complete evidence needed to inspect the clustering and memberships.
        report: Cost, reuse, selection and coverage summary.
    """

    schema_version: Literal[4] = 4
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
        observation_id: Response evidence identity, absent for a missing observation.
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


class RequestEvidence(ContractModel):
    """One approved request with resolved observations and localized error evidence.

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
        profile: Capability presence, trajectory, signal and error evidence.
        environment_vector: Binary presence in the family reader's column order.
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
    profile: RequestProfile
    environment_vector: tuple[Literal[0, 1], ...]


class FamilyEvidence(ContractModel):
    """A private, resolved view of one approved family from an exact checkpoint.

    Attributes:
        checkpoint: Analysis checkpoint pin, including its manifest digest.
        family: Accepted membership, revision and shared tools and state description.
        requests: Approved records in the exact order of the family's member IDs.
        capabilities: Global binary vocabulary in vector order.
    """

    checkpoint: ArtifactInput
    family: EnvironmentFamily = Field(repr=False)
    requests: tuple[RequestEvidence, ...] = Field(repr=False)
    capabilities: tuple[Capability, ...]


class Analysis(Protocol):
    """Read approved families from one verified analysis without I/O or model calls."""

    @property
    def checkpoint(self) -> ArtifactInput:
        """Return the exact completed analysis reference for downstream lineage."""
        ...

    @property
    def error_vocabulary(self) -> ErrorVocabulary | None:
        """Return the frozen actor questions or None when decision checks were disabled."""
        ...

    @property
    def state_vocabulary(self) -> StateVocabulary | None:
        """Return the frozen state vocabulary or None when decisions were disabled."""
        ...

    def family_state(
        self,
        family_id: str,
        *,
        revision: str | None = None,
        exclude_groups: frozenset[str] = frozenset(),
    ) -> StateSummary | None:
        """Summarize state without resolving histories, excluding whole leakage groups."""
        ...

    @property
    def approved_families(self) -> tuple[EnvironmentFamily, ...]:
        """Return only final approved families in deterministic order."""
        ...

    def family_evidence(self, family_id: str, *, revision: str | None = None) -> FamilyEvidence:
        """Resolve one family's private evidence in member order.

        Args:
            family_id: Opaque identity from approved_families.
            revision: Optional digest to check when reusing an earlier selection.

        Returns:
            Member inputs, transitions and incidents with independent JSON values.

        Raises:
            ValueError: The family is absent or its revision differs.
        """
        ...
