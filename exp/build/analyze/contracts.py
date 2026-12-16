"""Typed inputs, cost previews and verified results of environment analysis."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from exp.build.analyze.base import Level
from exp.build.analyze.families.contracts import (
    ClusteringConfig,
    ClusteringResult,
    FamilyReview,
    ReviewConfig,
)
from exp.build.analyze.tagging.contracts import TaggingConfig, TaggingResult
from exp.build.base.contracts import BuildStage, StagePlan
from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactId,
    ArtifactInput,
    ContractModel,
    Sha256,
    sha256_json,
    stable_id,
)
from exp.runtime.models.gateway import GatewayModel, GatewaySettings

type RerunFrom = Literal["discovery", "tagging", "clustering", "review", "errors"]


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
        llm_model: Alias for JSON authoring and review, default general.
        roles: Overrides by role, for example discovery.author or review.
        max_usd: Optional cumulative hard limit for this operation, including resumes.
        rerun_from: Intentionally recompute this step and its dependents.
    """

    gateway: GatewaySettings = Field(default_factory=GatewaySettings)
    decision_model: ArtifactId = "clef"
    llm_model: ArtifactId = "general"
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
    """

    role: str
    alias: ArtifactId
    calls: int = Field(ge=0)
    max_usd: float = Field(ge=0, allow_inf_nan=False)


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
