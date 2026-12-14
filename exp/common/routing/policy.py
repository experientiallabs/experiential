"""Canonical frozen router-policy and routing-decision contracts."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from exp.common.core.artifacts import ArtifactEnvelope, ArtifactId, ContractModel, Sha256
from exp.common.models import ModelAlias, ModelSnapshot, RoutedCandidateSnapshot


class KnnGuard(ContractModel):
    """Conservative evidence thresholds used by the offline guarded kNN policy.

    Attributes:
        maximum_neighbors: Maximum neighbors consulted for a decision. Above 0.
        minimum_paired_observations: Minimum paired samples required to compare quality. At least
            8.
        relative_similarity_threshold: Relative similarity cutoff used to retain neighbors. At
            least 0, at most 1.
        uncertainty_multiplier: Multiplier applied to uncertainty in the quality comparison. Above
            0.
        quality_tolerance: Permitted quality loss relative to the baseline.
    """

    maximum_neighbors: int = Field(gt=0)
    minimum_paired_observations: int = Field(ge=8)
    relative_similarity_threshold: float = Field(ge=0, le=1)
    uncertainty_multiplier: float = Field(gt=0)
    quality_tolerance: float

    @field_validator("relative_similarity_threshold", "uncertainty_multiplier", "quality_tolerance")
    @classmethod
    def _require_finite_threshold(cls, value: float) -> float:
        """Require a finite routing threshold."""
        if not math.isfinite(value):
            raise ValueError("kNN guard values must be finite")
        return value

    @model_validator(mode="after")
    def _require_reachable_minimum_pairs(self) -> KnnGuard:
        """Ensure the neighborhood can provide the required number of comparisons."""
        if self.minimum_paired_observations > self.maximum_neighbors:
            raise ValueError("minimum paired observations cannot exceed maximum neighbors")
        return self


class RoutingDecision(ContractModel):
    """One persisted explanation of a single frozen-policy model selection.

    Attributes:
        decision_id: Content identity of the routing decision.
        policy_id: Identifier of the frozen routing policy.
        policy_sha256: Digest of the frozen routing policy.
        request_sha256: Digest of the canonical request bound to this operation.
        episode_id_sha256: Hashed episode identifier used for sticky decisions.
        selected_alias: Alias selected for the current interaction.
        baseline_alias: Conservative default alias.
        neighbor_count: Number of neighbors used as evidence. At least 0.
        paired_count: Number of observations paired with the baseline. At least 0.
        best_similarity: Highest observed similarity to a bank entry. At least -1, at most 1.
        estimated_quality_difference: Predicted quality change relative to the baseline.
        uncertainty: Uncertainty in the estimated quality difference. At least 0.
        fallback_reason: Reason for selecting the baseline, when applicable. Maximum length 512.
    """

    decision_id: ArtifactId
    policy_id: ArtifactId
    policy_sha256: Sha256
    request_sha256: Sha256
    episode_id_sha256: Sha256
    selected_alias: ModelAlias
    baseline_alias: ModelAlias
    neighbor_count: int = Field(ge=0)
    paired_count: int = Field(ge=0)
    best_similarity: float | None = Field(default=None, ge=-1, le=1)
    estimated_quality_difference: float | None = None
    uncertainty: float | None = Field(default=None, ge=0)
    fallback_reason: str | None = Field(default=None, max_length=512)

    @field_validator("best_similarity", "estimated_quality_difference", "uncertainty")
    @classmethod
    def _require_finite_optional_values(cls, value: float | None) -> float | None:
        """Reject non-finite estimates while preserving unavailable evidence."""
        if value is not None and not math.isfinite(value):
            raise ValueError("routing decision metrics must be finite")
        return value

    @model_validator(mode="after")
    def _require_paired_count_within_neighbors(self) -> RoutingDecision:
        """Bound paired observations by the number of neighbors."""
        if self.paired_count > self.neighbor_count:
            raise ValueError(
                "routing decisions cannot have more paired observations than neighbors"
            )
        return self


class KnnRouterPolicy(ArtifactEnvelope):
    """The v1 frozen guarded kNN policy and its fit-time identity pins.

    Attributes:
        kind: Fixed discriminator 'knn'.
        policy_id: Identifier of the frozen routing policy.
        baseline_alias: Conservative default alias.
        baseline_uncovered_fit_task_ids: Fit tasks without a baseline observation. Empty by
            default.
        candidates: Ordered candidate model snapshots.
        embedder_alias: Catalog alias of the routing embedder.
        embedder: Frozen model identity used to generate vectors.
        feature_extractor_id: Feature extraction rule used for routing.
        feature_schema_sha256: Digest of the feature representation.
        pricing_snapshot_id: Identifier of the pinned pricing snapshot.
        pricing_snapshot_sha256: Digest of the exact rates used to compute costs.
        bank_artifact_id: Identifier of the immutable routing evidence bank.
        bank_sha256: Digest of the serialized bank.
        guard: Constraints on departing from the baseline.
        fit_evaluation_id: Evaluation supplying the frozen fit evidence.
        evaluation_plan_id: Identifier of the plan that generated the evidence.
        evaluation_plan_sha256: Digest of the pinned evaluation plan.
        task_set_id: Identifier of the saved task collection.
        task_set_sha256: Digest binding the task collection to its contents.
        evaluation_protocols_sha256: Digest of the protocols used to produce the evidence.
        judgment_status: State of the judgments supporting this policy.
    """

    kind: Literal["knn"] = "knn"
    policy_id: ArtifactId
    baseline_alias: ModelAlias
    baseline_uncovered_fit_task_ids: tuple[ArtifactId, ...] = ()
    candidates: tuple[RoutedCandidateSnapshot, ...]
    embedder_alias: ModelAlias
    embedder: ModelSnapshot
    feature_extractor_id: ArtifactId
    feature_schema_sha256: Sha256
    pricing_snapshot_id: ArtifactId
    pricing_snapshot_sha256: Sha256
    bank_artifact_id: ArtifactId
    bank_sha256: Sha256
    guard: KnnGuard
    fit_evaluation_id: ArtifactId
    evaluation_plan_id: ArtifactId
    evaluation_plan_sha256: Sha256
    task_set_id: ArtifactId
    task_set_sha256: Sha256
    evaluation_protocols_sha256: Sha256
    judgment_status: Literal["provisional", "human_calibrated"]

    @model_validator(mode="after")
    def _require_baseline_candidate(self) -> KnnRouterPolicy:
        """Require the baseline model to appear among the policy candidates."""
        aliases = tuple(candidate.alias for candidate in self.candidates)
        if not aliases:
            raise ValueError("a router policy needs at least one candidate")
        if len(set(aliases)) != len(aliases):
            raise ValueError("router policy candidate aliases must be unique")
        if self.baseline_alias not in aliases:
            raise ValueError("router policy baseline_alias must name a candidate")
        uncovered = self.baseline_uncovered_fit_task_ids
        if len(set(uncovered)) != len(uncovered):
            raise ValueError("router policy uncovered baseline fit tasks must be unique")
        return self

    @model_serializer(mode="wrap")
    def _serialize_without_empty_coverage_gap(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, object]:
        """Omit an empty uncovered-task tuple so complete-coverage policy bytes stay stable.

        Args:
            handler: Standard field-by-field policy serializer.

        Returns:
            Serialized policy carrying the uncovered-task field only when it is non-empty.
        """
        serialized: dict[str, object] = handler(self)
        if not self.baseline_uncovered_fit_task_ids:
            serialized.pop("baseline_uncovered_fit_task_ids", None)
        return serialized


RouterPolicy = Annotated[KnnRouterPolicy, Field(discriminator="kind")]
