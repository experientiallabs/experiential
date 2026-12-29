"""Immutable feature matrices, clustering contracts and review evidence."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from typing import Annotated, Literal, Protocol, Self

from pydantic import Field, StringConstraints, ValidationInfo, model_validator

from exp.build.analyze.base import EvidenceView, Level, Views, sample_views
from exp.common.core.artifacts import (
    ArtifactId,
    ContractModel,
    Sha256,
    assert_secret_free,
    sha256_json,
    stable_id,
)

type _Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
type _ID = Annotated[str, Field(min_length=1)]
type _Probability = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]


def _unique(values: Iterable[str], label: str) -> set[str]:
    """Require distinct identities before indexing a record sequence."""
    seen: set[str] = set()
    for value in values:
        if value in seen:
            raise ValueError(f"Duplicate {label}. Supply one record per identity.")
        seen.add(value)
    return seen


class FeatureRow(ContractModel):
    """Complete scores for one observation at a particular level.

    Attributes:
        unit_id: Unique observation ID at the selected level.
        group_id: Leakage group kept together in internal validation folds.
        values: Probabilities in matrix column order.
    """

    unit_id: _ID
    group_id: _ID
    values: tuple[_Probability, ...] = Field(min_length=1, repr=False)


class FeatureMatrix(ContractModel):
    """Aligned environment probabilities for one clustering operation.

    Attributes:
        level: Granularity of the observations.
        columns: Unique level-qualified question IDs, in scoring order.
        rows: One complete observation per unit.
    """

    level: Level
    columns: tuple[_ID, ...] = Field(min_length=1)
    rows: tuple[FeatureRow, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        """Reject implicit drops, ambiguous joins and missing feature values."""
        _unique(self.columns, "feature column")
        _unique((row.unit_id for row in self.rows), "feature row")
        if any(len(row.values) != len(self.columns) for row in self.rows):
            raise ValueError("Incomplete feature matrix. Finish scoring before clustering.")
        return self


class BernoulliSpec(ContractModel):
    """Parameters for fitting a mixture to probabilistic yes/no answers.

    Attributes:
        algorithm: Method discriminator for configuration and saved evidence.
        max_clusters: Inclusive component limit, reduced for small training folds.
        seeds: Independent seeded starts for every candidate count.
        folds: Maximum validation folds, reduced to the available leakage groups.
        min_stability: Minimum mean pairwise adjusted Rand index.
        max_iterations: Maximum EM updates per fit.
        tolerance: Relative log likelihood tolerance for early convergence.
        smoothing: Positive symmetric beta prior count for component estimation.
    """

    algorithm: Literal["bernoulli"] = "bernoulli"
    max_clusters: int = Field(default=12, ge=1, le=64)
    seeds: int = Field(default=8, ge=2, le=64)
    folds: int = Field(default=5, ge=2, le=20)
    min_stability: float = Field(default=0.8, ge=0, le=1)
    max_iterations: int = Field(default=200, ge=1, le=10000)
    tolerance: float = Field(default=1e-7, gt=0, le=1)
    smoothing: float = Field(default=0.5, gt=0, le=100)


class ClusteringConfig(ContractModel):
    """Independently select an algorithm or skip clustering at each level.

    Attributes:
        conversation: Optional conversation-level clustering.
        request: Request clustering, enabled by default for family discovery.
        call: Optional clustering over individual model invocations.
        action: Optional clustering over tool actions.
        observation: Optional clustering over tool observations.
    """

    conversation: BernoulliSpec | None = None
    request: BernoulliSpec | None = Field(default_factory=BernoulliSpec)
    call: BernoulliSpec | None = None
    action: BernoulliSpec | None = None
    observation: BernoulliSpec | None = None

    def for_level(self, level: Level) -> BernoulliSpec | None:
        """Return the configured clustering for this level, independently of scoring."""
        return {
            "conversation": self.conversation,
            "request": self.request,
            "call": self.call,
            "action": self.action,
            "observation": self.observation,
        }[level]


class ClusterScore(ContractModel):
    """Evidence for comparing one component count against the selected model.

    Attributes:
        components: Number of components requested in fitting.
        occupied: Number of populated groups after assigning all rows.
        stability: Mean agreement over independent seeded fits.
        log_likelihood: Total training log likelihood of the strongest fit.
        validation_mean: Mean log likelihood on unseen folds when feasible.
        gap: Mean per-row loss relative to the best stable validation score.
        standard_error: Standard error of that paired validation loss.
        selected: Whether the assignments use this count.
    """

    components: int = Field(ge=1)
    occupied: int = Field(ge=1)
    stability: float = Field(ge=-1, le=1)
    log_likelihood: float = Field(allow_inf_nan=False)
    validation_mean: float | None = Field(default=None, allow_inf_nan=False)
    gap: float | None = Field(default=None, allow_inf_nan=False)
    standard_error: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    selected: bool = False


def cluster_id(level: Level, members: Iterable[str]) -> str:
    """Return a label-invariant opaque cluster ID bound to the member IDs."""
    return stable_id("cluster", [level, *sorted(members)])


def validation_folds(matrix: FeatureMatrix, limit: int, seed: int) -> dict[str, int]:
    """Assign whole leakage groups to load-balanced folds using seeded tie breaks."""
    counts: dict[str, int] = defaultdict(int)
    for row in matrix.rows:
        counts[row.group_id] += 1
    if len(counts) < 2:
        return {}
    loads = [0] * min(limit, len(counts))
    result = {}
    for group in sorted(counts, key=lambda g: (-counts[g], sha256_json([seed, g]))):
        fold = loads.index(min(loads))
        result[group] = fold
        loads[fold] += counts[group]
    return result


class ClusteringResult(ContractModel):
    """A deterministic partition and the evidence for choosing its size.

    Attributes:
        level: Observation level of the input matrix.
        matrix_sha256: Exact digest of the scored input matrix.
        spec: Configuration used for fitting.
        seed: Base seed shared by initialization and fold assignment.
        folds: Mapping of leakage group to internal fold, empty without validation.
        scores: Selection diagnostics by ascending component count.
        count: Selected occupied cluster count.
        assignments: Opaque predicted cluster ID for each input unit.
    """

    level: Level
    matrix_sha256: Sha256
    spec: BernoulliSpec
    seed: int
    folds: dict[_ID, int]
    scores: tuple[ClusterScore, ...] = Field(min_length=1)
    count: int = Field(ge=1)
    assignments: dict[_ID, ArtifactId] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Require one supported count and an opaque identity for every cluster."""
        selected = [s for s in self.scores if s.selected]
        if (
            len(selected) != 1
            or selected[0].occupied != self.count
            or selected[0].stability < self.spec.min_stability
            or len(self.scores) > self.spec.max_clusters
            or any(s.components != i or s.occupied > i for i, s in enumerate(self.scores, 1))
        ):
            raise ValueError("Invalid cluster selection evidence. Repeat clustering.")
        groups = self.groups()
        if len(groups) != self.count or any(
            key != cluster_id(self.level, ids) for key, ids in groups.items()
        ):
            raise ValueError("Invalid cluster membership evidence. Repeat clustering.")
        return self

    def groups(self) -> dict[str, tuple[str, ...]]:
        """Collect members by cluster deterministically, independent of mapping order."""
        groups: dict[str, list[str]] = defaultdict(list)
        for unit, key in sorted(self.assignments.items()):
            groups[key].append(unit)
        return {key: tuple(groups[key]) for key in sorted(groups)}

    def verify(self, matrix: FeatureMatrix) -> None:
        """Verify complete row coverage and validation group references against a matrix."""
        expected = validation_folds(matrix, self.spec.folds, self.seed)
        if (
            self.matrix_sha256 != sha256_json(matrix)
            or self.level != matrix.level
            or set(self.assignments) != {row.unit_id for row in matrix.rows}
            or self.folds != expected
        ):
            raise ValueError("Cluster input differs from its matrix. Repeat clustering.")


class Clusterer(Protocol):
    """Fit all rows in memory with deterministic membership and no model calls."""

    def cluster(self, matrix: FeatureMatrix, *, seed: int) -> ClusteringResult:
        """Return assignments for all rows, raising ValueError on an invalid fit."""
        ...


class ReviewConfig(ContractModel):
    """Size limits for draft samples and exhaustive review.

    Attributes:
        sample_size: Distinct views used per proposal, capped at cluster size.
        batch_size: Maximum membership verdicts per call, reduced for context limits.
    """

    sample_size: int = Field(default=32, ge=1, le=1024)
    batch_size: int = Field(default=16, ge=1, le=128)


class Description(ContractModel):
    """A hypothesis for one simulator, without a name or a task rubric.

    Attributes:
        description: How the observed tools and state could form a coherent environment.
        tools: Supported capabilities, empty for a tool-free environment.
        state: Observed or inferred state domains, relationships and transitions.
    """

    description: _Text
    tools: tuple[_Text, ...] = Field(max_length=128)
    state: tuple[_Text, ...] = Field(min_length=1, max_length=128)

    @model_validator(mode="after")
    def _safe(self) -> Self:
        """Reject accidental credential leakage in the description."""
        assert_secret_free(self)
        return self


class Verdict(ContractModel):
    """An explicit review decision with a link to its source request.

    Attributes:
        request_id: Original request under review.
        verdict: Compatibility, conflicting evidence or insufficient evidence.
        reason: Concrete tool or state evidence supporting this decision.
        proposal_index: Zero-based target when a split is accepted.
    """

    request_id: _ID
    verdict: Literal["accept", "reject", "uncertain"]
    reason: _Text
    proposal_index: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def _safe(self) -> Self:
        """Keep inadmissible requests out of proposed memberships."""
        if self.verdict != "accept" and self.proposal_index is not None:
            raise ValueError("Remove proposal_index from a non-accept verdict.")
        assert_secret_free(self)
        return self


class Verdicts(ContractModel):
    """One membership response including an answer for every input request.

    Attributes:
        verdicts: Explicit decisions, one per request.
    """

    verdicts: tuple[Verdict, ...] = Field(min_length=1)

    def check(self, request_ids: Iterable[str], proposals: int) -> None:
        """Refuse unrequested IDs, duplicate decisions and invalid split assignments."""
        expected = _unique(request_ids, "review input")
        if _unique((v.request_id for v in self.verdicts), "review verdict") != expected:
            raise ValueError("Review needs exactly one verdict per submitted request.")
        for verdict in self.verdicts:
            if verdict.verdict != "accept":
                continue
            index = verdict.proposal_index
            if (index is None and proposals > 1) or (index is not None and index >= proposals):
                raise ValueError("Select exactly one valid proposal_index per accepted request.")

    @model_validator(mode="after")
    def _aligned(self, info: ValidationInfo) -> Self:
        """Check a live response against its declared input during model validation."""
        if info.context is not None:
            self.check(
                (r["request_id"] for r in info.context["requests"]), len(info.context["proposals"])
            )
        return self


class Change(ContractModel):
    """A single mutually exclusive revision of one or more predicted clusters.

    Attributes:
        kind: Operation for the referenced clusters.
        cluster_ids: Opaque cluster identities consumed by the operation.
        proposals: Replacement descriptions, empty when rejecting entire clusters.
        reason: Evidence motivating the operation.
    """

    kind: Literal["split", "merge", "reject"]
    cluster_ids: tuple[ArtifactId, ...] = Field(min_length=1)
    proposals: tuple[Description, ...] = ()
    reason: _Text

    @model_validator(mode="after")
    def _shape(self) -> Self:
        """Reject ambiguous or vacuous reconstruction instructions."""
        n, m = len(_unique(self.cluster_ids, "cluster to change")), len(self.proposals)
        if (
            (self.kind == "split" and (n != 1 or m < 2))
            or (self.kind == "merge" and (n < 2 or m != 1))
            or (self.kind == "reject" and m)
            or len({sha256_json(p) for p in self.proposals}) != m
        ):
            raise ValueError("Invalid revision. Use disjoint clusters and distinct replacements.")
        assert_secret_free(self)
        return self


class Reconciliation(ContractModel):
    """One nonrecursive cross-cluster review of the proposed memberships.

    Attributes:
        changes: Proposed revisions. Omitted clusters keep their original proposal.
    """

    changes: tuple[Change, ...]

    def check(self, cluster_ids: Iterable[str]) -> None:
        """Ensure every modified proposal is known and modified at most once."""
        changed = _unique((c for item in self.changes for c in item.cluster_ids), "revised cluster")
        if not changed.issubset(cluster_ids):
            raise ValueError("Unknown cluster. Revise only the proposed cluster IDs.")

    @model_validator(mode="after")
    def _aligned(self, info: ValidationInfo) -> Self:
        """Validate model-generated revisions against the submitted cluster evidence."""
        if info.context is not None:
            self.check(c["cluster_id"] for c in info.context["clusters"])
        return self


class ViewRef(ContractModel):
    """An original analysis unit and the derived state used in a particular prompt.

    Attributes:
        request_id: Request visible to this reviewer.
        source_sha256: Original unit including conversation and leakage links.
        state_sha256: Digest of the exact rendered state the reviewer saw.
        state_bytes: UTF-8 size bound for reproducing the exact derived view.
        omissions: Paths compacted for this prompt, empty for complete views.
    """

    request_id: ArtifactId
    source_sha256: Sha256
    state_sha256: Sha256
    state_bytes: int = Field(ge=2)
    omissions: tuple[str, ...] = ()


class DraftBatch(ContractModel):
    """One sample batch and the proposed description it yielded.

    Attributes:
        views: Source and derived references in prompt order.
        proposal: Tool and state hypothesis for these requests.
    """

    views: tuple[ViewRef, ...] = Field(min_length=1)
    proposal: Description


class ClusterDraft(ContractModel):
    """Common environment description against which every member is reviewed.

    Attributes:
        cluster_id: Opaque original cluster.
        batches: Complete sample and its partial descriptions.
        proposal: Single description or synthesis of every partial description.
    """

    cluster_id: ArtifactId
    batches: tuple[DraftBatch, ...] = Field(min_length=1)
    proposal: Description

    @property
    def sample(self) -> tuple[ViewRef, ...]:
        """Return the full sample in presentation order."""
        return tuple(v for batch in self.batches for v in batch.views)


class ReviewBatch(ContractModel):
    """A batch of membership judgments sharing one set of possible proposals.

    Attributes:
        cluster_ids: Original cluster or clusters under reconciliation.
        views: Source references ordered as in the model's input.
        verdicts: Exactly one decision per request.
    """

    cluster_ids: tuple[ArtifactId, ...] = Field(min_length=1)
    views: tuple[ViewRef, ...] = Field(min_length=1)
    verdicts: tuple[Verdict, ...] = Field(min_length=1)


class EnvironmentFamily(ContractModel):
    """Members supported by a common simulator after final review.

    Attributes:
        family_id: Stable opaque identity derived from the approved membership.
        revision: Digest binding member evidence, decisions and proposed behavior.
        members: Accepted request IDs in stable order.
        cluster_ids: Predicted clusters on which this family is based.
        description: Final reviewed tool and state contract.
        singleton: Whether only one request supports this family.
    """

    family_id: ArtifactId
    revision: Sha256
    members: tuple[ArtifactId, ...] = Field(min_length=1)
    cluster_ids: tuple[ArtifactId, ...] = Field(min_length=1)
    description: Description
    singleton: bool

    @model_validator(mode="after")
    def _identity(self) -> Self:
        """Bind membership order and singleton warning to the family identity."""
        if (
            self.singleton != (len(self.members) == 1)
            or self.members != tuple(sorted(set(self.members)))
            or self.family_id != stable_id("family", list(self.members))
        ):
            raise ValueError("Family identity or singleton flag mismatch. Repeat review.")
        return self


def _collect(
    batches: tuple[ReviewBatch, ...], targets: dict[tuple[str, ...], int]
) -> dict[str, tuple[tuple[str, ...], ViewRef, Verdict]]:
    """Validate all responses by their exact inputs before assigning any requests."""
    index: dict[str, tuple[tuple[str, ...], ViewRef, Verdict]] = {}
    for batch in batches:
        target = targets.get(batch.cluster_ids)
        if not target:
            raise ValueError("Unknown batch target. Review the selected clusters.")
        Verdicts(verdicts=batch.verdicts).check((v.request_id for v in batch.views), target)
        refs = {v.request_id: v for v in batch.views}
        for v in batch.verdicts:
            if v.request_id in index:
                raise ValueError("Duplicate batch verdict. Review each request exactly once.")
            index[v.request_id] = (batch.cluster_ids, refs[v.request_id], v)
    return index


def _resolve(
    drafts: tuple[ClusterDraft, ...],
    batches: tuple[ReviewBatch, ...],
    reconciliation: Reconciliation,
    rechecks: tuple[ReviewBatch, ...],
) -> tuple[tuple[EnvironmentFamily, ...], tuple[Verdict, ...]]:
    """Resolve each accepted member against the final decision for its proposal.

    A split or merge requires exactly one further review for every affected
    acceptance. Excluded requests never get reassigned or reconsidered.
    """
    ids = _unique((d.cluster_id for d in drafts), "cluster draft")
    reconciliation.check(ids)
    initial = _collect(batches, {(key,): 1 for key in ids})
    descriptions: dict[tuple[str, ...], tuple[Description, ...]] = {
        (d.cluster_id,): (d.proposal,) for d in drafts
    }
    for draft in drafts:
        if len(draft.batches) == 1 and draft.proposal != draft.batches[0].proposal:
            raise ValueError("Draft differs from its evidence. Repeat review.")
        _unique((ref.request_id for ref in draft.sample), "sampled request")
        for ref in draft.sample:
            first = initial.get(ref.request_id)
            if (
                first is None
                or first[0] != (draft.cluster_id,)
                or first[1].source_sha256 != ref.source_sha256
            ):
                raise ValueError("Draft references another cluster's evidence. Repeat review.")
    updates = {}
    changes: dict[tuple[str, ...], int] = {}
    for change in reconciliation.changes:
        for key in change.cluster_ids:
            updates[key] = change
        if change.proposals:
            changes[change.cluster_ids] = len(change.proposals)
            descriptions[change.cluster_ids] = change.proposals
    checks = _collect(rechecks, changes)
    final: dict[str, Verdict] = {}
    members: dict[tuple[tuple[str, ...], int], list[str]] = defaultdict(list)
    for rid, (clusters, ref, verdict) in sorted(initial.items()):
        change = updates.get(clusters[0])
        if change is not None and verdict.verdict == "accept":
            if change.kind == "reject":
                verdict = Verdict(request_id=rid, verdict="reject", reason=change.reason)
            else:
                row = checks.get(rid)
                if (
                    row is None
                    or row[0] != change.cluster_ids
                    or row[1].source_sha256 != ref.source_sha256
                ):
                    raise ValueError("Missing or inconsistent membership recheck. Repeat review.")
                clusters, _, verdict = row
        elif rid in checks:
            raise ValueError("Unexpected membership recheck. Preserve the original verdict.")
        final[rid] = verdict
        if verdict.verdict == "accept":
            members[(clusters, verdict.proposal_index or 0)].append(rid)
    if set(checks) - set(initial) or any(
        initial[rid][0][0] not in checks[rid][0] for rid in checks
    ):
        raise ValueError("Unexpected request in a recheck. Review the selected clusters.")
    families = []
    for (clusters, i), requests in sorted(members.items()):
        description = descriptions[clusters][i]
        revision = sha256_json(
            {
                "cluster_ids": list(clusters),
                "proposal": description.model_dump(mode="json"),
                "members": [
                    [initial[rid][1].source_sha256, final[rid].model_dump(mode="json")]
                    for rid in requests
                ],
            }
        )
        families.append(
            EnvironmentFamily(
                family_id=stable_id("family", requests),
                revision=revision,
                members=tuple(requests),
                cluster_ids=clusters,
                description=description,
                singleton=len(requests) == 1,
            )
        )
    return tuple(families), tuple(final.values())


class FamilyReview(ContractModel):
    """Reproducible decisions and supporting evidence for a full request matrix.

    Attributes:
        config: Declared draft and membership batch limits.
        seed: Seed used for every proposal sample.
        random_fraction: Share selected randomly before greedy sampling.
        drafts: Proposed simulator description and exact sample per cluster.
        batches: Exhaustive first-pass review of original requests.
        reconciliation: Single bounded decision over all cluster evidence.
        rechecks: Only the accepted requests affected by a split or merge.
        families: Final, disjoint approved member sets.
        decisions: Final request verdicts in request ID order.
        unassigned: Explicit rejections and uncertainties in request ID order.
    """

    config: ReviewConfig
    seed: int
    random_fraction: _Probability
    drafts: tuple[ClusterDraft, ...] = Field(min_length=1)
    batches: tuple[ReviewBatch, ...] = Field(min_length=1)
    reconciliation: Reconciliation
    rechecks: tuple[ReviewBatch, ...]
    families: tuple[EnvironmentFamily, ...] = Field(min_length=1)
    decisions: tuple[Verdict, ...] = Field(min_length=1)
    unassigned: tuple[Verdict, ...]

    @classmethod
    def resolve(
        cls,
        config: ReviewConfig,
        seed: int,
        random_fraction: float,
        drafts: tuple[ClusterDraft, ...],
        batches: tuple[ReviewBatch, ...],
        reconciliation: Reconciliation,
        rechecks: tuple[ReviewBatch, ...],
    ) -> Self:
        """Combine model verdicts into approved families while keeping the audit trail."""
        families, decisions = _resolve(drafts, batches, reconciliation, rechecks)
        if not families:
            raise ValueError(
                "No approved environment family. Inspect the review and revise the inputs."
            )
        return cls(
            config=config,
            seed=seed,
            random_fraction=random_fraction,
            drafts=drafts,
            batches=batches,
            reconciliation=reconciliation,
            rechecks=rechecks,
            families=families,
            decisions=decisions,
            unassigned=tuple(v for v in decisions if v.verdict != "accept"),
        )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Require the reported membership and each final reason to follow from evidence."""
        families, decisions = _resolve(
            self.drafts, self.batches, self.reconciliation, self.rechecks
        )
        if (
            families != self.families
            or decisions != self.decisions
            or self.unassigned != tuple(v for v in decisions if v.verdict != "accept")
            or any(len(b.views) > self.config.batch_size for b in (*self.batches, *self.rechecks))
        ):
            raise ValueError("Saved families differ from membership verdicts. Repeat review.")
        return self

    def verify(self, views: Views, clustering: ClusteringResult) -> None:
        """Verify complete review, sample scope and exact original source identities."""
        by_id = request_index(views, clustering)
        actual = {
            ref.request_id: batch.cluster_ids[0] for batch in self.batches for ref in batch.views
        }
        if actual != clustering.assignments:
            raise ValueError("Review does not cover every original assignment. Repeat review.")
        groups = clustering.groups()
        for draft in self.drafts:
            pool = tuple(by_id[rid] for rid in groups[draft.cluster_id])
            expected = sample_views(pool, self.config.sample_size, self.seed, self.random_fraction)
            if tuple(v.request_id for v in expected) != tuple(r.request_id for r in draft.sample):
                raise ValueError("Review sample differs from the selected requests. Repeat review.")
        digests = {rid: sha256_json(view) for rid, view in by_id.items()}
        for batch in self.batches:
            for ref in batch.views:
                if digests[ref.request_id] != ref.source_sha256:
                    raise ValueError("Review source evidence changed. Repeat review.")


def request_index(views: Views, clustering: ClusteringResult) -> dict[str, EvidenceView]:
    """Verify the exact set of eligible units before dispatching a model call."""
    if (
        clustering.level != "request"
        or any(v.level != "request" or v.unit_id != v.request_id for v in views)
        or _unique((v.request_id for v in views), "review request") != set(clustering.assignments)
    ):
        raise ValueError("Provide one request view for every predicted request membership.")
    return {v.request_id: v for v in views}
