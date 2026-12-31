"""Verify and resolve exact grounding outputs without invoking any models."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable

from exp.build.analyze.contracts import Analysis
from exp.build.ground.construction import Candidate, attach, construct_family
from exp.build.ground.contracts import (
    EnvironmentRef,
    EnvironmentSet,
    FamilyOutcome,
    FamilyRef,
    FidelityReview,
    GroundBinding,
    GroundedEnvironment,
    GroundReport,
    SamplingEvidence,
    TransitionReader,
)
from exp.build.ground.review import decide_family
from exp.build.ground.session import cached_candidates, remember_candidates
from exp.build.ground.transitions import TransitionWriter
from exp.build.ground.world.compiler import should_compile
from exp.common.core.artifacts import ArtifactInput, sha256_json, stable_id


def select_families(analysis: Analysis, ids: tuple[str, ...]) -> tuple[FamilyRef, ...]:
    """Return only known, distinct families in canonical approval order."""
    selected = set(ids)
    refs = tuple(
        FamilyRef(family_id=f.family_id, revision=f.revision)
        for f in analysis.approved_families
        if not selected or f.family_id in selected
    )
    if not refs or (ids and len(refs) != len(ids)):
        raise ValueError("Select unique approved family IDs from the exact analysis.")
    return refs


def candidates(
    analysis: Analysis, binding: GroundBinding, *, index: TransitionWriter | None = None
) -> tuple[Candidate, ...]:
    """Construct the same set of private worlds during preview, execution and verification."""
    if binding.families != select_families(analysis, tuple(r.family_id for r in binding.families)):
        raise ValueError("Family revisions differ. Restore the original approval.")
    # Only an authorized execution may stream the original histories into SQLite.
    if index is None and (cached := cached_candidates(analysis, binding)) is not None:
        return cached
    vocabulary = analysis.state_vocabulary
    result = tuple(
        construct_family(
            analysis.family_evidence(f.family_id, revision=f.revision),
            binding,
            vocabulary=vocabulary,
            index=index,
        )
        for f in binding.families
    )
    remember_candidates(analysis, binding, result)
    return result


def report_for(
    outcomes: tuple[FamilyOutcome, ...], spent: float, reused: int, family_spend: dict[str, float]
) -> GroundReport:
    """Count every family and member regardless of review or admission."""
    counts = Counter(s.status for o in outcomes for s in o.member_support)
    usable = sum(o.status == "usable" for o in outcomes)
    if (
        set(family_spend) != {o.family_ref.family_id for o in outcomes}
        or any(v < 0 or not math.isfinite(v) for v in family_spend.values())
        or math.fsum(family_spend.values()) > spent + 1e-12
    ):
        raise ValueError("Grounding costs disagree. Restore verified evidence.")
    return GroundReport(
        families=len(outcomes),
        usable=usable,
        excluded=len(outcomes) - usable,
        requests=counts.total(),
        supported=counts["supported"],
        unsupported=counts["unsupported"],
        uncertain=counts["uncertain"],
        review_mode=outcomes[0].review_mode,
        reviews={o.family_ref.family_id: o.review.status for o in outcomes},
        coverage={o.family_ref.family_id: o.coverage for o in outcomes},
        spent_usd=spent,
        family_spend_usd=family_spend,
        other_spend_usd=max(0.0, spent - math.fsum(family_spend.values())),
        reused_calls=reused,
    )


def set_reference(
    upstream: ArtifactInput, binding: GroundBinding, outcomes: tuple[FamilyOutcome, ...]
) -> ArtifactInput:
    """Bind the selected set and outcomes independently of execution costs."""
    return ArtifactInput(
        artifact_id=stable_id("worlds", [f.family_id for f in binding.families]),
        sha256=sha256_json(
            [upstream.sha256, sha256_json(binding), [sha256_json(o) for o in outcomes]]
        ),
    )


def compiler_exclusion(binding: GroundBinding, candidate: Candidate) -> FamilyOutcome:
    """Record a failed generation without publishing or reviewing an uncompiled simulator."""
    if not should_compile(binding, candidate):
        raise ValueError("Unexpected compiler failure. Restore verified grounding.")
    review = FidelityReview(
        candidate=None,
        status="compiler_failed",
        reason="compiler_output_invalid",
        probes=(),
        replays=(),
        uncovered=candidate.uncovered,
        revision=sha256_json(
            [
                "compiler_failed",
                sha256_json(candidate.family),
                sha256_json(binding.compiler),
                binding.gateway_sha256,
                binding.seed,
            ]
        ),
    )
    return FamilyOutcome(
        family_ref=candidate.family,
        reason=review.reason,
        status="excluded",
        member_support=candidate.support,
        coverage=candidate.coverage,
        review_mode=binding.review_mode,
        review=review,
        environment=None,
    )


def verify_output(
    output: EnvironmentSet, analysis: Analysis, *, index: TransitionWriter | None = None
) -> tuple[Candidate, ...]:
    """Recompile each family once and check all decisions, revisions and accounting."""
    upstream = analysis.checkpoint
    outcomes = output.outcomes
    report = output.report
    if (
        output.inputs != (upstream,)
        or tuple(o.family_ref for o in outcomes) != output.binding.families
        or output.set_ref != set_reference(upstream, output.binding, outcomes)
        or not report.usable
        or report
        != report_for(outcomes, report.spent_usd, report.reused_calls, report.family_spend_usd)
        or report.reused_calls
        > sum(len(o.review.replays) + (2 if o.compilation else 0) for o in outcomes)
    ):
        raise ValueError("Grounding evidence differs from its set. Restore a verified bundle.")
    compiled = []
    for base, outcome in zip(
        candidates(analysis, output.binding, index=index), outcomes, strict=True
    ):
        if outcome.review.status == "compiler_failed":
            candidate = base
            expected = compiler_exclusion(output.binding, base)
        else:
            candidate = attach(base, outcome.compilation)
            expected = decide_family(output.binding, candidate, outcome.review.replays)
        if outcome != expected:
            raise ValueError("Grounded world differs from recorded evidence. Restore the set.")
        compiled.append(candidate)
    return tuple(compiled)


class GroundingSnapshot:
    """Serve immutable world bindings from one verified pair of adjacent stage outputs."""

    def __init__(
        self,
        reference: ArtifactInput,
        output: EnvironmentSet,
        analysis: Analysis,
        *,
        open_index: Callable[[], TransitionReader | None] | None = None,
    ) -> None:
        """Verify all derived evidence and index eligible environments."""
        verify_output(output, analysis)
        outcomes = output.outcomes
        report = output.report
        self.checkpoint = reference
        self.set_ref = output.set_ref
        self._outcomes = outcomes
        self._report = report
        self._analysis = analysis
        self._open_index = open_index
        self._worlds = {o.environment.ref: o for o in outcomes if o.environment}
        self.usable_environments = tuple(self._worlds)

    @property
    def outcomes(self) -> tuple[FamilyOutcome, ...]:
        """Return private diagnostics in selected family order."""
        return tuple(o.model_copy(deep=True) for o in self._outcomes)

    @property
    def report(self) -> GroundReport:
        """Return a detached cost and coverage receipt."""
        return self._report.model_copy(deep=True)

    def _require(self, ref: EnvironmentRef) -> FamilyOutcome:
        """Refuse wrong revisions, unknown IDs and excluded worlds."""
        outcome = self._worlds.get(ref)
        if outcome is None:
            raise ValueError(
                "Unknown or unavailable environment revision. Select a usable reference."
            )
        return outcome

    def environment(self, ref: EnvironmentRef) -> GroundedEnvironment:
        """Return an independent copy of the exact selected simulator."""
        world = self._require(ref).environment
        assert world is not None
        return world.model_copy(deep=True)

    def transition_index(self) -> TransitionReader | None:
        """Read an existing derived index on demand without creating files."""
        return self._open_index() if self._open_index else None

    def sampling_evidence(self, ref: EnvironmentRef) -> SamplingEvidence:
        """Resolve only supported members while preserving original order and incident evidence."""
        members = self._require(ref).member_support
        ids = {s.request_id for s in members if s.status == "supported"}
        family = self._analysis.family_evidence(ref.family_id, revision=ref.family_ref.revision)
        return SamplingEvidence(
            environment_ref=ref,
            requests=tuple(r for r in family.requests if r.request_id in ids),
            capabilities=family.capabilities,
        )

    def review(self, family_ref: FamilyRef) -> FidelityReview:
        """Return the review of the specified family, even if excluded."""
        for outcome in self._outcomes:
            if outcome.family_ref == family_ref:
                return outcome.review.model_copy(deep=True)
        raise ValueError("Unknown family revision. Select an outcome in this grounding set.")
