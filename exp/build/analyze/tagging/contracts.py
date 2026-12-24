"""Immutable vocabulary, sampling and score records for analysis."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, model_validator

from exp.build.analyze.base import Level
from exp.common.core.artifacts import (
    ArtifactId,
    ContractModel,
    Sha256,
    assert_key_secret_free,
    assert_prose_secret_free,
    assert_secret_free,
    sha256_json,
)

type Purpose = Literal["environment", "error"]
type BankMode = Literal["discover", "extend", "fixed"]
type Probability = Annotated[float, Field(ge=0.0, le=1.0, strict=True, allow_inf_nan=False)]


def _proposition(text: str) -> str:
    """Validate a single yes/no question while preserving its exact text."""
    assert_prose_secret_free(text)
    if not text.rstrip().endswith("?") or text.count("?") != 1 or not text.rstrip()[:-1].strip():
        raise ValueError("write one yes/no question ending in a question mark")
    return text


type QuestionText = Annotated[
    str, Field(min_length=2, max_length=512), AfterValidator(_proposition)
]


class Question(ContractModel):
    """One yes/no proposition with a stable column identity.

    Attributes:
        id: Identifier unique within the bank.
        text: Exact wording sent to the probability model.
        level: Evidence level to which this question applies.
        purpose: Environment compatibility or a mistake by the actor.
        family_id: Optional approved family restriction for error questions.
    """

    id: ArtifactId
    text: QuestionText
    level: Level
    purpose: Purpose
    family_id: ArtifactId | None = None

    @model_validator(mode="after")
    def _scope(self) -> Self:
        """Require a safe identifier and a valid evidence scope."""
        assert_key_secret_free(self.id)
        if self.purpose == "environment" and self.family_id is not None:
            raise ValueError("use family_id only for error questions after family review")
        return self


class QuestionBank(ContractModel):
    """Versioned and ordered list of propositions.

    Attributes:
        bank_id: The identity of the supplied or discovered bank.
        version: Positive integer revision of this particular column set.
        questions: Distinct questions, in scoring order. A scoped error bank can be empty.
    """

    bank_id: ArtifactId
    version: int = Field(ge=1, strict=True)
    questions: tuple[Question, ...]

    @model_validator(mode="after")
    def _unique(self) -> Self:
        """Reject repeated columns, even those applying at different levels."""
        if len({q.id for q in self.questions}) != len(self.questions):
            raise ValueError("provide distinct question IDs across all levels and purposes")
        assert_secret_free(self)
        return self

    @property
    def revision(self) -> str:
        """Identify exact text, scope, order and declared version."""
        return sha256_json(self)

    def select(self, purpose: Purpose, family_id: str | None = None) -> tuple[Question, ...]:
        """Return only the columns for one purpose and scope, preserving declaration order."""
        return tuple(q for q in self.questions if q.purpose == purpose and q.family_id == family_id)


class TaggingConfig(ContractModel):
    """Discovery and selection policy shared by all scoring passes.

    Attributes:
        mode: Discover by default. Fixed and extend require a supplied bank.
        bank: Explicit initial vocabulary, absent for discovery.
        seed: Reproducible draw and coverage tie breaker.
        author_size: Maximum distinct request views across one authoring pass.
        pilot_size: Independent maximum sample size for candidate evaluation.
        random_fraction: Random share of each sample, followed by structural coverage.
        environment_limit: Combined retained environment columns, including ancestors.
        shared_error_limit: Maximum discovered shared error questions.
        family_error_limit: Maximum additional questions per family. Zero disables additions.
        environment_multiplier: Maximum environment proposals per retained column.
        shared_error_multiplier: Maximum shared error proposals per retained question.
        family_error_multiplier: Maximum per-family proposals per retained question.
        threshold: Probabilities strictly above this boundary count as positive.
        min_prevalence: Minimum positive fraction for environment discovery, inclusive.
        max_prevalence: Maximum positive fraction for environment discovery, inclusive.
        min_spread: Minimum population standard deviation for environment discovery.
        ambiguity_band: Inclusive range defining ambiguous decision answers.
        max_ambiguous: Maximum ambiguous fraction in a qualifying pilot group.
        max_correlation: Absolute score correlation above which both groups must agree.
        top_k: Maximum number of strongest request-level error predictions to average.
        pilot_weight: Pilot contribution to error ranking. Remaining weight is author rating.
    """

    mode: BankMode = "discover"
    bank: QuestionBank | None = None
    seed: int = Field(default=0, ge=0, strict=True)
    author_size: int = Field(default=256, ge=1, strict=True)
    pilot_size: int = Field(default=256, ge=1, strict=True)
    random_fraction: Probability = 0.5
    environment_limit: int = Field(default=256, ge=1, strict=True)
    shared_error_limit: int = Field(default=32, ge=0, strict=True)
    family_error_limit: int = Field(default=32, ge=0, strict=True)
    environment_multiplier: int = Field(default=4, ge=1, strict=True)
    shared_error_multiplier: int = Field(default=4, ge=1, strict=True)
    family_error_multiplier: int = Field(default=2, ge=1, strict=True)
    threshold: Probability = 0.5
    min_prevalence: Probability = 0.05
    max_prevalence: Probability = 0.95
    min_spread: Probability = 0.10
    ambiguity_band: tuple[Probability, Probability] = (0.3, 0.7)
    max_ambiguous: Probability = 0.25
    max_correlation: Probability = 0.80
    top_k: int = Field(default=5, ge=1, strict=True)
    pilot_weight: Probability = 0.50

    @model_validator(mode="after")
    def _supported(self) -> Self:
        """Check settings before any author or decision client is invoked."""
        if self.ambiguity_band[0] > self.ambiguity_band[1]:
            raise ValueError("set ambiguity_band from its lower to upper probability")
        if self.min_prevalence > self.max_prevalence:
            raise ValueError("set min_prevalence at or below max_prevalence")
        if (self.mode == "discover") != (self.bank is None):
            raise ValueError("provide a question bank only for fixed or extend mode")
        if self.bank is not None and not self.bank.questions:
            raise ValueError("supply a nonempty bank or choose discover mode")
        if self.bank is not None and self.mode == "extend":
            for purpose, family in {(q.purpose, q.family_id) for q in self.bank.questions}:
                limit, _ = self.limits(purpose, family)
                if len(self.bank.select(purpose, family)) > limit:
                    raise ValueError(
                        f"supplied {purpose} questions exceed the extension cap, raise the "
                        "applicable limit or use fixed mode"
                    )
        return self

    def limits(self, purpose: Purpose, family_id: str | None) -> tuple[int, int]:
        """Return the retained column cap and proposal cap for one discovery scope."""
        if purpose == "environment":
            cap, multiplier = self.environment_limit, self.environment_multiplier
        elif family_id is None:
            cap, multiplier = self.shared_error_limit, self.shared_error_multiplier
        else:
            cap, multiplier = self.family_error_limit, self.family_error_multiplier
        return cap, cap * multiplier


class Sample(ContractModel):
    """Ordered evidence used for one reproducible draw.

    Attributes:
        requested: Desired distinct sample count.
        random_ids: Seeded uniform request identities in draw order.
        diversity_ids: Additional request identities in greedy coverage order.
        group_ids: Leakage group per sampled request in concatenated order.
    """

    requested: int
    random_ids: tuple[ArtifactId, ...]
    diversity_ids: tuple[ArtifactId, ...]
    group_ids: tuple[ArtifactId, ...]

    @property
    def request_ids(self) -> tuple[str, ...]:
        """Expose the complete sample in the order supplied to the models."""
        return self.random_ids + self.diversity_ids

    @property
    def shortfall(self) -> int:
        """Report unfilled places for small datasets without padded examples."""
        return self.requested - len(self.group_ids)

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        """Ensure one group per distinct sampled request."""
        ids = self.request_ids
        if len(ids) != len(set(ids)) or len(ids) != len(self.group_ids) or self.shortfall < 0:
            raise ValueError("invalid sample membership, repeat question discovery")
        return self


class Samples(ContractModel):
    """The author and pilot samples with explicit leakage and duplicate counts.

    Attributes:
        author: Sample shown to the author.
        pilot: Sample scored during selection.
        group_overlap: Number of pilot requests sharing a group with an author example.
        request_overlap: Number of pilot requests also shown to the author.
    """

    author: Sample
    pilot: Sample
    group_overlap: int
    request_overlap: int

    @model_validator(mode="after")
    def _counts(self) -> Self:
        """Check the reported overlap against the exact enrolled evidence."""
        groups = set(self.author.group_ids)
        if self.group_overlap != sum(
            g in groups for g in self.pilot.group_ids
        ) or self.request_overlap != len(
            set(self.author.request_ids).intersection(self.pilot.request_ids)
        ):
            raise ValueError("Sample overlap differs from selected requests. Repeat discovery.")
        return self


class Ratings(ContractModel):
    """An error question author's independent assessment of a possible actor mistake.

    Attributes:
        severity: Consequence if the actor makes this mistake.
        plausibility: How realistically the actor could make this mistake.
        training_value: Potential benefit of practicing an alternative behavior.
    """

    severity: Probability
    plausibility: Probability
    training_value: Probability

    @property
    def mean(self) -> float:
        """Compute the equally weighted author assessment."""
        return (self.severity + self.plausibility + self.training_value) / 3


class Candidate(ContractModel):
    """One distinct proposed question before empirical screening.

    Attributes:
        question: Scoped proposition with its generated identity.
        ratings: Required only for actor errors.
    """

    question: Question
    ratings: Ratings | None = None

    @model_validator(mode="after")
    def _ratings(self) -> Self:
        """Collect exactly the required ratings for each purpose."""
        if (self.question.purpose == "error") != (self.ratings is not None):
            raise ValueError("provide severity, plausibility and training value only for errors")
        return self


class GroupMetrics(ContractModel):
    """Measurements for one candidate in one pilot group.

    Attributes:
        count: Number of applicable scored requests.
        prevalence: Fraction of positive answers.
        spread: Population standard deviation.
        ambiguous: Fraction inside the ambiguous interval.
        failure: First failed check, absent when the candidate passes this group.
        score: Combined environment ranking score. Zero for failures and actor questions.
    """

    count: int = Field(ge=1)
    prevalence: Probability
    spread: Probability
    ambiguous: Probability
    failure: Literal["prevalence", "spread", "ambiguity"] | None
    score: Probability


class CandidateScore(ContractModel):
    """Selection evidence saved per candidate, including rejected candidates.

    Attributes:
        candidate: Question, exact text and any author ratings.
        random: Metrics over the uniform draw, absent if no applicable rows.
        diversity: Metrics over the additional coverage draw, absent if no applicable rows.
        pilot_evidence: Mean of strongest per-request error predictions when available.
        llm_assessment: Mean author rating for error questions.
        score: Final ranking score before redundancy or the limit.
        reason: Selection or rejection reason.
        redundant_with: Retained equivalent or correlated question, when present.
    """

    candidate: Candidate
    random: GroupMetrics | None
    diversity: GroupMetrics | None
    pilot_evidence: Probability | None
    llm_assessment: Probability | None
    score: Probability
    reason: Literal["kept", "unscored", "screening", "correlated", "equivalent", "limit"]
    redundant_with: ArtifactId | None = None


class ScoreRow(ContractModel):
    """One declaration-level row of probabilities bound to its actual decision input.

    Attributes:
        unit_id: Exact identity of the evidence scored.
        request_id: Request identity, or the initial request for conversation setup.
        level: Unit type to which the questions apply.
        question_ids: Ordered columns for the given level.
        values: Complete probabilities in matching order.
        evidence_sha256: Digest of the exact rendered evidence sent to the decision model.
    """

    unit_id: ArtifactId
    request_id: ArtifactId
    level: Level
    question_ids: tuple[ArtifactId, ...] = Field(min_length=1)
    values: tuple[Probability, ...]
    evidence_sha256: Sha256

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        """Require one probability per distinct column."""
        if len(set(self.question_ids)) != len(self.question_ids) or len(self.values) != len(
            self.question_ids
        ):
            raise ValueError("misaligned decision scores, score every column exactly once")
        return self


class TaggingResult(ContractModel):
    """Complete output for one model-scored scope.

    Attributes:
        purpose: Environment or error evidence.
        family_id: Present only on family-specific error banks.
        bank: Effective retained questions for this scope.
        samples: Absent when scoring fixed questions without discovery.
        selection: Per-candidate measurements and dispositions in authoring order.
        pilot_scores: Original decision rows before selection and per-request aggregation.
        scores: Original per-unit probabilities, including individual child predictions.
        vectors: Vectors keyed by evidence ID. Environment request rows include
            inherited conversation scores before the request's own columns.
        unmatched: Request references with no positive matching fixed environment feature.
    """

    purpose: Purpose
    family_id: ArtifactId | None = None
    bank: QuestionBank
    samples: Samples | None = None
    selection: tuple[CandidateScore, ...] = ()
    pilot_scores: tuple[ScoreRow, ...] = ()
    scores: tuple[ScoreRow, ...] = ()
    vectors: dict[ArtifactId, tuple[Probability, ...]] = Field(default_factory=dict)
    unmatched: tuple[ArtifactId, ...] = ()

    @property
    def active_count(self) -> int:
        """Return the number of retained questions for this scope."""
        return len(self.bank.questions)

    @model_validator(mode="after")
    def _aligned(self) -> Self:
        """Check that score columns and selected questions belong to this exact bank."""
        if self.bank.select(self.purpose, self.family_id) != self.bank.questions:
            raise ValueError("question scope differs from output, repeat tagging")
        if self.samples is None and (self.selection or self.pilot_scores):
            raise ValueError("Missing discovery sample. Repeat question selection.")
        retained = {q.id: q for q in self.bank.questions}
        proposed: dict[str, Question] = {}
        for outcome in self.selection:
            q = outcome.candidate.question
            if (
                q.id in proposed
                or q.family_id != self.family_id
                or q.purpose != self.purpose
                or (outcome.reason == "kept") != (retained.get(q.id) == q)
            ):
                raise ValueError("Question selection differs from the bank. Repeat tagging.")
            proposed[q.id] = q
        if self.pilot_scores:
            candidates = {**retained, **proposed}
            for pilot_row in self.pilot_scores:
                if any(
                    key not in candidates or candidates[key].level != pilot_row.level
                    for key in pilot_row.question_ids
                ):
                    raise ValueError("Unknown pilot column. Repeat discovery.")
        by_level = {
            level: tuple(q.id for q in self.bank.questions if q.level == level)
            for level in {q.level for q in self.bank.questions}
        }
        seen: set[str] = set()
        for row in self.scores:
            if row.unit_id in seen or row.question_ids != by_level.get(row.level):
                raise ValueError("duplicate or misaligned tag row, repeat tagging")
            seen.add(row.unit_id)
            if self.vectors.get(row.unit_id, ())[-len(row.values) :] != row.values:
                raise ValueError("tag vector differs from its underlying scores, repeat tagging")
        return self
