"""Build independently reusable environment and actor-error matrices over prepared views."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from exp.build.analyze.base import AnalysisModels, Views
from exp.build.analyze.tagging.authoring import (
    CHAT_ROLES,
    author_batches,
    propose_questions,
    select_errors,
)
from exp.build.analyze.tagging.contracts import (
    CandidateScore,
    Purpose,
    Question,
    QuestionBank,
    ScoreRow,
    TaggingConfig,
    TaggingResult,
)
from exp.build.analyze.tagging.estimates import (
    DECISION_ROLES,
    batch_sizes,
    estimate_tagging,
    fixed_input_bytes,
)
from exp.build.analyze.tagging.sampling import discovery_samples, pilot_views
from exp.build.analyze.tagging.scoring import aligned_vectors, request_scores, score_views
from exp.build.analyze.tagging.selection import (
    ranked_questions,
    score_candidates,
    select_environment,
)
from exp.common.core.artifacts import stable_id

__all__ = [
    "CHAT_ROLES",
    "DECISION_ROLES",
    "batch_sizes",
    "estimate_tagging",
    "fixed_input_bytes",
    "tag_environment",
    "tag_errors",
    "verify_discovery",
]


def _effective_bank(
    base: QuestionBank | None,
    purpose: Purpose,
    family_id: str | None,
    supplied: tuple[Question, ...],
    selection: Sequence[CandidateScore],
) -> QuestionBank:
    """Derive a scope-specific immutable revision while preserving supplied column order."""
    additions = ranked_questions(selection)
    if base:
        bank_id = base.bank_id
        version = base.version + bool(additions)
    else:
        bank_id = stable_id(
            "bank", [purpose, family_id, [q.model_dump(mode="json") for q in additions]]
        )
        version = 1
    return QuestionBank(bank_id=bank_id, version=version, questions=supplied + additions)


def _pilot_questions(
    purpose: Purpose, supplied: tuple[Question, ...], proposed: tuple[Question, ...]
) -> tuple[Question, ...]:
    """Include supplied environment features in the correlation test for additions."""
    return supplied + proposed if purpose == "environment" and proposed else proposed


def verify_discovery(
    result: TaggingResult, views: Views, config: TaggingConfig
) -> tuple[Question, ...]:
    """Recreate the enrolled evidence, retained bank and ordered pilot columns."""
    purpose, family = result.purpose, result.family_id
    supplied = config.bank.select(purpose, family) if config.bank else ()
    cap, _ = config.limits(purpose, family)
    discover = config.mode != "fixed" and cap > len(supplied)
    samples = discovery_samples(views, config) if discover else None
    if result.samples != samples or result.bank != _effective_bank(
        config.bank, purpose, family, supplied, result.selection
    ):
        raise ValueError("Discovery sample or question bank changed. Restore verified evidence.")
    return _pilot_questions(
        purpose, supplied, tuple(s.candidate.question for s in result.selection)
    )


def _tag(
    views: Views,
    config: TaggingConfig,
    models: AnalysisModels,
    purpose: Purpose,
    *,
    family_id: str | None = None,
    shared: Sequence[Question] = (),
) -> TaggingResult:
    """Screen one scope and reassemble each full-corpus row from the frozen columns."""
    supplied = config.bank.select(purpose, family_id) if config.bank else ()
    cap, limit = config.limits(purpose, family_id)
    samples = None
    selection: tuple[CandidateScore, ...] = ()
    pilot_scores: tuple[ScoreRow, ...] = ()
    requests = {v.request_id: v for v in views if v.level == "request"}
    if not requests or len({v.unit_id for v in views}) != len(views):
        raise ValueError("Supply one evidence view per distinct unit and at least one request.")
    if config.mode != "fixed" and cap > len(supplied):
        samples = discovery_samples(views, config)
        examples = tuple(requests[key] for key in samples.author.request_ids)
        retained = (*supplied, *shared)
        batches = author_batches(examples, purpose, family_id, retained, limit, models)
        candidates = propose_questions(
            models, batches, purpose=purpose, family_id=family_id, retained=retained
        )
        pilot = pilot_views(views, samples.pilot)
        asked = _pilot_questions(purpose, supplied, tuple(c.question for c in candidates))
        pilot_role = "discovery.pilot" if purpose == "environment" else "errors.pilot"
        pilot_scores = score_views(pilot, asked, models, role=pilot_role)
        answers = request_scores(pilot, pilot_scores)
        measured = score_candidates(candidates, answers, samples.pilot, config)
        if purpose == "environment":
            selection = select_environment(
                measured, answers, samples.pilot, config, supplied=supplied
            )
        else:
            selection = select_errors(measured, models, cap=cap - len(supplied), retained=retained)
    bank = _effective_bank(config.bank, purpose, family_id, supplied, selection)
    environment = purpose == "environment"
    if environment and not any(q.level in ("conversation", "request") for q in bank.questions):
        reasons = dict(Counter(s.reason for s in selection))
        random_failures = dict(
            Counter(s.random.failure for s in selection if s.random and s.random.failure)
        )
        diversity_failures = dict(
            Counter(s.diversity.failure for s in selection if s.diversity and s.diversity.failure)
        )
        raise ValueError(
            f"No eligible environment features from {len(selection)} candidates. "
            f"Pilot results: {reasons}, random: {random_failures}, "
            f"diversity: {diversity_failures}. "
            "Check the sample and thresholds or supply a fixed conversation or request bank."
        )
    rows = score_views(
        views, bank.questions, models, role="tagging.environment" if environment else "errors.score"
    )
    vectors = aligned_vectors(views, rows, environment=environment)
    unmatched = ()
    if environment and config.mode == "fixed":
        unmatched = tuple(
            key for key in requests if all(v <= config.threshold for v in vectors[key])
        )
    return TaggingResult(
        purpose=purpose,
        family_id=family_id,
        bank=bank,
        samples=samples,
        selection=selection,
        pilot_scores=pilot_scores,
        scores=rows,
        vectors=vectors,
        unmatched=unmatched,
    )


def tag_environment(views: Views, config: TaggingConfig, models: AnalysisModels) -> TaggingResult:
    """Score complete request vectors for unsupervised environment clustering.

    Args:
        views: Whole-corpus prepared evidence with shared conversation setup.
        config: Discovery policy or explicitly supplied fixed or extend bank.
        models: Caller-owned Experiential bindings for authoring and decisions.

    Returns:
        Typed scores and eligibility diagnostics in stable column order.

    Raises:
        ValueError: Discovery found no usable bank, scoring failed or evidence is incomplete.
    """
    return _tag(views, config, models, "environment")


def tag_errors(
    views: Views,
    config: TaggingConfig,
    models: AnalysisModels,
    *,
    family_id: str | None = None,
    shared: TaggingResult | None = None,
) -> TaggingResult:
    """Score a separate shared or family-specific actor mistake bank.

    Args:
        views: All requests for shared scoring, or only approved members for a family.
        config: Sampling, discovery and ranking settings.
        models: Caller-owned Experiential bindings.
        family_id: Opaque reviewed family ID, omitted on the initial shared pass.
        shared: Global error result, required for family-specific authoring.

    Returns:
        Full per-level error evidence, possibly empty in a scope. An approved
        family needs at least one usable question across both scopes.

    Raises:
        ValueError: A shared result is missing or bound incorrectly, or scoring fails.
    """
    if (family_id is None) != (shared is None) or (
        shared and (shared.purpose != "error" or shared.family_id is not None)
    ):
        raise ValueError("Supply the shared actor error result only when scoring a family.")
    return _tag(
        views,
        config,
        models,
        "error",
        family_id=family_id,
        shared=shared.bank.questions if shared else (),
    )
