"""Measure proposals on two pilot samples and select reusable feature columns."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean

import numpy as np
import numpy.typing as npt

from exp.build.analyze.tagging.contracts import (
    Candidate,
    CandidateScore,
    GroupMetrics,
    Question,
    Sample,
    TaggingConfig,
)

type PilotAnswers = Mapping[str, Mapping[str, float]]


def _entropy(rate: float) -> float:
    """Return binary entropy in bits with the continuous endpoint convention."""
    if rate <= 0 or rate >= 1:
        return 0.0
    return -rate * math.log2(rate) - (1 - rate) * math.log2(1 - rate)


def group_metrics(
    values: Sequence[float], config: TaggingConfig, *, error: bool = False
) -> GroupMetrics | None:
    """Measure one proposition on either the random or diversity pilot draw.

    Args:
        values: One probability per applicable request in that draw.
        config: Thresholds for answerability and environment variation.
        error: Retain answerable error questions even if the pilot saw no positive case.

    Returns:
        Metrics or None when the draw contained no applicable units.
    """
    if not values:
        return None
    scores = np.asarray(values, dtype=np.float64)
    if not np.all((scores >= 0) & (scores <= 1)):
        raise ValueError("Invalid probability. Score the question again with values in [0, 1].")
    prevalence = float((scores > config.threshold).mean())
    spread = float(scores.std())
    low, high = config.ambiguity_band
    ambiguous = float(((scores >= low) & (scores <= high)).mean())
    reason = None
    if not error and not config.min_prevalence <= prevalence <= config.max_prevalence:
        reason = "prevalence"
    elif (
        not error
        and spread < config.min_spread
        and not math.isclose(spread, config.min_spread, rel_tol=1e-14)
    ):
        reason = "spread"
    elif ambiguous > config.max_ambiguous:
        reason = "ambiguity"
    return GroupMetrics(
        count=len(values),
        prevalence=prevalence,
        spread=spread,
        ambiguous=ambiguous,
        failure=reason,
        score=0.0 if error or reason else _entropy(prevalence) * (1 - ambiguous),
    )


def score_candidates(
    proposals: Sequence[Candidate],
    answers: PilotAnswers,
    pilot: Sample,
    config: TaggingConfig,
) -> tuple[CandidateScore, ...]:
    """Rank candidates without modifying the underlying decision probabilities.

    Args:
        proposals: Authored questions with optional error ratings, in declaration order.
        answers: Per-question probabilities keyed by pilot request, after child aggregation.
        pilot: Assignment of distinct request IDs to the two pilot samples.
        config: Screening and ranking settings.

    Returns:
        Ordered candidate records. Questions must pass every applicable check
        together in at least one group. The retained candidates can then
        undergo redundancy screening and limits.
    """
    records: list[CandidateScore] = []
    for proposed in proposals:
        column = answers.get(proposed.question.id, {})
        random_values = [column[r] for r in pilot.random_ids if r in column]
        diverse_values = [column[r] for r in pilot.diversity_ids if r in column]
        error = proposed.ratings is not None
        random = group_metrics(random_values, config, error=error)
        diversity = group_metrics(diverse_values, config, error=error)
        eligible = any(group and group.failure is None for group in (random, diversity))
        observed = assessment = None
        if proposed.ratings is None:
            a = random.score if random else 0.0
            b = diversity.score if diversity else 0.0
            score = 0.75 * max(a, b) + 0.25 * min(a, b)
        else:
            top = sorted(random_values + diverse_values, reverse=True)[: config.top_k]
            assessment = proposed.ratings.mean
            if top:
                observed = fmean(top)
                score = config.pilot_weight * observed + (1 - config.pilot_weight) * assessment
            else:
                # No targets at this level means there is no answerability statistic.
                score = 0.0
        records.append(
            CandidateScore(
                candidate=proposed,
                random=random,
                diversity=diversity,
                pilot_evidence=observed,
                llm_assessment=assessment,
                score=score,
                reason="kept" if eligible else "screening" if random or diversity else "unscored",
            )
        )
    return tuple(records)


def ranked_questions(scores: Sequence[CandidateScore]) -> tuple[Question, ...]:
    """Keep the best qualifying columns first with stable author order for tied ranks."""
    return tuple(
        item.candidate.question
        for item in sorted(scores, key=lambda s: -s.score)
        if item.reason == "kept"
    )


def _center(rows: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Normalize rows to unit length and mark constants with a zero vector."""
    rows -= rows.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.divide(rows, norm, out=np.zeros_like(rows), where=norm > 0)


def _redundant(
    ordered: Sequence[Question], answers: PilotAnswers, requests: Sequence[str], limit: float
) -> npt.NDArray[np.bool_]:
    """Identify high absolute Pearson correlations only on shared, varying observations.

    Group columns with identical support, typically one group per hierarchy
    level, to evaluate all their correlations in a single matrix product.
    Undefined correlations provide no evidence of redundancy.
    """
    result = np.zeros((len(ordered), len(ordered)), dtype=np.bool_)
    supports: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, q in enumerate(ordered):
        column = answers.get(q.id, {})
        supports[tuple(r for r in requests if r in column)].append(i)

    def normalized(indices: list[int], ids: list[str]) -> npt.NDArray[np.float64]:
        """Preserve the shared request order in all compared columns."""
        data = np.array(
            [[answers[ordered[i].id][key] for key in ids] for i in indices], dtype=np.float64
        )
        data[np.ptp(data, axis=1) == 0] = 0
        return _center(data)

    groups = tuple(supports.items())
    for i, (left, indices) in enumerate(groups):
        for right, others in groups[: i + 1]:
            shared = sorted(set(left).intersection(right))
            if len(shared) < 2:
                continue
            lhs = normalized(indices, shared)
            rhs = lhs if left == right else normalized(others, shared)
            correlation = np.abs(lhs @ rhs.T)
            # Ignore floating-point noise at a strictly exclusive cutoff.
            mask = (correlation > limit) & ~np.isclose(correlation, limit, rtol=0, atol=1e-14)
            result[np.ix_(indices, others)] = mask
            result[np.ix_(others, indices)] = mask.T
    return result


def select_environment(
    scores: Sequence[CandidateScore],
    answers: PilotAnswers,
    pilot: Sample,
    config: TaggingConfig,
    *,
    supplied: Sequence[Question] = (),
) -> tuple[CandidateScore, ...]:
    """Retain useful environment questions without eliminating a rare distinguishing feature.

    Args:
        scores: Ranked candidate evidence from score_candidates.
        answers: Measured pilot columns, including any supplied questions.
        pilot: Separate request identities for the two measurements.
        config: Combined feature cap and redundancy cutoff.
        supplied: Supplied questions that keep their original places.

    Returns:
        Author-order evidence with final verdicts and retained duplicate references.
    """
    ordered = (*supplied, *ranked_questions(scores))
    matrix = _redundant(ordered, answers, pilot.random_ids, config.max_correlation)
    matrix &= _redundant(ordered, answers, pilot.diversity_ids, config.max_correlation)
    kept = list(range(len(supplied)))
    updates = {}
    for index in range(len(supplied), len(ordered)):
        other = next((j for j in kept if matrix[index, j]), None)
        if other is not None:
            updates[ordered[index].id] = {
                "reason": "correlated",
                "redundant_with": ordered[other].id,
            }
        elif len(kept) >= config.environment_limit:
            updates[ordered[index].id] = {"reason": "limit"}
        else:
            kept.append(index)
    return tuple(s.model_copy(update=updates.get(s.candidate.question.id, {})) for s in scores)
