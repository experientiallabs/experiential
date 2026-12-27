"""Encode state probabilities and aggregate them without expanding histories."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable

from exp.build.analyze.contracts import StateDecision
from exp.build.analyze.state.contracts import (
    ComponentSummary,
    StateBatch,
    StateSummary,
    StateVocabulary,
)


def decision(
    vocabulary: StateVocabulary,
    key: str,
    scores: dict[str, float],
    threshold: float,
    *,
    ambiguity: tuple[float, float] | None = None,
    followups: tuple[StateBatch, ...] = (),
) -> StateDecision:
    """Interpret only actually observed answers, preserving routing across offline trials."""
    expected = set(vocabulary.level_questions(1))
    active = vocabulary.active_parents(scores)
    for level in range(2, vocabulary.depth + 1):
        ids = tuple(vocabulary.level_questions(level, active))
        batch = followups[level - 2] if level - 2 < len(followups) else None
        if (ids and not batch) or (batch and (batch.level != level or batch.component_ids != ids)):
            raise ValueError("State follow-ups differ from the routed question bank.")
        expected.update(ids)
    if scores.keys() != expected or len(followups) >= vocabulary.depth:
        raise ValueError("State scores differ from the question bank. Rebuild analysis.")
    negative = None
    if ambiguity is not None:
        low, high = ambiguity
        if not 0 <= low <= high <= 1:
            raise ValueError("Supply an ordered ambiguity range inside [0, 1].")
        negative = tuple(sorted(k for k, v in scores.items() if v < low))
        positive = tuple(sorted(k for k, v in scores.items() if v > high))
    else:
        positive = tuple(sorted(k for k, v in scores.items() if v >= threshold))
    return StateDecision(
        evidence_sha256=key,
        probabilities=scores,
        tags=positive,
        negative_tags=negative,
        followups=followups,
    )


def summarize(vocabulary: StateVocabulary, states: Iterable[StateDecision | None]) -> StateSummary:
    """Separate branches never visited from scored but uncertain answers."""
    values: dict[str, list[float]] = defaultdict(list)
    positives: Counter[str] = Counter()
    negatives: Counter[str] = Counter()
    scored = total = 0
    for state in states:
        total += 1
        if state is None:
            continue
        scored += 1
        positives.update(state.tags)
        negatives.update(
            state.negative_tags
            if state.negative_tags is not None
            else state.probabilities.keys() - set(state.tags)
        )
        for key, score in state.probabilities.items():
            values[key].append(score)
    rows = []
    for key in vocabulary.questions:
        answers = values[key]
        rows.append(
            ComponentSummary(
                component_id=key,
                positive=positives[key],
                negative=negatives[key],
                unknown=len(answers) - positives[key] - negatives[key],
                skipped=scored - len(answers),
                mean_probability=math.fsum(answers) / len(answers) if answers else None,
            )
        )
    return StateSummary(
        vocabulary_revision=vocabulary.revision,
        requests=total,
        scored=scored,
        components=tuple(rows),
    )
