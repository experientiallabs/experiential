"""Route one evidence packet through the frozen state bank for planning or execution."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator

from exp.build.analyze.contracts import AnalysisPolicy, StateDecision
from exp.build.analyze.state.contracts import LevelCoverage, StateBatch, StateVocabulary
from exp.build.analyze.state.encoding import decision
from exp.common.core.artifacts import JsonObject, sha256_json

type Resolve = Callable[[str, JsonObject, dict[str, str], bool], dict[str, float] | None]


def assess(
    bank: StateVocabulary,
    policy: AnalysisPolicy,
    key: str,
    data: JsonObject,
    resolve: Resolve,
) -> StateDecision | None:
    """Ask a single batch per reached level and preserve only actual answers.

    Args:
        bank: Pinned definitions, parent links and routing threshold.
        policy: Interpretation cutoffs, applied after all routing is complete.
        key: First-level digest assigned during packet deduplication.
        data: The same bounded, sanitized request evidence for each pass.
        resolve: Resolve a digest, packet and questions. The final argument
            identifies a provisional batch whose parent answers are still pending.

    Returns:
        A sparse decision, or None during a preview with uncached work.
        A missing parent response opens all still reachable branches for
        pricing only. Provisional question sets must never hit the receipt cache.
    """
    scores: dict[str, float] = {}
    active: set[str] = set()
    followups = []
    pending = False
    for level in (1, 2, 3):
        if level > bank.depth:
            break
        questions = bank.level_questions(level, active)
        if not questions:
            break
        digest = key if level == 1 else sha256_json([sha256_json(questions), data])
        answers = resolve(digest, data, questions, pending)
        if answers is None:
            pending = True
            active = set(questions)
            continue
        if pending or answers.keys() != questions.keys():
            raise ValueError("State scores differ from the routed questions. Rebuild analysis.")
        scores.update(answers)
        active = bank.active_parents(answers)
        if level != 1:
            followups.append(
                StateBatch(level=level, evidence_sha256=digest, component_ids=tuple(questions))
            )
    if pending:
        return None
    return decision(
        bank,
        key,
        scores,
        policy.state_threshold,
        ambiguity=policy.state_ambiguity,
        followups=tuple(followups),
    )


def receipts(state: StateDecision) -> Iterator[tuple[str, dict[str, float]]]:
    """Recover the exact score set for each batch when verifying a stored request."""
    root = state.probabilities.copy()
    for batch in state.followups:
        if not root.keys() >= set(batch.component_ids):
            raise ValueError("State follow-up is missing scores. Restore verified analysis.")
        answers = {k: root[k] for k in batch.component_ids}
        for key in answers:
            del root[key]
        yield batch.evidence_sha256, answers
    yield state.evidence_sha256, root


def coverage(bank: StateVocabulary, states: Iterable[StateDecision]) -> tuple[LevelCoverage, ...]:
    """Count actual answers and distinct receipts without expanding packet text."""
    receipts_by_level: dict[int, set[str]] = {i: set() for i in range(1, bank.depth + 1)}
    counts = [0] * 4
    answers = [0] * 4
    root_width = len(bank.level_questions(1))
    for state in states:
        receipts_by_level[1].add(state.evidence_sha256)
        counts[1] += 1
        answers[1] += root_width
        for batch in state.followups:
            receipts_by_level[batch.level].add(batch.evidence_sha256)
            counts[batch.level] += 1
            answers[batch.level] += len(batch.component_ids)
    return tuple(
        LevelCoverage(
            level=level,
            dimensions=len(bank.level_questions(level)),
            requests=counts[level],
            questions=answers[level],
            batches=len(receipts_by_level[level]),
        )
        for level in (1, 2, 3)
        if level <= bank.depth
    )
