"""Interpret actor questions without reclassifying the underlying turn tags."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

from exp.build.analyze.errors.context import Packet
from exp.build.analyze.errors.contracts import (
    REQUEST_ROLE,
    TURN_ROLE,
    Abstention,
    ErrorEvidence,
    ErrorScore,
    ErrorSummary,
    ErrorVocabulary,
    RequestDecision,
    TurnDecision,
    Verdict,
)
from exp.build.analyze.errors.evidence import Turn
from exp.build.analyze.inventory import action_id, observation_id


def tag(
    turn: Turn, packet: Packet, bank: ErrorVocabulary, scores: dict[str, float]
) -> TurnDecision:
    """Attach scores to exactly one action, including unsuccessful or unanswered attempts."""
    if scores.keys() != bank.turn_questions.keys():
        raise ValueError("Turn scores differ from the question bank. Rebuild analysis.")
    cid = turn.call.call_id
    observation = turn.action.result_span_id
    return TurnDecision(
        call_id=cid,
        action_id=action_id(cid, turn.action.span_id),
        observation_id=observation_id(cid, observation) if observation else None,
        probabilities=scores,
        tags=tuple(q.tag for q in bank.turns if scores[q.tag] >= bank.turn_threshold),
        evidence_sha256=packet.digest,
        shortened=packet.shortened,
    )


def _verdict(applies: float, conflict: float, handled: float, band: tuple[float, float]) -> Verdict:
    """Require positive evidence for both errors and well-handled opportunities."""
    low, high = band
    if (conflict > high and handled > high) or (applies < low and max(conflict, handled) > high):
        return "inconsistent"
    if applies < low and max(conflict, handled) < low:
        return "inapplicable"
    if applies > high:
        if conflict > high and handled < low:
            return "conflict"
        if handled > high and conflict < low:
            return "handled"
    return "unknown"


def decision(
    packet: Packet, bank: ErrorVocabulary, answers: dict[str, float], band: tuple[float, float]
) -> RequestDecision:
    """Bind the request interpretations to the exact tagged input and questions."""
    if answers.keys() != bank.questions.keys():
        raise ValueError("Request scores differ from the question bank. Rebuild analysis.")
    scores = []
    for check in bank.checks:
        key = check.check_id
        applies = answers[f"{key}_APPLIES"]
        conflict = answers[f"{key}_CONFLICT"]
        handled = answers[f"{key}_HANDLED"]
        scores.append(
            ErrorScore(
                check_id=key,
                applies=applies,
                conflict=conflict,
                handled=handled,
                verdict=_verdict(applies, conflict, handled, band),
            )
        )
    return RequestDecision(
        evidence_sha256=packet.digest, scores=tuple(scores), shortened=packet.shortened
    )


def reinterpret(evidence: ErrorEvidence, band: tuple[float, float]) -> ErrorEvidence:
    """Change the final ambiguity band offline without changing the tagged model input."""
    request = evidence.request
    if request:
        scores = tuple(
            score.model_copy(
                update={"verdict": _verdict(score.applies, score.conflict, score.handled, band)}
            )
            for score in request.scores
        )
        request = request.model_copy(update={"scores": scores})
    return evidence.model_copy(deep=True, update={"request": request})


def volumes(rows: Iterable[ErrorEvidence]) -> dict[str, int]:
    """Count each unique metered input once per level across the corpus."""
    turns = set()
    requests = set()
    for row in rows:
        turns.update(t.evidence_sha256 for t in row.turns)
        if row.request:
            requests.add(row.request.evidence_sha256)
    return {k: len(v) for k, v in ((TURN_ROLE, turns), (REQUEST_ROLE, requests)) if v}


def summarize(bank: ErrorVocabulary, evidence: Iterable[ErrorEvidence]) -> ErrorSummary:
    """Count actual occurrences rather than unique gateway inputs."""
    verdicts: dict[str, Counter[Verdict]] = {q.check_id: Counter() for q in bank.checks}
    tags: Counter[str] = Counter()
    requests = turns = unassessable = short_turns = short_requests = 0
    intact = 0
    abstentions: Counter[Abstention] = Counter()
    for row in evidence:
        intact += row.intact_results
        if row.abstention:
            abstentions[row.abstention] += 1
        turns += len(row.turns)
        unassessable += row.unassessable
        for item in row.turns:
            tags.update(item.tags)
            short_turns += item.shortened
        if row.request:
            requests += 1
            short_requests += row.request.shortened
            for score in row.request.scores:
                verdicts[score.check_id][score.verdict] += 1
    return ErrorSummary(
        intact_results=intact,
        abstentions=dict(abstentions),
        requests=requests,
        turns=turns,
        unassessable=unassessable,
        shortened_turns=short_turns,
        shortened_requests=short_requests,
        tags=dict(tags),
        verdicts={key: dict(counts) for key, counts in verdicts.items()},
    )
