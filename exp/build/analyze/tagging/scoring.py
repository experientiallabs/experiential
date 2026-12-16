"""Direct probability scoring by evidence level, with exact input and result alignment."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from exp.build.analyze.base import AnalysisModels, Level, Views, estimate_tokens
from exp.build.analyze.tagging.contracts import Question, ScoreRow
from exp.build.analyze.views import compact_view
from exp.common.core.artifacts import sha256_json
from exp.runtime.gateway.decisions_contracts import MAX_DECISION_QUESTIONS


def question_batches(
    questions: Sequence[Question], context_tokens: int
) -> tuple[tuple[dict[str, str], ...], int]:
    """Pack ordered propositions within wire limits and reserve room for the rendered unit.

    Args:
        questions: Columns for a single evidence level.
        context_tokens: Total context that the resolved decision model supports.

    Returns:
        Question batches and a common remaining state budget for all batches.

    Raises:
        ValueError: A single question cannot fit with the framing allowance.
    """
    batches: list[dict[str, str]] = []
    size = largest = 0
    # Keep at least half the input available to evidence in small models
    # unless a single question already exceeds that share.
    room = context_tokens - 512
    for question in questions:
        width = estimate_tokens({question.id: question.text}) + 64
        if width >= room:
            raise ValueError("A decision question is too large. Shorten it or raise the context.")
        if not batches or len(batches[-1]) == MAX_DECISION_QUESTIONS or size + width > room // 2:
            batches.append({})
            size = 0
        batches[-1][question.id] = question.text
        size += width
        largest = max(largest, size)
    return tuple(batches), room - largest


def score_views(
    views: Views, questions: Sequence[Question], models: AnalysisModels, *, role: str
) -> tuple[ScoreRow, ...]:
    """Score all applicable units in declared order through one bound decision alias.

    Args:
        views: Canonical units, with each conversation setup appearing once.
        questions: Ordered propositions, split by level before dispatch.
        models: Caller-owned analysis model bindings.
        role: Bound model role used for budgeting, cache reuse and execution.

    Returns:
        One complete, ordered row for each unit whose level has questions.

    Raises:
        ValueError: A model fails, an answer is invalid or evidence cannot fit.
    """
    if not questions:
        return ()
    ordered: dict[Level, list[Question]] = defaultdict(list)
    for question in questions:
        ordered[question.level].append(question)
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("Duplicate question IDs. Supply unique propositions.")
    plans = {
        level: question_batches(columns, models.context_tokens(role))
        for level, columns in ordered.items()
    }
    rows: list[ScoreRow] = []
    for view in views:
        if view.level not in plans:
            continue
        batches, room = plans[view.level]
        state = compact_view(view, room).state
        values: list[float] = []
        for batch in batches:
            answers = models.decide(role, state, batch)
            if answers.keys() != batch.keys():
                raise ValueError(
                    f"Incomplete decision for {view.unit_id}. Check the model and resume tagging."
                )
            values.extend(answers[key] for key in batch)
        rows.append(
            ScoreRow(
                unit_id=view.unit_id,
                request_id=view.request_id,
                level=view.level,
                question_ids=tuple(q.id for q in ordered[view.level]),
                values=tuple(values),
                evidence_sha256=sha256_json(state),
            )
        )
    return tuple(rows)


def request_scores(views: Views, rows: Sequence[ScoreRow]) -> dict[str, dict[str, float]]:
    """Gather one value per question and request for pilot ranking, preserving score rows.

    A conversation score is evaluated on its shared setup. It applies to all
    sampled requests in the conversation. Multiple calls, actions or observations
    within a request contribute only the maximum prediction for that question.

    Args:
        views: The pilot evidence including each request.
        rows: Tagger answers for all applicable units.

    Returns:
        Scores by question and then by request ID. Absent evidence contributes no score.
    """
    children: dict[str, list[str]] = defaultdict(list)
    for view in views:
        if view.level == "request":
            children[view.conversation_id].append(view.request_id)
    values: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        requests = children[row.unit_id] if row.level == "conversation" else [row.request_id]
        for key, value in zip(row.question_ids, row.values, strict=True):
            scores = values[key]
            for request in requests:
                scores[request] = max(value, scores.get(request, value))
    return dict(values)


def aligned_vectors(
    views: Views, rows: Sequence[ScoreRow], *, environment: bool
) -> dict[str, tuple[float, ...]]:
    """Build request embeddings from shared conversation setup and request columns only.

    Args:
        views: Full evidence with the parent identity for every request.
        rows: Complete scores at each applicable level.
        environment: Concatenate ancestor probabilities for environment features.
            Error vectors and lower-level observations retain their own columns.

    Returns:
        Unit IDs mapped to dense vectors.

    Raises:
        ValueError: Missing required request or conversation features.
    """
    vectors = {row.unit_id: row.values for row in rows}
    if environment:
        levels = {r.level for r in rows}
        for view in views:
            if view.level != "request":
                continue
            parent = vectors.get(view.conversation_id, ())
            local = vectors.get(view.unit_id, ())
            if (
                ("conversation" in levels and not parent)
                or ("request" in levels and not local)
                or (not parent and not local)
            ):
                raise ValueError(
                    f"No complete embedding for {view.unit_id}. Provide a conversation "
                    "or request environment question and complete scoring."
                )
            vectors[view.unit_id] = parent + local
    return vectors
