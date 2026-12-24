"""Direct probability scoring by evidence level, with exact input and result alignment."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from exp.build.analyze.base import AnalysisModels, EvidenceView, Level, Views, estimate_tokens
from exp.build.analyze.tagging.contracts import Question, ScoreRow
from exp.build.analyze.views import compact_view
from exp.build.base.parallel import ordered_map
from exp.common.core.artifacts import JsonObject, sha256_json
from exp.runtime.gateway.decisions_contracts import MAX_DECISION_QUESTIONS

_QUESTION_FRAMING = 64
_PROJECTED_TEXT = 32
ANALYSIS_QUESTION_LIMIT = min(16, MAX_DECISION_QUESTIONS)
_CONTEXT_PERCENT = 80


@dataclass(frozen=True)
class QuestionLayout:
    """One level's wire batches and context footprint.

    Attributes:
        batches: Ordered supplied questions only. Projections never generate wire content.
        calls: Batch count including projected additions, honoring partially filled batches.
        room: State allowance after the widest batch and protocol framing.
        text_tokens: Total question text and identifier tokens per scored unit.
    """

    batches: tuple[dict[str, str], ...]
    calls: int
    room: int
    text_tokens: int


def question_layout(
    questions: Sequence[Question], context_tokens: int, *, projected: int = 0
) -> QuestionLayout:
    """Size batches, available evidence space and per-unit question text for one level.

    Unknown questions are forecast at 32 tokens including their generated ID.
    Actual execution always passes only the measured, ordered questions.
    """
    batches: list[dict[str, str]] = []
    size = largest = text = 0
    # The decision provider counted over 102,000 input tokens for an evidence
    # state the offline tokenizer measured below 94,000. Reserve capacity for
    # that measured drift and the question payload before sending the request.
    room = context_tokens * _CONTEXT_PERCENT // 100 - 512
    for question in questions:
        length = estimate_tokens({question.id: question.text})
        text += length
        width = length + _QUESTION_FRAMING
        if width >= room:
            raise ValueError("A decision question is too large. Shorten it or raise the context.")
        # Leave at least half the input for evidence unless one question exceeds that share.
        if not batches or len(batches[-1]) == ANALYSIS_QUESTION_LIMIT or size + width > room // 2:
            batches.append({})
            size = 0
        batches[-1][question.id] = question.text
        size += width
        largest = max(largest, size)
    calls = len(batches)
    if projected:
        # Forecast in constant space even for a very large configured discovery budget.
        width = _PROJECTED_TEXT + _QUESTION_FRAMING
        text += projected * _PROJECTED_TEXT
        if batches:
            free = min(ANALYSIS_QUESTION_LIMIT - len(batches[-1]), (room // 2 - size) // width)
            filled = min(projected, max(0, free))
            largest = max(largest, size + filled * width)
            projected -= filled
        capacity = max(1, min(ANALYSIS_QUESTION_LIMIT, room // 2 // width))
        calls += (projected + capacity - 1) // capacity
        largest = max(largest, min(projected, capacity) * width)
    return QuestionLayout(tuple(batches), calls, room - largest, text)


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
    layout = question_layout(questions, context_tokens)
    return layout.batches, layout.room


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

    def tasks() -> Iterator[tuple[EvidenceView, JsonObject, dict[str, str], bool]]:
        """Render one state and yield its independent question batches in source order."""
        for view in views:
            if view.level not in plans:
                continue
            batches, room = plans[view.level]
            state = compact_view(view, room).state
            for index, batch in enumerate(batches):
                yield view, state, batch, index == len(batches) - 1

    def decide(
        item: tuple[EvidenceView, JsonObject, dict[str, str], bool],
    ) -> tuple[EvidenceView, JsonObject, dict[str, str], bool, dict[str, float]]:
        """Score one independent state and question batch."""
        view, state, batch, last = item
        return view, state, batch, last, models.decide(role, state, batch)

    rows: list[ScoreRow] = []
    values: list[float] = []
    for view, state, batch, last, answers in ordered_map(tasks(), decide):
        if answers.keys() != batch.keys():
            raise ValueError(
                f"Incomplete decision for {view.unit_id}. Check the model and resume tagging."
            )
        values.extend(answers[key] for key in batch)
        if last:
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
            values = []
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
