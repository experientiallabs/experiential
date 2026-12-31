"""Immutable state vocabulary and aggregate evidence shared with downstream readers."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from exp.common.core.artifacts import ContractModel, Sha256, sha256_json
from exp.runtime.gateway.decisions_contracts import MAX_DECISION_QUESTIONS

type ComponentId = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")]
type StateLevel = Annotated[int, Field(strict=True, ge=1, le=3)]
type RouteThreshold = Annotated[float, Field(gt=0, le=1, strict=True)]


class StateQuestion(ContractModel):
    """One proposition and its prerequisites in the preceding level.

    Attributes:
        component_id: Stable key for the probability and signed tag.
        definition: The distinction this component represents.
        instructions: Exact proposition sent to the native decision model.
        level: Broad state (1), specific component (2), or simulator mechanic (3).
        parents: Any listed parent can enable this question. Roots have none.
    """

    component_id: ComponentId
    definition: str = Field(min_length=1)
    instructions: str = Field(min_length=1)
    level: StateLevel = Field(default=1, exclude_if=lambda v: v == 1)
    parents: tuple[ComponentId, ...] = Field(default=(), exclude_if=lambda v: not v)


class StateVocabulary(ContractModel):
    """Ordered questions, including the frozen routing rule for deeper banks.

    Attributes:
        components: Unique component IDs ordered by level, then by feature position.
        route_threshold: Inclusive parent cutoff. Absent for an unconditional bank.
        revision: SHA-256 of the ordered definitions, prerequisites, prompts and gating rule.
    """

    components: tuple[StateQuestion, ...] = Field(min_length=1)
    route_threshold: RouteThreshold | None = Field(default=None, exclude_if=lambda v: v is None)
    revision: Sha256

    @staticmethod
    def _digest(components: tuple[StateQuestion, ...], cutoff: float | None) -> str:
        """Bind the ordered rows and any rule governing their dispatch."""
        rows = [c.model_dump(mode="json") for c in components]
        return sha256_json(rows if cutoff is None else [rows, float(cutoff)])

    @classmethod
    def create(
        cls, components: tuple[StateQuestion, ...], *, route_threshold: float | None = None
    ) -> Self:
        """Freeze the bank once at planning time."""
        return cls(
            components=components,
            route_threshold=route_threshold,
            revision=cls._digest(components, route_threshold),
        )

    @property
    def depth(self) -> StateLevel:
        """Return the deepest configured level, even if no path reached it."""
        return self.components[-1].level

    @property
    def feature_ids(self) -> tuple[str, ...]:
        """Keep simulator mechanics out of clustering and contradiction budgets."""
        return tuple(q.component_id for q in self.components if q.level <= 2)

    @property
    def questions(self) -> dict[str, str]:
        """Expose all definitions for inspection, including unvisited branches."""
        return {c.component_id: c.instructions for c in self.components}

    def active_parents(self, scores: dict[str, float]) -> set[str]:
        """Route by raw parent answers independently of grouping thresholds."""
        cutoff = self.route_threshold
        if cutoff is None:
            return set()
        return {key for key, value in scores.items() if value >= cutoff}

    def level_questions(self, level: int, active: set[str] | None = None) -> dict[str, str]:
        """Select each reachable question once. Omit active IDs to inspect a full level."""
        return {
            q.component_id: q.instructions
            for q in self.components
            if q.level == level
            and (active is None or not q.parents or not active.isdisjoint(q.parents))
        }

    @model_validator(mode="after")
    def _identity(self) -> Self:
        """Reject impossible routes, oversized levels and altered saved definitions."""
        if self.revision != self._digest(self.components, self.route_threshold):
            raise ValueError("State vocabulary identity differs. Restore a verified analysis.")
        if (self.depth > 1) != (self.route_threshold is not None):
            raise ValueError("Supply a route threshold only for a hierarchical state bank.")
        levels: dict[str, int] = {}
        last = 1
        for q in self.components:
            if q.component_id in levels or q.level < last:
                raise ValueError("Use distinct state IDs ordered by level.")
            if (
                bool(q.parents) != (q.level > 1)
                or len(set(q.parents)) != len(q.parents)
                or any(levels.get(p) != q.level - 1 for p in q.parents)
            ):
                raise ValueError("Use distinct parents from the preceding state level.")
            last = levels[q.component_id] = q.level
        for level in range(1, self.depth + 1):
            if not 1 <= len(self.level_questions(level)) <= MAX_DECISION_QUESTIONS:
                raise ValueError("Keep each state level within the SystemOne question limit.")
        return self


class StateBatch(ContractModel):
    """One follow-up receipt with its exact set of asked questions.

    Attributes:
        level: Specific components (2) or mechanics (3).
        evidence_sha256: Input digest binding the packet and active questions.
        component_ids: Asked IDs in bank order. Scores live in the request's probability map.
    """

    level: Literal[2, 3]
    evidence_sha256: Sha256
    component_ids: tuple[ComponentId, ...] = Field(min_length=1, max_length=MAX_DECISION_QUESTIONS)


class LevelCoverage(ContractModel):
    """Cost and coverage of one level, including repeated occurrences.

    Attributes:
        level: State question depth.
        dimensions: Total number of available questions at this level.
        requests: Requests for which at least one question was asked.
        questions: Total answers across these requests, including duplicate packets.
        batches: Distinct model inputs, including those resolved from stored evidence.
    """

    level: StateLevel
    dimensions: int = Field(gt=0)
    requests: int = Field(ge=0)
    questions: int = Field(ge=0)
    batches: int = Field(ge=0)


class ComponentSummary(ContractModel):
    """Request-level support for one component in a selected family.

    Attributes:
        component_id: Stable ID in the saved vocabulary.
        positive: Scored requests with a positive tag.
        negative: Scored requests below the cutoff or ambiguity band.
        unknown: Scored requests inside the inclusive ambiguity band.
        skipped: Requests with state evidence for which this branch was not asked.
        mean_probability: Mean over observed answers only, absent for zero answers.
    """

    component_id: ComponentId
    positive: int = Field(ge=0)
    negative: int = Field(ge=0)
    unknown: int = Field(ge=0)
    skipped: int = Field(default=0, ge=0, exclude_if=lambda v: v == 0)
    mean_probability: float | None = Field(ge=0, le=1)


class StateSummary(ContractModel):
    """State support over a family or its non-held-out members.

    Attributes:
        vocabulary_revision: Identity of the question bank used to produce the scores.
        requests: Number of included requests, including those with no packet.
        scored: Requests with model evidence. Missing evidence never counts as a negative.
        components: One row per question in the frozen order.
    """

    vocabulary_revision: Sha256
    requests: int = Field(ge=0)
    scored: int = Field(ge=0)
    components: tuple[ComponentSummary, ...]
