"""Implementation-independent inputs and model interfaces for corpus analysis."""

from __future__ import annotations

import heapq
import math
import random
from typing import Literal, Protocol

from pydantic import Field, JsonValue

from exp.common.core.artifacts import ArtifactId, ContractModel, JsonObject, canonical_json_bytes
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens

type Level = Literal["conversation", "request", "call", "action", "observation"]


class EvidenceView(ContractModel):
    """A scoped, sanitized unit of evidence ready for a decision model.

    Attributes:
        level: Granularity of the observation.
        unit_id: Unique identifier at this level.
        request_id: Parent request or the opening request for a conversation.
        conversation_id: Shared context identity.
        group_id: Original leakage membership, independent of predicted families.
        state: Recorded facts for scoring, including explicit loss indicators.
        features: Structural features for inexpensive, deterministic sampling.
    """

    level: Level
    unit_id: ArtifactId
    request_id: ArtifactId
    conversation_id: ArtifactId
    group_id: ArtifactId
    state: JsonObject = Field(repr=False)
    features: tuple[str, ...] = ()


type Views = tuple[EvidenceView, ...]


class AnalysisModels(Protocol):
    """Call pinned Experiential aliases and verify typed results.

    Calls raise ValueError on invalid outputs or failed admission. Implementations
    own accounting and transport. The caller owns the lifetime of the binding.
    """

    def context_tokens(self, role: str) -> int:
        """Return the model's total context capacity for this role."""
        ...

    def output_tokens(self, role: str) -> int:
        """Return the maximum output token allowance for this role."""
        ...

    def chat[T: ContractModel](
        self,
        role: str,
        instructions: str,
        payload: JsonObject,
        response: type[T],
        *,
        max_tokens: int = 4096,
    ) -> T:
        """Produce a structured reply validated with the input payload as context."""
        ...

    def decide(self, role: str, state: JsonObject, questions: dict[str, str]) -> dict[str, float]:
        """Return exactly one finite probability per question or raise ValueError."""
        ...


def estimate_tokens(value: JsonValue) -> int:
    """Estimate context use with the gateway's offline BPE over the exact JSON text.

    Providers can use different tokenizers. Spend reservations keep their
    independent wire byte and model capacity bounds.
    """
    return count_reservation_tokens(canonical_json_bytes(value).decode())


def sample_views(views: Views, size: int, seed: int, random_fraction: float = 0.5) -> Views:
    """Draw a random prefix, then greedily cover the most unseen features.

    Args:
        views: Eligible units, unique by ID. The input order has no effect.
        size: Maximum total sample size. A smaller pool is never padded.
        seed: Local seed for the random draw and ties.
        random_fraction: Share of the actual sample to select at random.

    Returns:
        Distinct views in selection order.

    Raises:
        ValueError: An ID repeats or the sampling settings are invalid.
    """
    if size < 0 or not math.isfinite(random_fraction) or not 0 <= random_fraction <= 1:
        raise ValueError("Use a nonnegative sample size and a random fraction in [0, 1].")
    if len({item.unit_id for item in views}) != len(views):
        raise ValueError("Duplicate sampling unit. Supply one view per unit ID.")
    pool = sorted(views, key=lambda item: item.unit_id)
    random.Random(seed).shuffle(pool)
    count = min(size, len(pool))
    first = round(count * random_fraction)
    selected = pool[:first]
    if first == count:
        return tuple(selected)
    covered = {key for unit in selected for key in unit.features}
    # Previous gains are upper bounds as coverage increases. Re-evaluate
    # only a potential winner, breaking ties by the seeded order.
    heap = [(-len(set(unit.features) - covered), i) for i, unit in enumerate(pool) if i >= first]
    heapq.heapify(heap)
    while len(selected) < count:
        bound, index = heapq.heappop(heap)
        unit = pool[index]
        unseen = set(unit.features) - covered
        if -len(unseen) != bound:
            heapq.heappush(heap, (-len(unseen), index))
            continue
        selected.append(unit)
        covered.update(unseen)
    return tuple(selected)
