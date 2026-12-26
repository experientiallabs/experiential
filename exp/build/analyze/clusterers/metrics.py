"""Similarity queries for dense embeddings and sparse binary inventories."""

from collections.abc import Sequence

import numpy as np

from exp.common.models import Embedding

_COSINE_TOLERANCE = 1e-12


class Cosine:
    """Compare normalized vectors and select representative observations."""

    def __init__(self, vectors: Sequence[Embedding]) -> None:
        """Normalize once and reject inconsistent dimensions before clustering."""
        if len({len(v.values) for v in vectors}) > 1:
            raise ValueError("Inconsistent embedding dimensions. Verify the pinned model.")
        self._matrix = np.asarray([v.values for v in vectors], dtype=np.float64)
        if vectors:
            self._matrix /= np.linalg.norm(self._matrix, axis=1, keepdims=True)

    def __len__(self) -> int:
        """Return the number of embeddings."""
        return len(self._matrix)

    def neighbors(self, index: int, threshold: float) -> list[int]:
        """Find cosine neighbors with a single matrix-vector product."""
        scores = self._matrix @ self._matrix[index]
        return np.flatnonzero(scores >= threshold - _COSINE_TOLERANCE).tolist()

    def matches(self, left: int, right: int, threshold: float) -> bool:
        """Compare two vectors without scanning the rest of the population."""
        score = self._matrix[left] @ self._matrix[right]
        return bool(score >= threshold - _COSINE_TOLERANCE)

    def medoid(self, members: tuple[int, ...]) -> int:
        """Maximize total cosine similarity, resolving ties in input order."""
        if not members:
            raise ValueError("Choose a nonempty cluster to compute a medoid.")
        if len(members) == 1:
            return members[0]
        rows = self._matrix[list(members)]
        scores = rows @ rows.sum(axis=0)
        best = scores.max() - _COSINE_TOLERANCE
        return next(i for i, score in zip(members, scores, strict=True) if score >= best)


class Jaccard:
    """Compare nonempty binary feature sets encoded as integer masks."""

    def __init__(self, masks: Sequence[int]) -> None:
        """Index equal masks together for neighborhood scans in bounded memory."""
        self._masks = tuple(masks)
        self._indices: dict[int, list[int]] = {}
        for i, mask in enumerate(masks):
            if mask <= 0:
                raise ValueError("Use nonempty capability sets for Jaccard similarity.")
            self._indices.setdefault(mask, []).append(i)

    def __len__(self) -> int:
        """Return the number of inventory rows, including equal masks."""
        return len(self._masks)

    def neighbors(self, index: int, threshold: float) -> list[int]:
        """Evaluate each distinct mask once, then restore the original row order."""
        result = []
        for indices in self._indices.values():
            if self.matches(index, indices[0], threshold):
                result.extend(indices)
        return sorted(result)

    def matches(self, left: int, right: int, threshold: float) -> bool:
        """Compare intersection and union sizes without expanding binary vectors."""
        a, b = self._masks[left], self._masks[right]
        return (a & b).bit_count() / (a | b).bit_count() >= threshold


class WeightedJaccard(Jaccard):
    """Blend Jaccard scores for two blocks of a concatenated binary inventory."""

    def __init__(self, masks: Sequence[int], split: int, weight: float) -> None:
        """Assign weight to the high bits and use only known tools if state is absent."""
        super().__init__(masks)
        if split < 1 or not 0 < weight < 1:
            raise ValueError("Provide two blocks and an interior state weight.")
        low = (1 << split) - 1
        self._tools = [m & low for m in masks]
        self._states = [m >> split for m in masks]
        if not all(self._tools):
            raise ValueError("Supply a nonempty tool inventory for every request.")
        self._weight = weight

    def matches(self, left: int, right: int, threshold: float) -> bool:
        """Compare block similarities without rewarding agreement on missing evidence."""
        a, b = self._tools[left], self._tools[right]
        tools = (a & b).bit_count() / (a | b).bit_count()
        x, y = self._states[left], self._states[right]
        if not x or not y:
            return tools >= threshold
        state = (x & y).bit_count() / (x | y).bit_count()
        return (1 - self._weight) * tools + self._weight * state >= threshold - 1e-12


class TernaryJaccard(Jaccard):
    """Compare tools and signed state, ignoring unknowns and shared negatives.

    In each packed row the low bits represent tools, followed by equal-width
    positive and negative masks. Signs are kept separate for neighborhood indexing.
    """

    def __init__(
        self, masks: Sequence[int], *, tool_count: int, state_count: int, weight: float | None
    ) -> None:
        """Unpack the three blocks once, before evaluating any pairs."""
        super().__init__(masks)
        if tool_count < 0 or state_count < 1 or (weight is not None and not 0 <= weight <= 1):
            raise ValueError("Supply valid tool and state widths and a weight in [0, 1].")
        tools = (1 << tool_count) - 1
        states = (1 << state_count) - 1
        self._rows: list[tuple[int, int, int]] = []
        for mask in masks:
            tool = mask & tools
            positive = (mask >> tool_count) & states
            negative = mask >> (tool_count + state_count)
            if positive & negative or negative > states:
                raise ValueError("Supply disjoint state signs within the question bank.")
            if not (positive if weight == 1 else tool):
                raise ValueError("Provide positive state for state-only rows and tools otherwise.")
            self._rows.append((tool, positive, negative))
        self._weight = weight

    def contradictions(self, left: int, right: int) -> int:
        """Count components that have confident, opposing signs in the two rows."""
        _, p, n = self._rows[left]
        _, q, m = self._rows[right]
        return ((p & m) | (n & q)).bit_count()

    def matches(self, left: int, right: int, threshold: float) -> bool:
        """Pool counts or weight block scores, using tools alone for incomparable state."""
        x, p, _ = self._rows[left]
        y, q, _ = self._rows[right]
        shared = (p & q).bit_count()
        compared = shared + self.contradictions(left, right)
        weight = self._weight
        if weight == 1:
            return bool(compared) and shared / compared >= threshold
        intersection = (x & y).bit_count()
        union = (x | y).bit_count()
        if weight is None:
            return (intersection + shared) / (union + compared) >= threshold
        if not compared or weight == 0:
            return intersection / union >= threshold
        score = (1 - weight) * (intersection / union) + weight * (shared / compared)
        return score >= threshold - 1e-12
