"""Analysis-local contracts for partitioning ordered observations."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

type ClusteringMethod = Literal["dbscan", "complete_link"]
type Partition = list[tuple[int, ...]]


class Similarity(Protocol):
    """Supply threshold queries over indexed observations without a distance matrix."""

    def __len__(self) -> int:
        """Return the number of observations in deterministic input order."""
        ...

    def neighbors(self, index: int, threshold: float) -> list[int]:
        """Return all matching indices, including self, in ascending order."""
        ...

    def matches(self, left: int, right: int, threshold: float) -> bool:
        """Return whether a pair meets the same inclusive neighborhood threshold."""
        ...


@dataclass(frozen=True)
class Samples:
    """Observations and optional constraints shared by either partitioning method.

    Attributes:
        similarity: Indexed features, ordered to break ties deterministically.
        weights: Number of original observations per row, defaulting to one.
        bindings: Optional per-row labels. Each key must keep one value in a cluster.
        pair_constraint: Optional symmetric membership rule, including non-neighboring
            pairs in a density-connected group. Each row must be compatible with itself.
    """

    similarity: Similarity
    weights: Sequence[int] | None = None
    bindings: Sequence[Mapping[str, str]] | None = None
    pair_constraint: Callable[[int, int], bool] | None = None

    def __post_init__(self) -> None:
        """Reject misaligned metadata and invalid multiplicities."""
        size = len(self.similarity)
        if self.weights is not None and (
            len(self.weights) != size or any(w < 1 for w in self.weights)
        ):
            raise ValueError("Supply one positive weight per clustering row.")
        if self.bindings is not None and len(self.bindings) != size:
            raise ValueError("Supply one binding map per clustering row.")

    def compatible(self, index: int, labels: Mapping[str, str]) -> bool:
        """Check this row against accumulated labels, including non-neighboring members."""
        return self.bindings is None or all(
            labels.get(key, value) == value for key, value in self.bindings[index].items()
        )


class Clusterer(Protocol):
    """Partition rows deterministically while respecting binding constraints."""

    def partition(self, samples: Samples, threshold: float) -> Partition:
        """Return every row index exactly once, sorted within each nonempty cluster.

        Thresholds are inclusive. Isolated rows stay separate. Processing order
        resolves ambiguous membership and the caller chooses any representatives.
        """
        ...
