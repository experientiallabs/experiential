"""Deterministic partitioning strategies for any analysis similarity measure."""

from collections import deque
from dataclasses import dataclass, field

from exp.build.analyze.clusterers.interfaces import Clusterer, ClusteringMethod, Partition, Samples


@dataclass
class _Cluster:
    """Mutable membership and accumulated constraints for one partition.

    Attributes:
        members: Indices in admission order.
        labels: Bindings already required by this cluster.
    """

    members: list[int] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)

    def add(self, samples: Samples, index: int) -> None:
        """Admit one compatible row and retain its consistency requirements."""
        self.members.append(index)
        if samples.bindings is not None:
            self.labels.update(samples.bindings[index])


class CompleteLink:
    """Greedily join the first cluster whose every member is within threshold."""

    def partition(self, samples: Samples, threshold: float) -> Partition:
        """Process each row once, using caller order for priority and tie breaking."""
        metric = samples.similarity
        compatible = samples.pair_constraint
        clusters: list[_Cluster] = []
        for i in range(len(metric)):
            for cluster in clusters:
                if samples.compatible(i, cluster.labels) and all(
                    (compatible is None or compatible(i, j)) and metric.matches(i, j, threshold)
                    for j in cluster.members
                ):
                    break
            else:
                cluster = _Cluster()
                clusters.append(cluster)
            cluster.add(samples, i)
        return [tuple(c.members) for c in clusters]


@dataclass(frozen=True)
class DBSCAN:
    """Expand density-connected components and keep noise as individual rows.

    Attributes:
        min_neighbors: Minimum neighborhood weight including the point itself.
    """

    min_neighbors: int = 2

    def __post_init__(self) -> None:
        """Require a density threshold of at least two observations."""
        if self.min_neighbors < 2:
            raise ValueError("Use at least two observations for a dense neighborhood.")

    def partition(self, samples: Samples, threshold: float) -> Partition:
        """Assign borders to the first compatible component in input order.

        A non-core point visited early can still join a later cluster as a
        border. A point blocked by a cluster's bindings remains eligible for
        another cluster. Only the current neighborhood and queue are retained.
        """
        metric = samples.similarity
        compatible = samples.pair_constraint

        def expand(index: int, cluster: _Cluster) -> list[int]:
            """Queue neighbors only when compatible rows establish a core point."""
            near = metric.neighbors(index, threshold)
            # Stop counting at the threshold. Queued points are checked again
            # at admission because the constraints may tighten as we expand.
            count = 0
            for j in near:
                if cluster.labels and not samples.compatible(j, cluster.labels):
                    continue
                if compatible is not None and any(not compatible(j, k) for k in cluster.members):
                    continue
                count += 1 if samples.weights is None else samples.weights[j]
                if count >= self.min_neighbors:
                    return near
            return []

        seen: set[int] = set()
        assigned: set[int] = set()
        groups: Partition = []
        for i in range(len(metric)):
            if i in seen:
                continue
            seen.add(i)
            cluster = _Cluster()
            cluster.add(samples, i)
            seeds = expand(i, cluster)
            if not seeds:
                continue
            assigned.add(i)
            queued = set(seeds)
            pending = deque(seeds)
            while pending:
                j = pending.popleft()
                if j in assigned or not samples.compatible(j, cluster.labels):
                    continue
                if compatible is not None and any(not compatible(j, k) for k in cluster.members):
                    continue
                cluster.add(samples, j)
                assigned.add(j)
                if j not in seen:
                    seen.add(j)
                    for k in expand(j, cluster):
                        if k not in queued:
                            pending.append(k)
                            queued.add(k)
            groups.append(tuple(sorted(cluster.members)))
        groups.extend((i,) for i in range(len(metric)) if i not in assigned)
        return groups


def clusterer(method: ClusteringMethod, *, min_neighbors: int = 2) -> Clusterer:
    """Bind the requested strategy independently of its input representation."""
    if method == "dbscan":
        return DBSCAN(min_neighbors)
    if method == "complete_link":
        return CompleteLink()
    raise ValueError("Choose dbscan or complete_link for clustering.")
