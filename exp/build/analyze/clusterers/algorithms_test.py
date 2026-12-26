"""Exercise each clustering algorithm on both similarity measures."""

import math

import pytest

from exp.build.analyze.clusterers.algorithms import clusterer
from exp.build.analyze.clusterers.interfaces import ClusteringMethod, Samples
from exp.build.analyze.clusterers.metrics import Cosine, Jaccard
from exp.common.models import Embedding


@pytest.mark.parametrize("kind", ["cosine", "jaccard"])
def test_chains_depend_on_algorithm_only(kind: str) -> None:
    """Two neighbors separated by a bridge connect only under density clustering."""
    metric = (
        Cosine([Embedding(values=(math.cos(t), math.sin(t))) for t in (0, 0.8, 1.6, 3.2)])
        if kind == "cosine"
        else Jaccard([1, 3, 2, 4])
    )
    samples = Samples(metric)
    assert clusterer("dbscan").partition(samples, 0.5) == [(0, 1, 2), (3,)]
    assert clusterer("complete_link").partition(samples, 0.5) == [(0, 1), (2,), (3,)]


@pytest.mark.parametrize("method", ["dbscan", "complete_link"])
def test_no_missing_or_conflicting_rows(method: ClusteringMethod) -> None:
    """Even a compatible bridge cannot merge inconsistent bindings of a shared name."""
    algorithm = clusterer(method)
    assert algorithm.partition(Samples(Jaccard([])), 0.5) == []
    assert algorithm.partition(Samples(Cosine([])), 0.5) == []
    rows = Samples(Jaccard([1, 3, 2]), bindings=[{"a": "x"}, {}, {"a": "y"}])
    assert algorithm.partition(rows, 0.5) == [(0, 1), (2,)]
    assert algorithm.partition(rows, 1.0) == [(0,), (1,), (2,)]


def test_density_uses_represented_observations() -> None:
    """Duplicate observations count in a neighborhood even after rows are compressed."""
    metric = Jaccard([1, 3, 4])
    method = clusterer("dbscan", min_neighbors=3)
    assert method.partition(Samples(metric), 0.5) == [(0,), (1,), (2,)]
    assert method.partition(Samples(metric, weights=[2, 1, 1]), 0.5) == [(0, 1), (2,)]


@pytest.mark.parametrize("method", ["dbscan", "complete_link"])
def test_pair_constraint_blocks_an_ambiguous_bridge(method: ClusteringMethod) -> None:
    """Matching through an intermediate point cannot bypass the per-family conflict cap."""
    samples = Samples(Jaccard([1, 3, 2]), pair_constraint=lambda i, j: abs(i - j) <= 1)
    assert clusterer(method).partition(samples, 0.5) == [(0, 1), (2,)]
    # Even identical features must not create a core using forbidden neighbors.
    samples = Samples(Jaccard([1, 1, 1]), pair_constraint=lambda i, j: i == j or {i, j} == {0, 1})
    assert clusterer("dbscan", min_neighbors=3).partition(samples, 0.5) == [(0,), (1,), (2,)]


@pytest.mark.parametrize("bindings", [False, True])
def test_excluded_neighbors_cannot_turn_border_into_core(bindings: bool) -> None:
    """A bridge cannot count an inadmissible fourth point and expand past its border."""
    metric = Jaccard([7, 12, 8, 8, 1, 2])
    samples = (
        Samples(metric, bindings=[{"a": "x"}, {}, {"a": "y"}, {}, {}, {}])
        if bindings
        else Samples(metric, pair_constraint=lambda i, j: {i, j} != {0, 2})
    )
    assert clusterer("dbscan", min_neighbors=4).partition(samples, 0.25) == [
        (0, 1, 4, 5),
        (2,),
        (3,),
    ]
