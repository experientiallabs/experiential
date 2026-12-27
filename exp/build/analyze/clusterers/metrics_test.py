"""Check agreement between pair and neighborhood queries."""

import pytest

from exp.build.analyze.clusterers.interfaces import Similarity
from exp.build.analyze.clusterers.metrics import Cosine, Jaccard, TernaryJaccard, WeightedJaccard
from exp.common.models import Embedding


@pytest.mark.parametrize(
    "metric",
    [
        Jaccard([1, 3, 1, 2]),
        WeightedJaccard([5, 7, 5, 10], split=2, weight=0.5),
        TernaryJaccard([5, 7, 5, 10], tool_count=2, state_count=2, weight=0.5),
        Cosine([Embedding(values=v) for v in [(1.0, 0.0), (0.8, 0.6), (1.0, 0.0), (0.0, 1.0)]]),
    ],
)
def test_pair_and_neighborhood_thresholds_agree(metric: Similarity) -> None:
    """DBSCAN and complete link see identical edges, including ties and duplicates."""
    for threshold in (0.5, 0.6, 0.8, 1.0):
        for i in range(len(metric)):
            expected = [j for j in range(len(metric)) if metric.matches(i, j, threshold)]
            assert i in expected
            assert metric.neighbors(i, threshold) == expected
    assert metric.neighbors(0, 1.0) == [0, 2]


def test_invalid_inventory_and_empty_medoid_are_refused() -> None:
    """An empty inventory has no defined Jaccard ratio or representative."""
    with pytest.raises(ValueError, match="nonempty"):
        Jaccard([0])
    with pytest.raises(ValueError, match="nonempty"):
        Cosine([]).medoid(())


def test_weighted_similarity_uses_independent_blocks() -> None:
    """A large shared toolset cannot dominate the state fraction in a weighted score."""
    tools = (1 << 40) - 1
    masks = [tools | (15 << 40), tools | (240 << 40), tools]
    assert Jaccard(masks).matches(0, 1, 0.83)
    metric = WeightedJaccard(masks, split=40, weight=0.5)
    assert metric.matches(0, 1, 0.5)
    assert not metric.matches(0, 1, 0.51)
    assert metric.matches(0, 2, 1.0)
    assert metric.matches(2, 1, 1.0)
    with pytest.raises(ValueError):
        WeightedJaccard(masks, split=40, weight=1.1)


def test_ternary_ignores_both_unknowns_and_shared_negatives() -> None:
    """One shared positive and one contradiction give 1/2 state overlap."""
    # One shared tool out of three. Fourth component negative on both sides.
    rows = [
        0b1000_0111_011,
        0b1010_0001_101,
    ]
    for weight, expected in [(0, 1 / 3), (0.5, 5 / 12), (1, 1 / 2), (None, 2 / 5)]:
        metric = TernaryJaccard(rows, tool_count=3, state_count=4, weight=weight)
        assert metric.contradictions(0, 1) == metric.contradictions(1, 0) == 1
        assert metric.matches(0, 1, expected)
        assert not metric.matches(1, 0, expected + 1e-6)


def test_ternary_fallback_requires_no_comparable_state() -> None:
    """Two opposing signs count even if only one row has positive evidence."""
    rows = [0b00_01_11, 0b00_00_01, 0b01_00_11, 0b00_10_01]
    metric = TernaryJaccard(rows, tool_count=2, state_count=2, weight=0.8)
    assert metric.matches(0, 1, 0.5) and not metric.matches(0, 1, 0.51)
    assert not metric.matches(0, 2, 0.21)
    assert metric.contradictions(0, 2) == 1
    assert metric.matches(0, 3, 0.5)
    state_only = TernaryJaccard([1, 2], tool_count=0, state_count=2, weight=1)
    assert not state_only.matches(0, 1, 0.01)
    with pytest.raises(ValueError):
        TernaryJaccard([0b01_01_11], tool_count=2, state_count=2, weight=0.5)


def test_medoid_belongs_to_the_cluster_and_breaks_ties_stably() -> None:
    """Choose the most central original vector even when IDs are not consecutive."""
    metric = Cosine(
        [Embedding(values=v) for v in [(1.0, 0.0), (-1.0, 0.0), (0.8, 0.6), (0.0, 1.0)]]
    )
    assert metric.medoid((0, 2, 3)) == 2
    assert metric.medoid((0, 3)) == 0
    assert metric.medoid((2,)) == 2


def test_inclusive_jaccard_boundary_does_not_round_away_a_neighbor() -> None:
    """Both clustering paths must retain seven shared features out of twenty-five."""
    small = (1 << 7) - 1
    full = (1 << 25) - 1
    metrics = [
        Jaccard([small, full]),
        TernaryJaccard([small, full], tool_count=25, state_count=1, weight=None),
        TernaryJaccard([small, full], tool_count=25, state_count=1, weight=0.5),
        TernaryJaccard(
            [full, small | ((full ^ small) << 25)], tool_count=0, state_count=25, weight=1
        ),
    ]
    for metric in metrics:
        assert metric.matches(0, 1, 0.28)
        assert metric.neighbors(0, 0.28) == [0, 1]
        assert not metric.matches(0, 1, 0.280001)
