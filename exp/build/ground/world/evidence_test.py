"""Check that compiler evidence excludes private trajectories and held-out observations."""

from collections import Counter

from exp.build.ground.world.evidence import Signature, _select


def test_component_diversity_and_failures_survive_a_frequent_retry_loop() -> None:
    """Use only tag combinations that occurred together, including uncommon ones."""
    counts: Counter[Signature] = Counter()
    for i in range(1, 180):
        counts[((i, i), ("FIELD",))] = 200 - i
    counts[((3, 1), ("FIELD", "MARK"))] = 1
    counts[((1, -4), None)] = 3
    counts[((2, 3), ("PHASE",))] = 1
    selected = _select(counts)
    assert len(selected) == 96
    assert [[3, 1], 1, ["FIELD", "MARK"]] in selected
    assert [[1, -4], 3] in selected
    assert [[2, 3], 1, ["PHASE"]] in selected
    assert _select(Counter(dict(reversed(list(counts.items()))))) == selected
