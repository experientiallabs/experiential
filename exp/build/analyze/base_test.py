"""Coverage and determinism of local hybrid sampling."""

import random

import pytest

from exp.build.analyze.base import EvidenceView, estimate_tokens, sample_views
from exp.common.core.artifacts import canonical_json_bytes
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens


def _unit(index: int, *features: str) -> EvidenceView:
    """Construct one distinguishable request with structural metadata."""
    return EvidenceView(
        level="request",
        unit_id=f"r{index}",
        request_id=f"r{index}",
        conversation_id="conversation",
        group_id="group",
        state={},
        features=features,
    )


def test_greedy_recomputes_coverage_and_ignores_repeated_features() -> None:
    """A second near-duplicate loses to a request covering different structure."""
    views = (_unit(0, "x", "y", "z"), _unit(1, "x", "y"), _unit(2, "w", "w", "w", "w"))
    assert sample_views(views, 2, 0, 0) == (views[0], views[2])
    assert sample_views(views, 4, 8) == sample_views(views[::-1], 4, 8)
    assert len(sample_views(views, 5, 1)) == 3
    assert sample_views(views, 0, 1) == ()
    with pytest.raises(ValueError, match="Duplicate"):
        sample_views(views + views, 1, 1)
    with pytest.raises(ValueError, match="fraction"):
        sample_views(views, 1, 1, 1.1)


def test_context_estimate_counts_the_serialized_prompt_locally() -> None:
    """Count escaped JSON, Unicode and special token strings as ordinary prompt text."""
    state = {"message": 'Order "café"\n<|endoftext|> delivered. ' * 40}
    encoded = canonical_json_bytes(state)
    assert estimate_tokens(state) == count_reservation_tokens(encoded.decode()) < len(encoded)


def test_seeded_prefix_precedes_distinct_additions() -> None:
    """Select the seeded half first and use only the remaining pool for diversity."""
    views = tuple(_unit(i, str(i % 3)) for i in range(8))
    pool = list(views)
    random.Random(1).shuffle(pool)
    selected = sample_views(views, 4, 1)
    assert selected[:2] == tuple(pool[:2])
    assert len({v.unit_id for v in selected}) == 4
    assert {v.features for v in selected} == {v.features for v in views}
