"""Hybrid diversity, stable sampling and leakage-aware pilot checks."""

from exp.build.analyze.tagging.contracts import TaggingConfig
from exp.build.analyze.tagging.sampling import discovery_samples, pilot_views
from exp.build.analyze.tagging.service_test import request_views


def test_draw_determinism_and_coverage() -> None:
    """Find the rarest structural features without counting duplicate keys twice."""
    views = request_views(100)
    config = TaggingConfig(seed=42, author_size=8, pilot_size=8)
    initial = discovery_samples(views, config)
    outside = [i for i, v in enumerate(views) if v.request_id not in initial.author.request_ids]
    a, b, c = outside[:3]
    updated = list(views)
    updated[a] = views[a].model_copy(update={"features": ("x", "y", "z")})
    updated[b] = views[b].model_copy(update={"features": ("x", "y", "x", "y")})
    updated[c] = views[c].model_copy(update={"features": ("w", "v")})
    sampled = discovery_samples(tuple(updated), config)
    assert sampled == discovery_samples(tuple(reversed(updated)), config)
    assert initial.author.random_ids == sampled.author.random_ids
    assert sampled.author.diversity_ids[:2] == (views[a].request_id, views[c].request_id)
    assert sampled.request_overlap == sampled.group_overlap == 0
    assert len(sampled.pilot.random_ids) == len(sampled.pilot.diversity_ids) == 4


def test_partial_overlap_and_conversation_membership() -> None:
    """Large requests for an independent pilot use all distinct groups before overlap."""
    views = request_views(8)
    config = TaggingConfig(author_size=3, pilot_size=7, seed=123)
    samples = discovery_samples(views, config)
    assert samples.group_overlap == samples.request_overlap == 2
    assert len(set(samples.pilot.request_ids)) == 7
    repeated = tuple(v.model_copy(update={"group_id": "g"}) for v in views)
    assert discovery_samples(repeated, config).group_overlap == 7
    capped = discovery_samples(views, TaggingConfig())
    assert capped.author.shortfall == capped.pilot.shortfall == 248
    assert capped.request_overlap == 8
    first = next(v for v in views if v.request_id == samples.author.random_ids[0])
    conversation = first.model_copy(
        update={"level": "conversation", "unit_id": first.conversation_id}
    )
    call = first.model_copy(update={"level": "call", "unit_id": "call"})
    actual = pilot_views((conversation, *views, call), samples.author)
    assert conversation in actual and call in actual and len(actual) == 5
