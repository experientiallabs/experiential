"""Reproducible question discovery samples with explicit overlap and shortfalls."""

from exp.build.analyze.base import Views, sample_views
from exp.build.analyze.tagging.contracts import Sample, Samples, TaggingConfig


def _draw(
    views: Views,
    size: int,
    seed: int,
    fraction: float,
    avoid: frozenset[str] = frozenset(),
) -> Sample:
    """Prefer unused groups, retaining the earlier draw's coverage when filling shortfalls."""
    preferred = tuple(v for v in views if v.group_id not in avoid)
    count = min(size, len(views))
    random_count = round(count * fraction)
    if len(preferred) >= count:
        selected = sample_views(preferred, size, seed, fraction)
    else:
        # Every available independent request must be included. Count the
        # random draw once across the two pools, before coverage selection.
        first = min(random_count, len(preferred))
        selected = sample_views(preferred, len(preferred), seed, first / max(1, len(preferred)))
        covered = {feature for view in selected for feature in view.features}
        remaining = tuple(
            view.model_copy(
                update={"features": tuple(k for k in view.features if k not in covered)}
            )
            for view in views
            if view.group_id in avoid
        )
        need = count - len(selected)
        selected += sample_views(remaining, need, seed, (random_count - first) / need)
    return Sample(
        requested=size,
        random_ids=tuple(v.request_id for v in selected[:random_count]),
        diversity_ids=tuple(v.request_id for v in selected[random_count:]),
        group_ids=tuple(v.group_id for v in selected),
    )


def discovery_samples(views: Views, config: TaggingConfig) -> Samples:
    """Choose author examples and a separate pilot without partitioning the corpus.

    Args:
        views: Canonical evidence for the whole corpus or one approved family.
        config: Independent size limits and shared sampling policy.

    Returns:
        Request identities, original leakage groups and exact overlap counts.

    Raises:
        ValueError: Request identities are missing or duplicated.
    """
    requests = tuple(v for v in views if v.level == "request")
    if not requests:
        raise ValueError("No request views available. Supply prepared requests for discovery.")
    author = _draw(requests, config.author_size, config.seed, config.random_fraction)
    groups = frozenset(author.group_ids)
    pilot = _draw(requests, config.pilot_size, config.seed + 1, config.random_fraction, groups)
    return Samples(
        author=author,
        pilot=pilot,
        group_overlap=sum(g in groups for g in pilot.group_ids),
        request_overlap=len(set(pilot.request_ids).intersection(author.request_ids)),
    )


def pilot_views(views: Views, sample: Sample) -> Views:
    """Retain sampled requests, their own children and each conversation's shared context."""
    requests = set(sample.request_ids)
    parents = {
        v.conversation_id for v in views if v.level == "request" and v.request_id in requests
    }
    return tuple(
        view
        for view in views
        if (
            view.conversation_id in parents
            if view.level == "conversation"
            else view.request_id in requests
        )
    )
