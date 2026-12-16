"""Project first-pass analysis spend from local evidence without authorizing any calls."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence
from math import ceil

from exp.build.analyze.base import AnalysisModels, EvidenceView, Level, Views, estimate_tokens
from exp.build.analyze.contracts import AnalysisBinding, AnalysisResult, RerunFrom
from exp.build.analyze.families.review import forecast_review
from exp.build.analyze.tagging.authoring import DEDUPLICATE, ERROR_AUTHOR
from exp.build.analyze.tagging.contracts import Purpose, Question, TaggingConfig
from exp.build.analyze.tagging.sampling import discovery_samples, pilot_views
from exp.build.analyze.tagging.scoring import question_layout
from exp.build.analyze.verify import family_views
from exp.build.analyze.views import view_variants
from exp.build.base.costs import TokenForecast
from exp.common.core.artifacts import stable_id

_CHILD_SAMPLE = 64


class _Sizes:
    """Reuse token counts across scopes without keeping rendered prompts in a cache."""

    def __init__(self) -> None:
        """Start a new measurement cache for this preflight only."""
        self._sizes: dict[tuple[Level, str], list[int]] = {}

    def measure(self, view: EvidenceView, room: int) -> int:
        """Use the first fitting rendering, charging available space for an infeasible guess."""
        key = view.level, view.unit_id
        sizes = self._sizes.setdefault(key, [])
        for tokens in sizes:
            if tokens <= room:
                return tokens
        for index, candidate in enumerate(view_variants(view)):
            if index < len(sizes):
                continue
            tokens = estimate_tokens(candidate.state)
            sizes.append(tokens)
            if tokens <= room:
                return tokens
        return room


def _groups(requests: Views, maximum: int) -> dict[str, Views]:
    """Approximate memberships by tool inventory until the review actually runs."""
    buckets: dict[tuple[str, ...], list[EvidenceView]] = {}
    for request in requests:
        names = tuple(k for k in request.features if k.startswith("available:"))
        key = names or tuple(k for k in request.features if k.startswith("called:"))
        buckets.setdefault(key, []).append(request)
    groups: list[list[EvidenceView]] = []
    for bucket in sorted(buckets.values(), key=len, reverse=True):
        if len(groups) < maximum:
            groups.append(bucket)
        else:
            min(groups, key=len).extend(bucket)
    return {
        stable_id("family", sorted(v.request_id for v in group)): tuple(group) for group in groups
    }


def _decisions(
    work: TokenForecast,
    views: Views,
    known: Sequence[Question],
    proposed: int,
    purpose: Purpose,
    context: int,
    sizes: _Sizes,
    seed: int,
) -> None:
    """Price each applicable state once per question, packing calls by actual level.

    Divide unknown questions evenly over populated levels named in the author
    instructions. Measure every request and conversation. Estimate longer
    invocation-level populations with a reproducible uniform sample per level.
    """
    levels: tuple[Level, ...] = (
        ("request", "conversation")
        if purpose == "environment"
        else ("request", "call", "action", "observation")
    )
    rows: dict[Level, list[EvidenceView]] = defaultdict(list)
    for view in views:
        rows[view.level].append(view)
    available = [level for level in levels if level in rows]
    extras = {
        level: (proposed + len(available) - 1 - i) // len(available)
        for i, level in enumerate(available)
    }
    for level, members in rows.items():
        questions = [q for q in known if q.level == level]
        count = len(questions) + extras.get(level, 0)
        if not count:
            continue
        layout = question_layout(questions, context, projected=extras.get(level, 0))
        sample = members
        if level not in ("conversation", "request") and len(members) > _CHILD_SAMPLE:
            sample = random.Random(seed).sample(members, _CHILD_SAMPLE)
        measured = sum(sizes.measure(v, layout.room) for v in sample)
        state = round(measured * len(members) / len(sample))
        work.calls += len(members) * layout.calls
        work.input_tokens += state * count + len(members) * layout.text_tokens
        work.output_tokens += len(members) * count


def _scope(
    work: dict[str, TokenForecast],
    views: Views,
    config: TaggingConfig,
    models: AnalysisModels,
    sizes: _Sizes,
    purpose: Purpose,
    family: str | None = None,
) -> None:
    """Measure pilot and retained columns for one shared or family-specific bank."""
    known = config.bank.select(purpose, family) if config.bank else ()
    cap, candidates = config.limits(purpose, family)
    environment = purpose == "environment"
    scoring = "tagging.environment" if environment else "errors.score"
    added = 0
    if config.mode != "fixed" and cap > len(known):
        samples = discovery_samples(views, config)
        pilot = pilot_views(views, samples.pilot)
        role = "discovery.pilot" if environment else "errors.pilot"
        _decisions(
            work[role],
            pilot,
            known if environment else (),
            candidates,
            purpose,
            models.context_tokens(role),
            sizes,
            config.seed,
        )
        added = min(cap - len(known), candidates)
        if family is not None:
            requests = {v.request_id: v for v in views if v.level == "request"}
            examples = tuple(requests[k] for k in samples.author.request_ids)
            _family_author(work[ERROR_AUTHOR], examples, candidates, config, models, sizes)
        if not environment:
            retained = len(known) + (config.shared_error_limit if family else 0)
            if candidates + retained > 1:
                dedup = work[DEDUPLICATE]
                dedup.calls += 1
                dedup.input_tokens += min(
                    models.context_tokens(DEDUPLICATE), 192 + 40 * (candidates + retained)
                )
                dedup.output_tokens += min(models.output_tokens(DEDUPLICATE), 16 + 4 * candidates)
    if added or known:
        _decisions(
            work[scoring],
            views,
            known,
            added,
            purpose,
            models.context_tokens(scoring),
            sizes,
            config.seed,
        )


def _family_author(
    work: TokenForecast,
    examples: Views,
    candidates: int,
    config: TaggingConfig,
    models: AnalysisModels,
    sizes: _Sizes,
) -> None:
    """Pack provisional family examples with room for the projected shared error bank."""
    header = 384 + 40 * config.shared_error_limit
    room = max(1, models.context_tokens(ERROR_AUTHOR) - header - 1024)
    output = max(1, min(models.output_tokens(ERROR_AUTHOR), room // 3, 32 + candidates * 192))
    room = max(1, room - output)
    batches = max(1, ceil(candidates / max(1, (output - 32) // 192)))
    tokens = sum(sizes.measure(view, room) for view in examples)
    calls = min(len(examples), max(batches, ceil(tokens / room)))
    work.calls += calls
    work.input_tokens += tokens + calls * header
    work.output_tokens += min(output * calls, calls * 8 + candidates * 56)


def forecast_work(
    views: Views,
    binding: AnalysisBinding,
    models: AnalysisModels,
    authors: dict[str, TokenForecast],
    baseline: AnalysisResult | None,
    rerun_from: RerunFrom | None,
) -> dict[str, TokenForecast]:
    """Combine measured shared author batches with projected membership and scoring work.

    Exact saved columns and reviewed families take precedence for selective
    recomputation. Each request participates in at most one family draw.
    """
    policy = binding.policy
    config = policy.tagging
    spec = policy.clustering.request
    assert spec is not None
    sizes = _Sizes()
    work: dict[str, TokenForecast] = defaultdict(TokenForecast, authors)
    requests = tuple(v for v in views if v.level == "request")
    if baseline and rerun_from == "tagging":
        fixed = config.model_copy(update={"mode": "fixed", "bank": baseline.environment.bank})
        _scope(work, views, fixed, models, sizes, "environment")
    elif rerun_from in (None, "discovery"):
        _scope(work, views, config, models, sizes, "environment")
    if baseline and rerun_from == "errors":
        index = {v.request_id: v for v in requests}
        groups = {f.family_id: tuple(index[k] for k in f.members) for f in baseline.review.families}
    else:
        groups = _groups(requests, spec.max_clusters)
        work["review"] = forecast_review(
            tuple(groups.values()),
            policy.review,
            models,
            sizes.measure,
            seed=config.seed,
            random_fraction=config.random_fraction,
        )
    if baseline is None or rerun_from == "errors":
        _scope(work, views, config, models, sizes, "error")
    else:
        work.pop(ERROR_AUTHOR, None)
    for family, members in groups.items():
        if config.mode == "fixed" and config.bank and not config.bank.select("error", family):
            continue
        subset = family_views(views, tuple(v.request_id for v in members))
        _scope(work, subset, config, models, sizes, "error", family)
    return work
