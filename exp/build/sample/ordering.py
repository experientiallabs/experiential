"""Seeded sampling over compact request identities and overlapping feature sets."""

from __future__ import annotations

import random
from collections import Counter, defaultdict, deque
from collections.abc import Iterator, Mapping

from exp.build.sample.contracts import Candidate


def _cover(
    rows: list[Candidate],
    labels: Mapping[str, tuple[str, ...]],
    counts: Counter[str],
    seen: set[str],
    rng: random.Random,
) -> Iterator[Candidate]:
    """Offer the least represented label, using a seeded tie order across labels.

    Each row is queued for all its matching labels. The caller tracks actual
    admissions, so rejected or deferred requests never satisfy coverage.
    """
    queues: dict[str, deque[Candidate]] = defaultdict(deque)
    for row in rows:
        for label in labels[row.request_id]:
            queues[label].append(row)
    keys = sorted(queues)
    rng.shuffle(keys)
    priority = {key: i for i, key in enumerate(keys)}
    while queues:
        label = min(queues, key=lambda k: (counts[k], priority[k]))
        queue = queues[label]
        while queue and queue[0].input_id in seen:
            queue.popleft()
        if not queue:
            del queues[label]
            continue
        yield queue.popleft()


def ordered(
    matches: list[Candidate],
    *,
    seed: int,
    labels: Mapping[str, tuple[str, ...]],
    ranks: Mapping[str, float],
    unusable: set[str],
    limit: int | None = None,
) -> Iterator[Candidate]:
    """Yield distinct inputs, preferring independent groups unless explicitly ranked.

    Shuffle recordings before collapsing equal cutoffs. This weights the first
    draw by observed frequency without allowing duplicates to consume the limit.
    A second pass lets substantive continuations use any remaining capacity.
    Check family capacity before claiming the input so a recording in another
    family can still represent it. Only usable cutoffs fill a family slot.
    """
    # An incomplete copy must not spend an attempt or hide an eligible
    # recording. Retain one rejection for cutoffs with no usable recordings.
    usable_inputs = {r.input_id for r in matches if r.request_id not in unusable}
    rows = sorted(
        (r for r in matches if r.request_id not in unusable or r.input_id not in usable_inputs),
        key=lambda r: (r.environment.environment_id, r.request_id),
    )
    rng = random.Random(seed)
    if ranks:
        rows.sort(key=lambda r: -ranks[r.request_id])
    else:
        rng.shuffle(rows)
    admitted: Counter[str] = Counter()
    groups: set[str] = set()
    counts: Counter[str] = Counter()
    deferred: list[Candidate] = []
    seen: set[str] = set()
    queued: set[str] = set()
    for batch in (rows, deferred):
        stream = _cover(batch, labels, counts, seen, rng) if labels else iter(batch)
        for row in stream:
            family = row.environment.family_id
            if limit is not None and admitted[family] >= limit:
                continue
            if row.input_id in seen:
                continue
            if batch is rows and not ranks and row.leakage_group_id in groups:
                if row.request_id not in queued:
                    deferred.append(row)
                    queued.add(row.request_id)
                continue
            seen.add(row.input_id)
            yield row
            if row.request_id not in unusable:
                admitted[family] += 1
                groups.add(row.leakage_group_id)
                if labels:
                    counts.update(labels[row.request_id])
