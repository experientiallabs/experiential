"""Strict per-organization lane share: the opt-in rules and their counters.

Weighted fair share on a bounded rung (``rung_admission``) is soft by
construction: an over-share organization shed with ``fair_share_shed`` is
force-admitted anyway once its ladder is exhausted (``lane_saturation``), so
one organization flooding a lane fills it (a priority caller past it, to its
overflow ceiling) and a neighbor arriving at the full rung is refused with the
``lane_saturated`` 429. With strict lane share on (``RungLoadRegistry(
strict_share=True)``, threaded from ``NativeControlPlane(strict_lane_share=)``)
every bounded rung, authored or the worker default, follows three rules on a
request's first dispatch, keyed by the authenticated organization:

1. Borrowable: an organization alone on the rung uses the whole bound, as
   before strict share existed.
2. Hard while another waits: an organization already at its weighted share
   (``holding + 1 > share``) is refused while another organization is WAITING
   (active within the activity window and holding less than its own share).
   The refusal is hard (``RungShed.share_refused``, a hit overflow ceiling):
   no overflow or forced pass admits it, free or priority, so the caller gets
   the retryable ``lane_saturated`` 429 and freed slots go to the waiting
   organization.
3. Borrow-back: an under-share organization arriving at a FULL rung while
   another organization holds more than its share is admitted past the bound,
   up to ``borrow_ceiling(bound)`` (1.25x, floored, at least one slot over),
   so a trickling neighbor is not refused for slots the flooder took while it
   was alone. The ceiling keeps the 2026-09-19 protection: 1.25 x half the
   worker's permits never holds every permit.

A departed organization's share redistributes once its activity window lapses
with nothing in flight (the registry's ordinary recency pruning).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

# The borrow-back ceiling as a multiple of the bound. Pinned equal to the paying
# level of ``lane_saturation.DEFAULT_BOUND_OVERFLOW_FACTORS`` by test (a direct
# import would cycle through ``rung_admission``).
BORROW_BACK_FACTOR = 1.25

# Per-organization counter entries kept per rung (least recently counted
# evicted first). The per-rung aggregate is never evicted.
SHARE_COUNTER_ORGANIZATIONS_PER_RUNG = 256

ShareVerdict = Literal["refuse", "borrow"]


@dataclass(frozen=True)
class LaneShareCounter:
    """Monotonic strict-share counts for one rung, per organization or in aggregate.

    Attributes:
        deployment_id: The rung's deployment id.
        connection: The rung's credentialed connection identity.
        organization_id: The counted organization, or ``None`` for the rung's
            aggregate over every organization (including evicted ones).
        share_refusals: Reservations refused for holding the share while
            another organization waited.
        share_borrows: Reservations admitted past a full bound by borrow-back.
    """

    deployment_id: str
    connection: str
    organization_id: str | None
    share_refusals: int
    share_borrows: int


def effective_weight(
    weight: int, cached_fraction: float, *, alpha: float | None, congestion: float
) -> float:
    """Return one organization's admission weight with the cache-priority term.

    ``weight * (1 + alpha * congestion * cached_fraction)``: the boost is zero
    for an organization with no cache signal, zero on an idle rung, and grows
    with both the rung's congestion and how much of the organization's settled
    input the provider served from cache. ``alpha`` off returns the base weight
    so authored fairness without the term is byte-identical to before. Shared
    by the soft fair share (``rung_admission``) and strict share.

    Args:
        weight: The organization's base fair-share weight.
        cached_fraction: The organization's live cache estimate (0 when none).
        alpha: The rung's authored ``cache_priority_alpha``, if any.
        congestion: The rung's in-flight total over its bound.

    Returns:
        The effective (float) weight used by share arithmetic.
    """
    if alpha is None or alpha <= 0.0:
        return float(weight)
    return weight * (1.0 + alpha * congestion * cached_fraction)


def borrow_ceiling(bound: int) -> int:
    """The in-flight count a borrow-back admission may reach on one rung.

    Args:
        bound: The rung's effective bound (authored or the worker default).

    Returns:
        ``floor(bound * BORROW_BACK_FACTOR)``, at least ``bound + 1``.
    """
    return max(bound + 1, math.floor(bound * BORROW_BACK_FACTOR))


class ShareLoad(Protocol):
    """Per-organization state read by the strict share calculation from ``rung_load``."""

    inflight: int
    fast: int
    weight: int
    last_seen: float


def strict_share_verdict(
    organizations: Mapping[str, ShareLoad],
    requester: ShareLoad,
    weight_of: Callable[[str, int], float],
    *,
    active_since: float,
    regular_only: bool,
    bound: int,
    occupied: int,
    force: bool,
) -> ShareVerdict | None:
    """Decide one reservation under strict share; ``None`` defers to the usual rules.

    Args:
        organizations: The rung's per-organization state, the requester included.
        requester: The requesting organization's entry in ``organizations``.
        weight_of: ``(organization_id, base weight) -> effective weight``.
        active_since: Organizations seen at or after this instant (or holding
            slots) are active; the rest hold no share.
        regular_only: Count only regular (non-``:fast``) reservations as held.
        bound: The rung's effective bound.
        occupied: The in-flight count the bound is judged against.
        force: The reservation is a forced pass (borrow-back never applies;
            the refusal does).

    Returns:
        ``"refuse"`` for an over-share requester while another waits,
        ``"borrow"`` for an under-share requester at a full rung another
        organization over-holds (below the ceiling), else ``None``.
    """
    entries = [
        (
            load is requester,
            load.inflight - (load.fast if regular_only else 0),
            weight_of(organization_id, load.weight),
        )
        for organization_id, load in organizations.items()
        if load.inflight > 0 or load.last_seen >= active_since
    ]
    total_weight = sum(weight for _is_requester, _holding, weight in entries)
    over_share = waiting = other_over = False
    for is_requester, holding, weight in entries:
        share = bound * weight / total_weight
        if is_requester:
            over_share = holding + 1 > share
        elif holding < share:
            waiting = True
        elif holding > share:
            other_over = True
    if over_share and waiting:
        return "refuse"
    if (
        not force
        and not over_share
        and other_over
        and bound <= occupied
        and occupied + 1 <= borrow_ceiling(bound)
    ):
        return "borrow"
    return None


class LaneShareCounters:
    """Bounded in-memory strict-share counters keyed by rung and organization.

    Not locked: the owning registry calls every method under its own lock.
    """

    def __init__(self, organizations_per_rung: int = SHARE_COUNTER_ORGANIZATIONS_PER_RUNG) -> None:
        """Start empty, keeping at most ``organizations_per_rung`` org entries per rung."""
        self._limit = organizations_per_rung
        self._totals: dict[tuple[str, str], list[int]] = {}
        self._organizations: dict[tuple[str, str], OrderedDict[str, list[int]]] = {}

    def record(self, key: tuple[str, str], organization_id: str, verdict: ShareVerdict) -> None:
        """Count one refusal or borrow for ``organization_id`` on rung ``key``."""
        slot = 0 if verdict == "refuse" else 1
        self._totals.setdefault(key, [0, 0])[slot] += 1
        organizations = self._organizations.setdefault(key, OrderedDict())
        counts = organizations.setdefault(organization_id, [0, 0])
        counts[slot] += 1
        organizations.move_to_end(organization_id)
        while len(organizations) > self._limit:
            organizations.popitem(last=False)

    def per_organization(self) -> list[LaneShareCounter]:
        """Return every retained per-organization counter."""
        return [
            LaneShareCounter(key[0], key[1], organization_id, counts[0], counts[1])
            for key, organizations in self._organizations.items()
            for organization_id, counts in organizations.items()
        ]

    def per_rung(self) -> list[LaneShareCounter]:
        """Return each rung's aggregate counter (``organization_id=None``)."""
        return [
            LaneShareCounter(key[0], key[1], None, counts[0], counts[1])
            for key, counts in self._totals.items()
        ]
