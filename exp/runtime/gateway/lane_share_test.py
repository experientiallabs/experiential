"""Tests for strict per-organization lane share (``lane_share`` and its registry rules)."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable

import pytest

from exp.runtime.gateway.lane_saturation import DEFAULT_BOUND_OVERFLOW_FACTORS
from exp.runtime.gateway.lane_share import (
    BORROW_BACK_FACTOR,
    LaneShareCounter,
    LaneShareCounters,
    borrow_ceiling,
    effective_weight,
)
from exp.runtime.gateway.rung_admission import RungLoadRegistry, RungShed

KEY = ("deployment-a", "c" * 64)


def _registry(now: list[float], *, strict: bool = True) -> RungLoadRegistry:
    """Build a strict-share registry on a mutable fake clock."""
    return RungLoadRegistry(activity_window_seconds=10.0, clock=lambda: now[0], strict_share=strict)


def _reserve(
    registry: RungLoadRegistry,
    organization_id: str,
    *,
    bound: int = 4,
    weight: int = 1,
    force: bool = False,
    hard_bound: bool = False,
    overflow_ceiling: float | None = None,
    share_exempt: bool = False,
) -> str | RungShed:
    """Reserve one slot on ``KEY`` with fair share on, as every bounded rung does."""
    return registry.reserve(
        KEY,
        organization_id=organization_id,
        weight=weight,
        bound=bound,
        fair_share=True,
        force=force,
        hard_bound=hard_bound,
        overflow_ceiling=overflow_ceiling,
        share_exempt=share_exempt,
    )


def _fill(
    registry: RungLoadRegistry,
    organization_id: str,
    count: int,
    *,
    bound: int = 4,
    weight: int = 1,
    force: bool = False,
    overflow_ceiling: float | None = None,
) -> list[str]:
    """Reserve ``count`` slots that must all be admitted; return their tickets."""
    tickets: list[str] = []
    for _ in range(count):
        ticket = _reserve(
            registry,
            organization_id,
            bound=bound,
            weight=weight,
            force=force,
            overflow_ceiling=overflow_ceiling,
        )
        assert isinstance(ticket, str)
        tickets.append(ticket)
    return tickets


def _share_refused(result: str | RungShed) -> bool:
    """Whether a reservation came back as a strict share refusal."""
    return isinstance(result, RungShed) and result.share_refused and result.overflow_ceiling


def test_borrow_back_factor_is_the_paying_default_overflow_factor() -> None:
    """The borrow ceiling multiple stays pinned to the default bound's 1.25x."""
    assert BORROW_BACK_FACTOR == DEFAULT_BOUND_OVERFLOW_FACTORS[1]


@pytest.mark.parametrize(("bound", "ceiling"), [(1, 2), (2, 3), (4, 5), (8, 10), (32, 40)])
def test_borrow_ceiling_floors_and_keeps_at_least_one_slot_over(bound: int, ceiling: int) -> None:
    """1.25x the bound, floored to whole slots, never below bound + 1."""
    assert borrow_ceiling(bound) == ceiling


def test_effective_weight_is_the_cache_priority_formula() -> None:
    """Base weight without alpha; boosted by congestion times cached fraction with it."""
    assert effective_weight(3, 0.5, alpha=None, congestion=1.0) == 3.0
    assert effective_weight(3, 0.5, alpha=0.0, congestion=1.0) == 3.0
    assert effective_weight(2, 0.5, alpha=1.0, congestion=0.5) == pytest.approx(2.5)


class TestStrictRules:
    """The three rules on a default-shaped bound of four (borrow ceiling five)."""

    def test_an_organization_alone_uses_the_full_lane_as_before(self) -> None:
        """Rule 1: borrowable to the bound, then the ordinary bound shed."""
        now = [0.0]
        registry = _registry(now)
        _fill(registry, "a", 4)
        shed = _reserve(registry, "a")
        assert isinstance(shed, RungShed)
        assert shed.reason == "queue_bound"
        assert not shed.share_refused

    def test_two_equal_organizations_converge_to_equal_shares(self) -> None:
        """A flooder that took the lane alone gives slots back to a neighbor as they free."""
        now = [0.0]
        registry = _registry(now)
        flood = _fill(registry, "a", 4)
        _fill(registry, "b", 1)  # Borrow-back past the full bound.
        registry.release_ticket(flood.pop(0))
        assert _share_refused(_reserve(registry, "a"))  # b still waits below its share.
        for _ in range(6):
            registry.release_ticket(flood.pop(0))
            for organization_id in ("a", "b"):
                result = _reserve(registry, organization_id)
                if isinstance(result, str) and organization_id == "a":
                    flood.append(result)
        assert registry.inflight(KEY, "a") == 2
        assert registry.inflight(KEY, "b") == 2

    def test_weighted_organizations_converge_three_to_one(self) -> None:
        """Weights 3:1 on a bound of eight settle at 6:2."""
        now = [0.0]
        registry = _registry(now)
        flood = _fill(registry, "a", 8, bound=8, weight=3)
        # The neighbor borrows to its share of two (ceiling ten holds both).
        _fill(registry, "b", 2, bound=8)
        assert not isinstance(_reserve(registry, "b", bound=8), str)
        while registry.inflight(KEY, "a") > 6:
            registry.release_ticket(flood.pop(0))
        assert registry.inflight(KEY, "a") == 6
        assert registry.inflight(KEY, "b") == 2
        assert registry.inflight(KEY) == 8

    def test_the_waiting_organization_gets_the_next_free_slot(self) -> None:
        """Past the borrow ceiling the neighbor waits; the next freed slot is its."""
        now = [0.0]
        registry = _registry(now)
        flood = _fill(registry, "a", 4)
        _fill(registry, "b", 1)
        assert isinstance(_reserve(registry, "b"), RungShed)  # At the ceiling of five.
        registry.release_ticket(flood.pop(0))
        assert _share_refused(_reserve(registry, "a"))
        assert isinstance(_reserve(registry, "b"), str)

    def test_an_over_share_organization_takes_nothing_while_another_waits(self) -> None:
        """Rule 2 refuses even below the bound, and lifts once the neighbor leaves."""
        now = [0.0]
        registry = _registry(now)
        _fill(registry, "a", 2)
        shed = _reserve(registry, "b")  # Marks b active; it holds a slot below share.
        assert isinstance(shed, str)
        registry.release_ticket(shed)
        assert _share_refused(_reserve(registry, "a"))
        now[0] += 11.0  # b's activity window lapses with nothing in flight.
        _fill(registry, "a", 2)

    def test_a_priority_over_share_organization_gets_no_overflow_while_another_waits(
        self,
    ) -> None:
        """A forced priority pass (1.5x ceiling) is refused past its share while b waits."""
        now = [0.0]
        registry = _registry(now)
        flood = _fill(registry, "a", 4)
        _fill(registry, "b", 1)
        registry.release_ticket(flood.pop(0))
        forced = _reserve(registry, "a", force=True, overflow_ceiling=6.0)
        assert _share_refused(forced)
        unforced = _reserve(registry, "a")
        assert _share_refused(unforced)
        now[0] += 11.0  # b still holds a slot below its share: it still waits.
        assert _share_refused(_reserve(registry, "a", force=True, overflow_ceiling=6.0))

    def test_a_priority_organization_alone_overflows_as_before(self) -> None:
        """Without a waiting neighbor the forced pass reaches its ceiling exactly as today."""
        now = [0.0]
        registry = _registry(now)
        _fill(registry, "a", 4)
        _fill(registry, "a", 2, force=True, overflow_ceiling=6.0)
        capped = _reserve(registry, "a", force=True, overflow_ceiling=6.0)
        assert isinstance(capped, RungShed)
        assert capped.overflow_ceiling
        assert not capped.share_refused

    def test_borrow_back_stops_at_the_ceiling(self) -> None:
        """Rule 3 admits an under-share neighbor to 1.25x the bound and not past it."""
        now = [0.0]
        registry = _registry(now)
        _fill(registry, "a", 8, bound=8)
        _fill(registry, "b", 2, bound=8)
        assert registry.inflight(KEY) == 10
        shed = _reserve(registry, "c", bound=8)
        assert isinstance(shed, RungShed)
        assert shed.reason == "queue_bound"

    def test_a_leaving_organization_frees_its_share(self) -> None:
        """Rule 4: once the window lapses with nothing in flight, the share redistributes."""
        now = [0.0]
        registry = _registry(now)
        _fill(registry, "a", 2)
        leaving = _fill(registry, "b", 2)
        for ticket in leaving:
            registry.release_ticket(ticket)
        assert _share_refused(_reserve(registry, "a"))
        now[0] += 10.5
        _fill(registry, "a", 2)
        assert registry.inflight(KEY, "a") == 4

    def test_an_exempt_reservation_skips_strict_share_but_counts(self) -> None:
        """A continuation keeps today's decision and still adds to its holding."""
        now = [0.0]
        registry = _registry(now)
        _fill(registry, "a", 2)
        _fill(registry, "b", 1)
        assert _share_refused(_reserve(registry, "a", force=True))
        assert isinstance(_reserve(registry, "a", force=True, share_exempt=True), str)
        assert registry.inflight(KEY, "a") == 3


class TestCounters:
    """Per (rung, organization) refusal and borrow counts, bounded per rung."""

    def test_registry_counts_refusals_and_borrows_per_organization_and_rung(self) -> None:
        """Counts land on the right organization; the rung aggregate sums them."""
        now = [0.0]
        registry = _registry(now)
        flood = _fill(registry, "a", 4)
        _fill(registry, "b", 1)
        registry.release_ticket(flood.pop(0))
        _reserve(registry, "a")
        _reserve(registry, "a")
        assert sorted(registry.share_counters(), key=lambda c: str(c.organization_id)) == [
            LaneShareCounter(KEY[0], KEY[1], "a", 2, 0),
            LaneShareCounter(KEY[0], KEY[1], "b", 0, 1),
        ]
        assert registry.share_counters(per_rung=True) == [
            LaneShareCounter(KEY[0], KEY[1], None, 2, 1)
        ]

    def test_counters_stay_empty_with_strict_share_off(self) -> None:
        """The switch off never counts (nothing is refused or borrowed)."""
        now = [0.0]
        registry = _registry(now, strict=False)
        _fill(registry, "a", 4)
        _reserve(registry, "b")
        assert registry.share_counters() == []
        assert registry.share_counters(per_rung=True) == []

    def test_per_organization_entries_are_bounded_and_the_aggregate_is_not(self) -> None:
        """The least recently counted organization is evicted; the aggregate keeps it."""
        counters = LaneShareCounters(organizations_per_rung=2)
        for organization_id in ("a", "b", "a", "c"):
            counters.record(KEY, organization_id, "refuse")
        assert {c.organization_id for c in counters.per_organization()} == {"a", "c"}
        assert counters.per_rung() == [LaneShareCounter(KEY[0], KEY[1], None, 4, 0)]


def _trace(seed: int, factory: Callable[[Callable[[], float]], RungLoadRegistry]) -> str:
    """Drive a randomized reservation sequence and digest every decision."""
    rng = random.Random(seed)
    now = [0.0]
    registry = factory(lambda: now[0])
    tickets: list[str] = []
    outcomes: list[str] = []
    for _ in range(3000):
        draw = rng.random()
        if draw < 0.15 and tickets:
            registry.release_ticket(tickets.pop(rng.randrange(len(tickets))))
            outcomes.append("r")
            continue
        if draw < 0.25:
            now[0] += rng.choice((0.1, 1.0, 4.0, 11.0))
            outcomes.append("t")
            continue
        key = (rng.choice(("d1", "d2")), "c")
        bound = rng.choice((None, 3, 4, 8))
        force = rng.random() < 0.25
        result = registry.reserve(
            key,
            organization_id=rng.choice("abcd"),
            weight=rng.choice((1, 1, 3)),
            bound=bound,
            fair_share=rng.random() < 0.9,
            requests_per_minute=rng.choice((None, None, 40)),
            tokens_per_minute=rng.choice((None, 5000)),
            cache_priority_alpha=rng.choice((None, 0.5)),
            reserved_tokens=rng.choice((0, 300)),
            warm_session=rng.random() < 0.7,
            fresh_spill_fraction=rng.choice((None, 0.75)),
            force=force,
            hard_bound=rng.random() < 0.3,
            overflow_ceiling=rng.choice((None, 5.0, 10.0)) if force else None,
            rate_retry=force and rng.random() < 0.2,
            fast=rng.random() < 0.05,
        )
        if isinstance(result, RungShed):
            outcomes.append(
                f"s:{result.reason}:{result.overflow_ceiling}:{result.default_bound}:"
                f"{result.learned_requests_per_minute}"
            )
        else:
            tickets.append(result)
            outcomes.append("a")
    return hashlib.sha256("|".join(outcomes).encode()).hexdigest()


# Digests recorded from the registry BEFORE strict lane share existed (same
# generator, same seeds): the switch off must reproduce every decision.
_PRE_STRICT_DIGESTS = {
    1: "f575c5a156b13f58f3a9e600c90341fc8fb9ed4c0ed4cfabc8acc072546fe4bf",
    2: "931525452a0a89a6ed8c2935458c929d02f60a85944a05a892487975fb05cc3a",
    3: "9d492175607c3f6ccd2f7e416bff026598f2dd64fd388369ca0e51cd15abc11a",
}


@pytest.mark.parametrize("seed", sorted(_PRE_STRICT_DIGESTS))
@pytest.mark.parametrize("explicit_off", [False, True])
def test_switch_off_reproduces_every_pre_strict_decision(seed: int, explicit_off: bool) -> None:
    """Strict share off (default or explicit) makes byte-identical decisions to before."""

    def factory(clock: Callable[[], float]) -> RungLoadRegistry:
        """Create a load registry with the selected share policy."""
        if explicit_off:
            return RungLoadRegistry(clock=clock, default_bound=4, strict_share=False)
        return RungLoadRegistry(clock=clock, default_bound=4)

    assert _trace(seed, factory) == _PRE_STRICT_DIGESTS[seed]


def test_switch_on_changes_decisions_on_the_same_sequence() -> None:
    """The digest guard is sensitive: strict share on diverges on the same trace."""
    digest = _trace(
        1, lambda clock: RungLoadRegistry(clock=clock, default_bound=4, strict_share=True)
    )
    assert digest != _PRE_STRICT_DIGESTS[1]
