"""Fairness, bound, rate-window, calibration, and release tests for rung admission."""

from __future__ import annotations

import pytest

from exp.runtime.gateway.rung_admission import RungLoadRegistry, RungShed

_KEY = ("dep-house", "connection-sha")


def _registry(now: list[float]) -> RungLoadRegistry:
    """Build a registry on a mutable fake clock."""
    return RungLoadRegistry(activity_window_seconds=10.0, clock=lambda: now[0])


def _reserve(
    registry: RungLoadRegistry,
    organization_id: str,
    *,
    weight: int = 1,
    bound: int | None = 4,
    fair_share: bool = False,
    requests_per_minute: int | None = None,
    tokens_per_minute: int | None = None,
    cache_priority_alpha: float | None = None,
    reserved_tokens: int = 0,
    warm_session: bool = True,
    fresh_spill_fraction: float | None = None,
    force: bool = False,
) -> str | RungShed:
    """Reserve one slot on the shared test rung."""
    return registry.reserve(
        _KEY,
        organization_id=organization_id,
        weight=weight,
        bound=bound,
        fair_share=fair_share,
        requests_per_minute=requests_per_minute,
        tokens_per_minute=tokens_per_minute,
        cache_priority_alpha=cache_priority_alpha,
        reserved_tokens=reserved_tokens,
        warm_session=warm_session,
        fresh_spill_fraction=fresh_spill_fraction,
        force=force,
    )


class TestConcurrencyBound:
    """The per-worker bound sheds instead of queueing, and frees on release."""

    def test_admits_below_the_bound_and_sheds_at_it(self) -> None:
        """Slots below the bound admit; the arrival at the bound spills."""
        registry = _registry([0.0])
        tickets = [_reserve(registry, "org-a") for _ in range(4)]
        assert all(isinstance(ticket, str) for ticket in tickets)
        shed = _reserve(registry, "org-a")
        assert shed == RungShed("queue_bound")
        assert registry.inflight(_KEY) == 4

    def test_release_frees_the_slot(self) -> None:
        """A settled dispatch returns its slot to new arrivals."""
        registry = _registry([0.0])
        tickets = [_reserve(registry, "org-a") for _ in range(4)]
        first = tickets[0]
        assert isinstance(first, str)
        registry.bind(first, "attempt-1")
        registry.release_attempt("attempt-1")
        assert isinstance(_reserve(registry, "org-b"), str)

    def test_force_admits_past_the_bound(self) -> None:
        """A caller with no other serviceable rung dispatches over the bound."""
        registry = _registry([0.0])
        for _ in range(4):
            assert isinstance(_reserve(registry, "org-a"), str)
        assert isinstance(_reserve(registry, "org-a", force=True), str)
        assert registry.inflight(_KEY) == 5

    def test_forced_rate_retry_rechecks_hard_capacity_after_competing_admission(self) -> None:
        """A forced rate-window retry cannot reuse headroom consumed between registry calls."""
        registry = _registry([0.0])
        first = _reserve(registry, "org-a", bound=2, requests_per_minute=1)
        assert isinstance(first, str)
        assert _reserve(registry, "org-a", bound=2, requests_per_minute=1) == RungShed("rate_limit")
        assert isinstance(_reserve(registry, "org-b", bound=2), str)
        assert registry.reserve(
            _KEY,
            organization_id="org-a",
            weight=1,
            bound=2,
            fair_share=False,
            requests_per_minute=1,
            force=True,
            hard_bound=True,
        ) == RungShed("queue_bound")
        assert registry.inflight(_KEY) == 2
        registry.release_ticket(first)
        assert isinstance(
            registry.reserve(
                _KEY,
                organization_id="org-a",
                weight=1,
                bound=2,
                fair_share=False,
                requests_per_minute=1,
                force=True,
                hard_bound=True,
            ),
            str,
        )
        assert registry.inflight(_KEY) == 2

    def test_rate_retry_rechecks_fair_share_after_another_organization_arrives(self) -> None:
        """Skipping a paid rate backoff cannot consume a newly active tenant's reserved capacity."""
        registry = _registry([0.0])
        tickets = [_reserve(registry, "org-a", bound=4, fair_share=True) for _ in range(4)]
        assert _reserve(registry, "org-b", bound=4, fair_share=True) == RungShed("queue_bound")
        first = tickets[0]
        assert isinstance(first, str)
        registry.release_ticket(first)
        assert registry.reserve(
            _KEY,
            organization_id="org-a",
            weight=1,
            bound=4,
            fair_share=True,
            requests_per_minute=1,
            force=True,
            rate_retry=True,
        ) == RungShed("fair_share_shed")
        assert registry.inflight(_KEY) == 3
        assert isinstance(_reserve(registry, "org-b", bound=4, fair_share=True), str)
        assert registry.inflight(_KEY) == 4

    def test_releases_are_idempotent(self) -> None:
        """Settle, abandon, and the sweep can all release without corruption."""
        registry = _registry([0.0])
        ticket = _reserve(registry, "org-a")
        assert isinstance(ticket, str)
        registry.bind(ticket, "attempt-1")
        registry.release_attempt("attempt-1")
        registry.release_attempt("attempt-1")
        registry.release_ticket(ticket)
        assert registry.inflight(_KEY) == 0

    def test_unbound_ticket_release_covers_failed_reservations(self) -> None:
        """A ledger write that raised releases its slot without an attempt id."""
        registry = _registry([0.0])
        ticket = _reserve(registry, "org-a")
        assert isinstance(ticket, str)
        registry.release_ticket(ticket)
        assert registry.inflight(_KEY) == 0


class TestFairShare:
    """Weighted max-min admission: shares under contention, borrow when idle."""

    def test_lone_organization_borrows_the_whole_bound(self) -> None:
        """Work-conserving: no other active organization means no reservation."""
        registry = _registry([0.0])
        for _ in range(8):
            assert isinstance(
                _reserve(registry, "org-a", bound=8, fair_share=True),
                str,
            )
        assert _reserve(registry, "org-a", bound=8, fair_share=True) == RungShed("queue_bound")

    def test_active_underuser_reserves_its_share_from_a_borrower(self) -> None:
        """Freed capacity goes to the recently active under-share organization."""
        now = [0.0]
        registry = _registry(now)
        # org-a floods the rung to its bound.
        tickets = [_reserve(registry, "org-a", bound=8, fair_share=True) for _ in range(8)]
        # org-b arrives at the full rung: shed, but now recorded as demanding.
        assert isinstance(
            _reserve(registry, "org-b", bound=8, fair_share=True),
            RungShed,
        )
        # One org-a slot frees; org-a is over its 4-slot share and the free
        # capacity is reserved for org-b, so org-a is shed by fairness...
        first = tickets[0]
        assert isinstance(first, str)
        registry.release_ticket(first)
        assert _reserve(registry, "org-a", bound=8, fair_share=True) == RungShed("fair_share_shed")
        # ...while org-b, under its share, admits.
        assert isinstance(_reserve(registry, "org-b", bound=8, fair_share=True), str)

    def test_weights_scale_the_guaranteed_share(self) -> None:
        """A 3:1 weighting guarantees the heavy organization 6 of 8 slots."""
        now = [0.0]
        registry = _registry(now)
        light = [
            _reserve(registry, "org-light", weight=1, bound=8, fair_share=True) for _ in range(8)
        ]
        assert all(isinstance(ticket, str) for ticket in light)
        # The heavy organization arrives; as light slots free one by one, the
        # light organization is denied above its 2-slot share while the heavy
        # one climbs toward 6.
        assert isinstance(
            _reserve(registry, "org-heavy", weight=3, bound=8, fair_share=True),
            RungShed,
        )
        admitted_heavy = 0
        for ticket in light:
            assert isinstance(ticket, str)
            registry.release_ticket(ticket)
            light_retry = _reserve(registry, "org-light", weight=1, bound=8, fair_share=True)
            if isinstance(light_retry, str):
                registry.release_ticket(light_retry)
            heavy = _reserve(registry, "org-heavy", weight=3, bound=8, fair_share=True)
            if isinstance(heavy, str):
                admitted_heavy += 1
        assert admitted_heavy == 6
        assert registry.inflight(_KEY, "org-heavy") == 6

    def test_idle_organization_past_the_window_frees_its_reservation(self) -> None:
        """A departed organization's share becomes borrowable again."""
        now = [0.0]
        registry = _registry(now)
        tickets = [_reserve(registry, "org-a", bound=8, fair_share=True) for _ in range(8)]
        assert isinstance(_reserve(registry, "org-b", bound=8, fair_share=True), RungShed)
        first = tickets[0]
        assert isinstance(first, str)
        registry.release_ticket(first)
        # While org-b is recently active its share is reserved from org-a.
        assert _reserve(registry, "org-a", bound=8, fair_share=True) == RungShed("fair_share_shed")
        # org-b never returns; past the activity window the freed slot is
        # borrowable by org-a again (work-conserving, no standing reservation).
        now[0] = 11.0
        assert isinstance(_reserve(registry, "org-a", bound=8, fair_share=True), str)

    def test_fractional_shares_never_strand_capacity(self) -> None:
        """Three equal organizations fill a bound of 8 completely.

        Fractional shares (8/3) must not reserve sub-slot capacity nobody can
        occupy: once every organization sits at its floored share, remaining
        slots are borrowable, so sustained demand reaches exactly the bound.
        """
        registry = _registry([0.0])
        admitted = 0
        for round_index in range(4):
            for organization in ("org-a", "org-b", "org-c"):
                ticket = _reserve(registry, organization, bound=8, fair_share=True)
                if isinstance(ticket, str):
                    admitted += 1
            del round_index
        assert registry.inflight(_KEY) == 8
        assert admitted == 8
        assert _reserve(registry, "org-a", bound=8, fair_share=True) == RungShed("queue_bound")

    def test_fractional_guarantees_survive_the_aggregate_floor(self) -> None:
        """Exact shares hold: a 3:1:1 borrower stops at 5 of 8, not 6.

        Shares are never rounded per organization (the heavy share is 4.8, so
        the fifth slot is a borrow, not a guarantee); the two light
        organizations' summed 1.2-slot deficit floors to one reserved slot, so
        the heavy borrower is shed at 6 while a light organization still
        claims the last slot.
        """
        registry = _registry([0.0])
        for organization in ("light-1", "light-2"):
            assert isinstance(
                _reserve(registry, organization, weight=1, bound=8, fair_share=True),
                str,
            )
        admitted_heavy = 0
        while True:
            ticket = _reserve(registry, "heavy", weight=3, bound=8, fair_share=True)
            if isinstance(ticket, RungShed):
                assert ticket == RungShed("fair_share_shed")
                break
            admitted_heavy += 1
        assert admitted_heavy == 5
        assert isinstance(_reserve(registry, "light-1", weight=1, bound=8, fair_share=True), str)
        assert registry.inflight(_KEY) == 8

    def test_no_preemption_running_reservations_always_survive(self) -> None:
        """Fairness never revokes a held ticket; only new admissions are shed."""
        now = [0.0]
        registry = _registry(now)
        tickets = [_reserve(registry, "org-a", bound=8, fair_share=True) for _ in range(8)]
        assert registry.inflight(_KEY, "org-a") == 8
        # A higher-weight arrival is shed and changes nothing about the eight.
        assert isinstance(
            _reserve(registry, "org-b", weight=100, bound=8, fair_share=True),
            RungShed,
        )
        assert registry.inflight(_KEY, "org-a") == 8
        assert all(isinstance(ticket, str) for ticket in tickets)


class TestFreshSessionSpill:
    """Fresh sessions shed at the early threshold; warm sessions ride to the bound."""

    def test_fresh_sheds_early_and_warm_sheds_only_at_the_bound(self) -> None:
        """With bound 8 and fraction 0.75, fresh sheds at 6 while warm fills 8."""
        now = [0.0]
        registry = _registry(now)
        for _ in range(6):
            assert isinstance(
                _reserve(
                    registry,
                    "org-a",
                    bound=8,
                    warm_session=False,
                    fresh_spill_fraction=0.75,
                ),
                str,
            )
        assert _reserve(
            registry, "org-a", bound=8, warm_session=False, fresh_spill_fraction=0.75
        ) == RungShed("fresh_session_spill")
        # Warm sessions keep the reserved top slice up to the hard bound.
        for _ in range(2):
            assert isinstance(
                _reserve(
                    registry,
                    "org-a",
                    bound=8,
                    warm_session=True,
                    fresh_spill_fraction=0.75,
                ),
                str,
            )
        assert _reserve(
            registry, "org-a", bound=8, warm_session=True, fresh_spill_fraction=0.75
        ) == RungShed("queue_bound")

    def test_no_fraction_means_no_early_threshold(self) -> None:
        """Fresh sessions behave exactly like warm ones when nothing is authored."""
        registry = _registry([0.0])
        for _ in range(4):
            assert isinstance(_reserve(registry, "org-a", warm_session=False), str)
        assert _reserve(registry, "org-a", warm_session=False) == RungShed("queue_bound")


class TestPriorityOverflowCeiling:
    """A forced priority admission is capped by its ceiling, not the bound."""

    def test_forced_admission_stops_at_the_ceiling(self) -> None:
        """Past the bound a forced reservation admits until the ceiling, then sheds marked."""
        registry = _registry([0.0])
        for _ in range(2):
            assert isinstance(_reserve(registry, "org-a", bound=2), str)
        for _ in range(2):
            ticket = registry.reserve(
                _KEY,
                organization_id="org-pro",
                weight=10,
                bound=2,
                fair_share=True,
                force=True,
                overflow_ceiling=4.0,
            )
            assert isinstance(ticket, str)
        assert registry.reserve(
            _KEY,
            organization_id="org-pro",
            weight=10,
            bound=2,
            fair_share=True,
            force=True,
            overflow_ceiling=4.0,
        ) == RungShed("queue_bound", overflow_ceiling=True)

    def test_a_fractional_ceiling_floors_the_admitted_count(self) -> None:
        """A paying 1.5x of a bound of 5 holds 7 in flight, never 8."""
        registry = _registry([0.0])
        for _ in range(5):
            assert isinstance(_reserve(registry, "org-a", bound=5), str)

        def forced() -> str | RungShed:
            """Request forced admission for the designated organization."""
            return registry.reserve(
                _KEY,
                organization_id="org-paying",
                weight=4,
                bound=5,
                fair_share=True,
                force=True,
                overflow_ceiling=7.5,
            )

        for _ in range(2):
            assert isinstance(forced(), str)
        assert forced() == RungShed("queue_bound", overflow_ceiling=True)
        assert registry.inflight(_KEY) == 7

    def test_forced_priority_overflow_skips_rate_windows_like_a_free_overflow(self) -> None:
        """A forced admission under a ceiling skips soft windows, so a forced retry never loops."""
        registry = _registry([0.0])
        assert isinstance(_reserve(registry, "org-a", bound=1, requests_per_minute=1), str)
        shed = registry.reserve(
            _KEY,
            organization_id="org-pro",
            weight=10,
            bound=1,
            fair_share=True,
            requests_per_minute=1,
            force=True,
            overflow_ceiling=2.0,
        )
        assert isinstance(shed, str)

    def test_forced_rate_redial_rechecks_only_rate_windows_under_a_ceiling(self) -> None:
        """A priority throttle redial at the bound is not shed by the bound it may overflow."""
        registry = _registry([0.0])
        for _ in range(2):
            assert isinstance(_reserve(registry, "org-a", bound=2), str)
        ticket = registry.reserve(
            _KEY,
            organization_id="org-pro",
            weight=10,
            bound=2,
            fair_share=True,
            force=True,
            rate_retry=True,
            overflow_ceiling=4.0,
        )
        assert isinstance(ticket, str)


class TestRegistryContracts:
    """Construction and counter contracts."""

    def test_rejects_a_nonpositive_activity_window(self) -> None:
        """The recency horizon must be positive."""
        with pytest.raises(ValueError, match="activity window"):
            RungLoadRegistry(activity_window_seconds=0.0)

    def test_inflight_reads_are_scoped(self) -> None:
        """Totals and per-organization counts stay consistent."""
        registry = _registry([0.0])
        assert registry.inflight(_KEY) == 0
        assert isinstance(_reserve(registry, "org-a"), str)
        assert isinstance(_reserve(registry, "org-b"), str)
        assert registry.inflight(_KEY) == 2
        assert registry.inflight(_KEY, "org-a") == 1
        assert registry.inflight(("other", "connection"), "org-a") == 0
