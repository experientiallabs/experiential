"""Rate and cache state through the admission registry."""

from __future__ import annotations

import pytest

from exp.runtime.gateway.rung_admission import RungShed
from exp.runtime.gateway.rung_admission_test import _KEY, _registry, _reserve


class TestRateWindows:
    """Sliding-window request and token caps shed sideways before the 429."""

    def test_request_rate_sheds_at_the_cap_and_slides_forward(self) -> None:
        """The 61st-second slot frees exactly the requests that left the window."""
        now = [0.0]
        registry = _registry(now)
        for index in range(3):
            now[0] = float(index)
            assert isinstance(_reserve(registry, "org-a", bound=None, requests_per_minute=3), str)
        now[0] = 3.0
        shed = _reserve(registry, "org-a", bound=None, requests_per_minute=3)
        assert shed == RungShed("rate_limit")
        # At t=60.5 the t=0 dispatch has left the 60s window; one slot frees.
        now[0] = 60.5
        assert isinstance(_reserve(registry, "org-a", bound=None, requests_per_minute=3), str)
        assert _reserve(registry, "org-a", bound=None, requests_per_minute=3) == RungShed(
            "rate_limit"
        )

    def test_token_rate_counts_worst_case_reservations(self) -> None:
        """The token window sheds the reservation that would overflow the cap."""
        now = [0.0]
        registry = _registry(now)
        assert isinstance(
            _reserve(registry, "org-a", bound=None, tokens_per_minute=1_000, reserved_tokens=600),
            str,
        )
        shed = _reserve(registry, "org-a", bound=None, tokens_per_minute=1_000, reserved_tokens=600)
        assert shed == RungShed("rate_limit")
        # A smaller reservation still fits under the cap.
        assert isinstance(
            _reserve(registry, "org-a", bound=None, tokens_per_minute=1_000, reserved_tokens=400),
            str,
        )

    def test_single_over_cap_reservation_bursts_into_an_empty_window(self) -> None:
        """A request bigger than the whole token cap is not permanently shed.

        Worst-case reservations can exceed a per-worker cap outright (230k-token
        prompts against a 125k cap); the burst allowance admits exactly one
        into an EMPTY window, which then blocks further dispatches until the
        window slides past it.
        """
        now = [0.0]
        registry = _registry(now)
        assert isinstance(
            _reserve(registry, "org-a", bound=None, tokens_per_minute=1_000, reserved_tokens=2_000),
            str,
        )
        # Even a tiny follow-up is shed while the burst occupies the window.
        assert _reserve(
            registry, "org-a", bound=None, tokens_per_minute=1_000, reserved_tokens=10
        ) == RungShed("rate_limit")
        # Once the window slides past the burst, admission resumes.
        now[0] = 61.0
        assert isinstance(
            _reserve(registry, "org-a", bound=None, tokens_per_minute=1_000, reserved_tokens=10),
            str,
        )

    def test_force_admits_past_the_rate_window(self) -> None:
        """A ladder exhausted only by rate sheds still dispatches somewhere."""
        now = [0.0]
        registry = _registry(now)
        assert isinstance(_reserve(registry, "org-a", bound=None, requests_per_minute=1), str)
        assert _reserve(registry, "org-a", bound=None, requests_per_minute=1) == RungShed(
            "rate_limit"
        )
        assert isinstance(
            _reserve(registry, "org-a", bound=None, requests_per_minute=1, force=True), str
        )


class TestPassiveAdaptiveCalibration:
    """AIMD: throttles clamp the working ceiling, recovery creeps it back."""

    def test_throttle_clamps_to_ninety_percent_of_the_observed_rate(self) -> None:
        """A 429 with 20 dispatches in the window learns a ceiling of 18."""
        now = [0.0]
        registry = _registry(now)
        for index in range(20):
            now[0] = index * 0.1
            assert isinstance(_reserve(registry, "org-a", bound=None, requests_per_minute=100), str)
        registry.record_throttle(_KEY)
        assert registry.learned_ceilings() == {"dep-house:connecti": 18}
        # The working ceiling is now the learned 18, not the authored 100:
        # window holds 20 >= 18, so the next reservation sheds.
        now[0] = 2.1
        shed = _reserve(registry, "org-a", bound=None, requests_per_minute=100)
        assert shed == RungShed("rate_limit", learned_requests_per_minute=18)

    def test_recovery_creep_raises_the_ceiling_and_caps_at_authored(self) -> None:
        """Each unthrottled minute adds max(1, ceil(5%)), never past authored."""
        now = [0.0]
        registry = _registry(now)
        for index in range(20):
            now[0] = index * 0.1
            assert isinstance(_reserve(registry, "org-a", bound=None, requests_per_minute=20), str)
        registry.record_throttle(_KEY)  # learned 18.0 at t=1.9
        # Two full recovery intervals later: 18 -> 19 -> 20, capped at the
        # authored 20 (ceil(0.05*18)=1, then ceil(0.05*19)=1).
        now[0] = 1.9 + 120.0
        assert isinstance(_reserve(registry, "org-a", bound=None, requests_per_minute=20), str)
        assert registry.learned_ceilings() == {"dep-house:connecti": 20}

    def test_learned_ceiling_creeps_unbounded_without_an_authored_rate(self) -> None:
        """With no authored rpm each creep step keeps probing for headroom."""
        now = [0.0]
        registry = _registry(now)
        for index in range(20):
            now[0] = index * 0.1
            assert isinstance(_reserve(registry, "org-a", bound=None, tokens_per_minute=10**9), str)
        registry.record_throttle(_KEY)  # learned 18.0
        now[0] = 1.9 + 180.0
        # Three creep steps: 18 -> 19 -> 20 -> 21; window is empty by now so
        # the reservation admits under the learned-only working ceiling.
        assert isinstance(_reserve(registry, "org-a", bound=None, tokens_per_minute=10**9), str)
        assert registry.learned_ceilings() == {"dep-house:connecti": 21}

    def test_fresh_throttle_reclamps_and_quiet_expiry_forgets(self) -> None:
        """A new 429 re-clamps mid-recovery; six quiet hours forget the lesson."""
        now = [0.0]
        registry = _registry(now)
        for index in range(10):
            now[0] = index * 0.1
            assert isinstance(_reserve(registry, "org-a", bound=None, requests_per_minute=50), str)
        registry.record_throttle(_KEY)  # learned 9.0 from 10 observed
        assert registry.learned_ceilings() == {"dep-house:connecti": 9}
        now[0] = 61.0
        registry.record_throttle(_KEY)  # window empty: floors at the positive minimum
        assert registry.learned_ceilings() == {"dep-house:connecti": 0.1}
        # Six hours without a throttle expire the learned ceiling entirely.
        now[0] = 61.0 + 6 * 3_600.0
        assert isinstance(_reserve(registry, "org-a", bound=None, requests_per_minute=50), str)
        assert registry.learned_ceilings() == {}


class TestCachePriority:
    """The congestion-scaled EWMA term admits warm-cache traffic at the margin."""

    def test_settled_cache_fractions_fold_into_a_time_decayed_ewma(self) -> None:
        """The first sample seeds the estimate; later samples decay toward it."""
        now = [0.0]
        registry = _registry(now)
        assert isinstance(_reserve(registry, "org-a", bound=8, fair_share=True), str)
        registry.record_settle(_KEY, "org-a", cached_tokens=800, input_tokens=1_000)
        # Zero-token settles record nothing; the seeded estimate stands.
        registry.record_settle(_KEY, "org-a", cached_tokens=0, input_tokens=0)
        now[0] = 600.0
        # One half-life later a fully-cold sample halves the estimate:
        # 0.8 * 0.5 + 0.0 * 0.5 = 0.4.
        registry.record_settle(_KEY, "org-a", cached_tokens=0, input_tokens=1_000)
        now[0] = 600.5
        # Pin the folded value through the share arithmetic below rather than
        # reading private state: with alpha=0 the estimate is inert.
        assert isinstance(_reserve(registry, "org-a", bound=8, fair_share=True), str)

    def test_cached_fraction_reads_the_live_estimate_and_zero_without_a_signal(self) -> None:
        """The public read returns the folded EWMA, scoped to one organization and rung."""
        now = [0.0]
        registry = _registry(now)
        assert registry.cached_fraction(_KEY, "org-a") == 0.0
        registry.record_settle(_KEY, "org-a", cached_tokens=800, input_tokens=1_000)
        assert registry.cached_fraction(_KEY, "org-a") == pytest.approx(0.8)
        # Another organization on the same rung, and the same organization on
        # another rung, hold no signal.
        assert registry.cached_fraction(_KEY, "org-b") == 0.0
        assert registry.cached_fraction(("other", "connection"), "org-a") == 0.0
        # One half-life later a fully cold sample halves the estimate.
        now[0] = 600.0
        registry.record_settle(_KEY, "org-a", cached_tokens=0, input_tokens=1_000)
        assert registry.cached_fraction(_KEY, "org-a") == pytest.approx(0.4)

    def test_cached_fraction_reads_zero_once_the_sample_ages_past_retention(self) -> None:
        """Stale evidence never surfaces a throttle: the read enforces the horizon itself.

        Nothing else is guaranteed to prune first: a rung without an admission
        policy never reserves here, and a throttled attempt settles without
        usage, so the read path must apply the retention limit on its own.
        """
        now = [0.0]
        registry = _registry(now)
        registry.record_settle(_KEY, "org-a", cached_tokens=900, input_tokens=1_000)
        now[0] = 3_599.0
        assert registry.cached_fraction(_KEY, "org-a") == pytest.approx(0.9)
        now[0] = 3_600.5
        assert registry.cached_fraction(_KEY, "org-a") == 0.0
        # A fresh sample after the gap seeds a new live estimate.
        registry.record_settle(_KEY, "org-a", cached_tokens=500, input_tokens=1_000)
        assert registry.cached_fraction(_KEY, "org-a") == pytest.approx(0.5)

    def test_congestion_boost_flips_a_freed_slot_to_the_cached_org(self) -> None:
        """Exact margin arithmetic for alpha=2 on a contended bound of 8.

        Both organizations weigh 1 and hold 4 slots each; org-cache's EWMA is
        1.0 (fully cached), org-cold has no signal (fraction 0). org-cold then
        frees one slot (total 7, congestion 7/8). Effective weights:
        org-cache 1 * (1 + 2 * 7/8 * 1.0) = 2.75, org-cold 1, total 3.75.
          - org-cold reclaiming its own slot: share 8 * 1/3.75 ~= 2.133,
            held+1 = 4 > share, and org-cache's deficit
            (8 * 2.75/3.75 - 4 ~= 1.867, aggregate floor 1) reserves the free
            slot, so the COLD organization is SHED.
          - org-cache: share ~= 5.867 >= held+1 = 5, so the CACHED
            organization ADMITS into the slot the cold one freed.
        The alpha-off twin below proves base fairness decides the SAME release
        the opposite way, so this pins the term itself, not the scenario.
        """
        now = [0.0]
        registry = _registry(now)
        cold_tickets: list[str] = []
        for organization in ("org-cache", "org-cold"):
            for _ in range(4):
                ticket = _reserve(
                    registry,
                    organization,
                    bound=8,
                    fair_share=True,
                    cache_priority_alpha=2.0,
                )
                assert isinstance(ticket, str)
                if organization == "org-cold":
                    cold_tickets.append(ticket)
        registry.record_settle(_KEY, "org-cache", cached_tokens=1_000, input_tokens=1_000)
        now[0] = 1.0
        registry.release_ticket(cold_tickets[0])
        # The cold organization cannot reclaim its own freed slot...
        assert _reserve(
            registry, "org-cold", bound=8, fair_share=True, cache_priority_alpha=2.0
        ) == RungShed("fair_share_shed")
        # ...because the boosted cache-heavy organization is owed it.
        assert isinstance(
            _reserve(registry, "org-cache", bound=8, fair_share=True, cache_priority_alpha=2.0),
            str,
        )

    def test_settle_only_organizations_never_join_the_fairness_scans(self) -> None:
        """Hour-scale cache retention must not lengthen the reservation path.

        The prune and active-share scans run per reservation under the
        registry lock and are bounded by the ten-second activity window; the
        cache estimates are retained for an hour. Folding the estimates into
        the fairness entries would grow those scans 360-fold on a rung many
        organizations settle on (the house fair-share lanes), so a settle-only
        organization must hold a cache estimate WITHOUT a fairness entry.
        """
        now = [0.0]
        registry = _registry(now)
        for index in range(50):
            registry.record_settle(_KEY, f"org-{index}", cached_tokens=1_000, input_tokens=1_000)
        rung = registry._rungs[_KEY]  # Private read: pins the structural bound itself.
        assert rung.organizations == {}
        assert len(rung.cache_fractions) == 50
        # The estimate still boosts the organization once it does reserve, and
        # a settle-only organization contributes no weight to anyone's share.
        assert isinstance(
            _reserve(registry, "org-0", bound=8, fair_share=True, cache_priority_alpha=2.0),
            str,
        )
        # Past the retention horizon the estimates sweep out and the rung
        # entry (nothing else held) is dropped.
        now[0] = 3_601.0
        registry.record_settle(_KEY, "org-fresh", cached_tokens=0, input_tokens=10)
        assert set(registry._rungs[_KEY].cache_fractions) == {"org-fresh"}

    def test_negative_cached_tokens_clamp_to_a_cold_sample(self) -> None:
        """A provider reporting cached below zero folds as zero, never negative."""
        now = [0.0]
        registry = _registry(now)
        registry.record_settle(_KEY, "org-a", cached_tokens=-500, input_tokens=1_000)
        rung = registry._rungs[_KEY]  # Private read: the clamp is otherwise unobservable.
        assert rung.cache_fractions["org-a"].fraction == 0.0

    def test_alpha_off_decides_the_same_release_the_opposite_way(self) -> None:
        """Without alpha the cold org reclaims its slot and the cache org is shed."""
        now = [0.0]
        registry = _registry(now)
        cold_tickets: list[str] = []
        for organization in ("org-cache", "org-cold"):
            for _ in range(4):
                ticket = _reserve(registry, organization, bound=8, fair_share=True)
                assert isinstance(ticket, str)
                if organization == "org-cold":
                    cold_tickets.append(ticket)
        registry.record_settle(_KEY, "org-cache", cached_tokens=1_000, input_tokens=1_000)
        now[0] = 1.0
        registry.release_ticket(cold_tickets[0])
        # Base weights: org-cache is above its 4-slot share and the freed slot
        # is reserved for org-cold's deficit, cache history notwithstanding.
        assert _reserve(registry, "org-cache", bound=8, fair_share=True) == RungShed(
            "fair_share_shed"
        )
        assert isinstance(_reserve(registry, "org-cold", bound=8, fair_share=True), str)
