"""In-process bounded, rate-limited, weighted fair-share admission per rung.

One registry per worker tracks in-flight dispatches on rungs that author a
``GatewayRungDispatchPolicy``: a rung at its per-worker ``concurrency_bound``
sheds new dispatches down the waterfall (spill in seconds, never a queue that
dies at the request deadline), a rung past its sliding-window request or
token rate sheds the same way BEFORE the provider answers 429, and a
``fair_share`` rung additionally bounds each organization's admissions by its
weighted max-min share while the rung is contended. Every decision is
lock-guarded in-memory arithmetic over counters this registry already holds:
no database read, no shared state, no waiting.

Rate calibration is passive-adaptive: a provider throttle clamps the rung's
working request rate to ninety percent of the rate actually observed at that
moment, and the working ceiling then creeps back up by five percent every
recovery interval without a throttle (each creep step IS the probe: a few
more requests go through to see whether they make it further this time). A
learned ceiling that sees no throttle for the expiry horizon is forgotten.
There are never synthetic probe requests, only real traffic let through.

Fairness is deliberately conservative because there is no queue and no
preemption. Capacity below the bound is always borrowable (work-conserving: a
lone organization uses the whole rung), and an organization above its weighted
share is shed only when admitting it would eat capacity currently reserved for
another RECENTLY ACTIVE under-share organization. A shed marks its organization
active, so a flooded-out organization accrues a reservation and converges to
its share as slots free, without ever pausing a running request. When a rung
authors ``cache_priority_alpha``, each organization's effective weight scales
with the rung's congestion and the worker's EWMA of that organization's
settled cached-token fraction, so at the contended margin cache-heavy traffic
is admitted ahead of cold traffic.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from exp.runtime.gateway import lane_share
from exp.runtime.gateway.fleet_lanes import (
    FleetLane,
    FleetLaneGate,
    FleetLaneShed,
    FleetLeases,
    FleetUsage,
)

# Physical lane identity: the deployment and its credentialed connection.
# Deliberately NOT revision-scoped (unlike health keys): a catalog write does
# not change the box's capacity, so counters must survive alias revisions.
RungLoadKey = tuple[str, str]

RungShedReason = Literal["fair_share_shed", "queue_bound", "rate_limit", "fresh_session_spill"]

# How long a request (admitted or shed) keeps its organization "active" for
# share accounting. Long enough that a flooded-out caller's retry cadence keeps
# its reservation alive; short enough that a departed caller's share is
# borrowable again almost immediately.
ACTIVITY_WINDOW_SECONDS = 10.0

# The sliding rate window. Both authored rates are per minute, so the window
# is fixed rather than configurable.
RATE_WINDOW_SECONDS = 60.0

# Passive-adaptive calibration constants. A throttle clamps the learned
# request ceiling to the observed rate times the clamp factor; every recovery
# interval without a throttle creeps it up by the creep fraction (at least one
# request); a ceiling unthrottled for the expiry horizon is forgotten. The
# ceiling stays a FLOAT and may sit below one request per minute: per-worker
# enforcement multiplies across the fleet, so a provider whose account ceiling
# is below one request per worker per minute (zai's ~6/min against 8 workers)
# is only expressible sub-1; the floor exists to keep the value positive.
LEARNED_CLAMP_FACTOR = 0.9
LEARNED_CREEP_FRACTION = 0.05
LEARNED_RECOVERY_INTERVAL_SECONDS = 60.0
LEARNED_EXPIRY_SECONDS = 6.0 * 3_600.0
LEARNED_MINIMUM_RPM = 0.1

# Cached-fraction EWMA: half-life of roughly ten minutes of activity, with the
# per-sample decay floored at one second of elapsed time so a burst of settles
# still moves the estimate. An organization's estimate is retained for the
# retention horizon after its last sample so a conversational cadence (minutes
# between turns) keeps its cache standing. Estimates live in their own
# per-rung map, NOT on the fairness recency entries: retention is 360x the
# activity window, and folding them into ``organizations`` would grow the
# per-reservation prune and active-share scans from "orgs seen in the last
# ten seconds" to "orgs settled in the last hour" under the registry lock.
EWMA_HALF_LIFE_SECONDS = 600.0
EWMA_MINIMUM_STEP_SECONDS = 1.0
EWMA_RETENTION_SECONDS = 3_600.0
# Stale cache estimates are swept at most this often (amortized off both the
# reserve and settle paths), keeping each sweep O(retained estimates) once a
# minute per rung instead of per decision.
EWMA_PRUNE_INTERVAL_SECONDS = 60.0


def _cached_fraction(rung: _RungLoad, organization_id: str) -> float:
    """Return one organization's live cache estimate on this rung, else zero."""
    signal = rung.cache_fractions.get(organization_id)
    return 0.0 if signal is None else signal.fraction


@dataclass(frozen=True)
class RungShed:
    """One refused reservation and the disclosure reason for the bypass.

    Attributes:
        reason: The durable disclosure reason code for the bypass.
        learned_requests_per_minute: The learned working request ceiling behind
            a ``rate_limit`` shed, default ``None``. Carried so the shed can be
            logged and counted with the ceiling that caused it; the durable
            disclosure column stays the bare reason code. A float because the
            ceiling can sit below one request per minute per worker.
        overflow_ceiling: Whether a priority caller's forced overflow hit its
            level's ceiling (``lane_saturation.priority_overflow_ceiling``),
            default ``False``. ``overflow_target`` never retries such a rung, so
            a flooding priority organization cannot hold the worker.
        default_bound: Whether the bound that shed was the worker's default lane
            share, default ``False``. Such a ``queue_bound`` shed is never
            force-admitted for a free caller when the ladder is exhausted (the
            default keeps one lane from holding every admission permit); a
            priority caller overflows it only to its capped ceiling. An
            authored bound keeps its authored ``saturation``.
        fleet: Whether the host's fleet-wide lane gate shed it
            (``fleet_lanes``), default ``False``: the lane is at its fleet
            pace (``rate_limit``) or fleet concurrency (``queue_bound``).
            Always a hit overflow ceiling: the fleet rate is a hard limit.
        fleet_refuse: The fleet-shed lane authors ``saturation="refuse"``:
            the caller is answered ``lane_saturated`` without trying siblings.
        share_refused: Strict lane share refused it (``lane_share`` rule 2);
            always a hit overflow ceiling, so nothing force-admits it.
    """

    reason: RungShedReason
    learned_requests_per_minute: float | None = None
    overflow_ceiling: bool = False
    default_bound: bool = False
    fleet: bool = False
    fleet_refuse: bool = False
    share_refused: bool = False


@dataclass
class _OrganizationLoad:
    """Per-organization in-flight count and recency on one rung."""

    inflight: int = 0
    last_seen: float = 0.0
    weight: int = 1
    # Of ``inflight``, the organization's :fast reservations (a reserve's
    # fair share counts only the regular ones).
    fast: int = 0


@dataclass
class _CacheSignal:
    """One organization's cache EWMA on one rung and its last sample time."""

    fraction: float
    sampled_at: float


@dataclass
class _RungLoad:
    """Aggregate, per-organization, and rate-window state for one rung."""

    total: int = 0
    organizations: dict[str, _OrganizationLoad] = field(default_factory=dict)
    # Time-decayed EWMA of each organization's settled cached-token fraction
    # on this rung (absent = no signal; such organizations weigh at their base
    # weight). Kept apart from ``organizations`` so its hour-scale retention
    # never lengthens the per-reservation prune and share scans.
    cache_fractions: dict[str, _CacheSignal] = field(default_factory=dict)
    cache_pruned_at: float = 0.0
    # Sliding 60s dispatch window: (reserved_at, reserved_tokens) per admitted
    # reservation, with running totals so every decision is O(1) amortized.
    window: deque[tuple[float, int]] = field(default_factory=deque)
    window_requests: int = 0
    window_tokens: int = 0
    # Passive-adaptive learned request ceiling (None = nothing learned).
    learned_rpm: float | None = None
    learned_throttled_at: float = 0.0
    learned_crept_at: float = 0.0
    # In-flight reservations per request class, kept only for reservations
    # that named one (a host class cap on a self-hosted rung, class_throttles).
    classes: dict[int, int] = field(default_factory=dict)
    # In-flight :fast reservations (class_throttles.fast_on_rung); while any
    # is held, every other reservation sees half the rung's bound, unless the
    # rung keeps an always-on reserve (``reserve(fast_reserve=)``).
    fast: int = 0
    # In-flight forced FAILOVER passes (``reserve(failover_cap=)``), counted
    # apart so one dead sibling cannot move its whole load onto this rung.
    failover_forced: int = 0


class RungLoadRegistry:
    """Reservation ledger for bounded and fair-share rung admission.

    A successful reservation returns an opaque ticket the caller either binds
    to the durable attempt id (released later by ``release_attempt``) or
    releases directly when the dispatch never happened. Both release paths are
    idempotent so settle, abandon, and the sweep can all safely fire.
    """

    def __init__(
        self,
        *,
        activity_window_seconds: float = ACTIVITY_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        default_bound: int | None = None,
        strict_share: bool = False,
    ) -> None:
        """Initialize empty counters with an injectable clock for tests.

        Args:
            activity_window_seconds: Recency horizon for share reservations.
            clock: Monotonic clock.
            default_bound: The per-worker in-flight cap applied to every rung
                that authors no ``concurrency_bound`` (the worker's default
                lane share); ``None`` leaves unauthored rungs unbounded.
            strict_share: Enforce strict per-organization lane share on every
                bounded rung (``lane_share``); ``False`` keeps every decision as before.

        Raises:
            ValueError: The activity window is not positive.
        """
        if activity_window_seconds <= 0:
            raise ValueError("activity window must be positive")
        if default_bound is not None and default_bound < 1:
            raise ValueError("default_bound must be at least one")
        self.default_bound = default_bound
        self.strict_share = strict_share
        self._share_counters = lane_share.LaneShareCounters()
        self._window = activity_window_seconds
        self._clock = clock
        self._rungs: dict[RungLoadKey, _RungLoad] = {}
        self._tickets: dict[str, tuple[RungLoadKey, str]] = {}
        self._ticket_classes: dict[str, int] = {}
        self._fast_tickets: set[str] = set()
        self._failover_tickets: set[str] = set()
        self._attempts: dict[str, str] = {}
        # Each admitted ticket's window entry, so a fleet shed can retract it.
        self._ticket_windows: dict[str, tuple[float, int]] = {}
        self._lock = threading.Lock()
        self.fleet: FleetLeases | None = None

    def _restamp_window(self, ticket: str, now: float) -> None:
        """Move one ticket's dispatch-window entry to ``now`` (time order kept)."""
        with self._lock:
            entry = self._ticket_windows.get(ticket)
            key = self._tickets.get(ticket, (None, ""))[0]
            rung = None if key is None else self._rungs.get(key)
            if entry is None or rung is None or now <= entry[0]:
                return
            try:
                rung.window.remove(entry)
            except ValueError:
                return
            moved = (now, entry[1])
            rung.window.append(moved)
            self._ticket_windows[ticket] = moved

    def attach_fleet_gate(self, gate: FleetLaneGate) -> None:
        """Bind the host's fleet-wide lane gate (``fleet_lanes``); call before serving."""
        self.fleet = FleetLeases(gate, clock=self._clock)

    def fleet_acquire(
        self,
        ticket: str,
        lane: FleetLane,
        *,
        reserved_tokens: int = 0,
        deadline_seconds: float = float("inf"),
    ) -> FleetLaneShed | None:
        """Ask the fleet gate for ``ticket``'s dispatch; on a shed retract the ticket.

        Without an attached gate the fleet rate is not enforced (admitted).
        A shed takes the ticket back as if it was never reserved, its
        dispatch-window entry included, so the worker's own rate window
        counts only dispatches that really went out.
        """
        if self.fleet is None:
            return None
        shed = self.fleet.acquire(
            ticket, lane, reserved_tokens=reserved_tokens, deadline_seconds=deadline_seconds
        )
        if shed is None:
            # A queue lane may have held the dispatch for its slot: the
            # worker's own window counts it when it really leaves, so a
            # stricter local rate keeps binding after the wait.
            self._restamp_window(ticket, self._clock())
        else:
            with self._lock:
                entry = self._ticket_windows.pop(ticket, None)
                key = self._tickets.get(ticket, (None, ""))[0]
                rung = None if key is None else self._rungs.get(key)
                if entry is not None and rung is not None:
                    try:
                        rung.window.remove(entry)
                    except ValueError:
                        pass
                    else:
                        rung.window_requests -= 1
                        rung.window_tokens -= entry[1]
                self._release_locked(ticket)
        return shed

    def reserve(
        self,
        key: RungLoadKey,
        *,
        organization_id: str,
        weight: int,
        bound: int | None,
        fair_share: bool,
        requests_per_minute: int | None = None,
        tokens_per_minute: int | None = None,
        cache_priority_alpha: float | None = None,
        reserved_tokens: int = 0,
        warm_session: bool = True,
        fresh_spill_fraction: float | None = None,
        force: bool = False,
        hard_bound: bool = False,
        overflow_ceiling: float | None = None,
        rate_retry: bool = False,
        class_cap: tuple[int, int] | None = None,
        fast: bool = False,
        fast_reserve: int | None = None,
        fast_reserve_hard: bool = True,
        failover_cap: int | None = None,
        share_exempt: bool = False,
    ) -> str | RungShed:
        """Reserve one slot on a policy-bounded rung, or shed with a reason.

        Args:
            key: Physical rung identity.
            organization_id: Authorized organization for share accounting.
            weight: The organization's fair-share weight (>= 1).
            bound: The rung's authored per-worker in-flight cap, or ``None``
                when only rate windows are authored.
            fair_share: Whether contended admission is weighted max-min fair.
            requests_per_minute: Authored per-worker dispatch rate cap.
            tokens_per_minute: Authored per-worker token rate cap.
            cache_priority_alpha: Congestion multiplier for the cache-priority
                fairness term; ``None`` leaves base weights.
            reserved_tokens: Worst-case tokens this dispatch reserves, counted
                against the token window.
            warm_session: Whether the request's affinity fingerprint holds a
                live sticky binding on THIS rung (its provider cache is warm
                here); fresh sessions shed at the early threshold.
            fresh_spill_fraction: Fraction of the bound where fresh sessions
                shed early; ``None`` disables the early threshold.
            force: Admit past soft policy limits when the caller permits overflow.
            hard_bound: Recheck the capacity ceiling even on a forced rate-window retry.
            overflow_ceiling: In-flight cap a forced admission may not exceed
                (a priority caller overflowing a refusing bound); ``None`` = none.
            rate_retry: Skip rate windows, not capacity, fairness or fresh-session checks.
            class_cap: ``(request class, cap)``: shed once this rung holds ``cap``
                in-flight reservations of that class, even on a forced overflow
                (``class_throttles.class_concurrency_cap``); ``None`` = no cap.
            fast: A ``:fast`` reservation: it may hold the upper half of
                ``bound`` (at least one) and skips fair share; while one is
                held, every other reservation may hold only the lower half (at
                least one), so the shared decode batch stays small. Rate
                windows apply to both, except on a forced retry (which skips
                the window it shed on).
            fast_reserve: Slots of ``bound`` kept for ``:fast`` at all times
                (``class_throttles.fast_reserve_slots``), replacing the
                in-flight split: every other reservation holds at most
                ``bound - fast_reserve`` and a ``:fast`` one admits while the
                rung holds fewer than ``bound``; ``None`` keeps the split.
            fast_reserve_hard: Whether the reserve refuses (a ``refuse``
                lane): the regular share and the bound are hard for everyone.
                ``False`` (an ``overflow`` lane) keeps them soft: a regular
                request past its share spills first, so :fast has first claim
                on the reserved slots, and its forced pass admits as today.
            failover_cap: A forced FAILOVER pass (``force`` set): the most
                such passes this rung may hold in flight on top of its bound
                (``lane_saturation.failover_overflow_cap``); at the cap the
                pass sheds as a hit overflow ceiling. ``None`` = not a failover.
            share_exempt: Skip strict lane share for this reservation (a
                continuation's later dispatch, a pinned rung); it still counts.

        Returns:
            An opaque ticket on admission, else the shed disclosure.
        """
        now = self._clock()
        with self._lock:
            rung = self._rungs.setdefault(key, _RungLoad())
            organization = rung.organizations.setdefault(organization_id, _OrganizationLoad())
            # A shed still marks demand: the flooded-out organization's share
            # is reserved as slots free, which is what converges to fairness.
            organization.last_seen = now
            organization.weight = weight
            self._prune(key, rung, now)
            self._prune_window(rung, now)
            # The :fast split (class_throttles): fast reservations hold at most
            # the upper half of the bound and skip fair share; while any is
            # held, everyone else holds at most the lower half. Both are hard
            # (a hit overflow ceiling: no overflow retries the rung). Fast
            # ignores the total, so a full rung can hold bound + ceil(bound/2)
            # until the requests already on it finish.
            # The always-on reserve (dispatch_policy.fast_reserve_fraction):
            # others hold at most the regular share and never the full bound
            # (:fast may hold the share's free slots too); fast admits below
            # the bound. On a refuse lane both are hard, like the split; on an
            # overflow lane both are soft, so a shed spills to the next rung
            # and only a forced pass (every rung refused) goes past, as today.
            if bound is not None and fast_reserve is not None:
                full = rung.total >= bound
                regular_full = rung.total - rung.fast >= bound - fast_reserve
                if fast_reserve_hard:
                    if full or (not fast and regular_full):
                        return RungShed("queue_bound", overflow_ceiling=True)
                elif not force and full:
                    return RungShed("queue_bound")
            elif bound is not None and (fast or rung.fast):
                if fast and rung.fast >= max(1, bound - bound // 2):
                    return RungShed("queue_bound", overflow_ceiling=True)
                if not fast and rung.total - rung.fast >= max(1, bound // 2):
                    return RungShed("queue_bound", overflow_ceiling=True)
            # ``force`` stays: a forced retry must skip the window it shed on.
            if fast:
                bound, fair_share, overflow_ceiling = None, False, None
            # Under a reserve every other reservation lives in the regular
            # share: its bound, fresh spill and fair share read the regular
            # count against ``bound - fast_reserve``, never the slots :fast holds.
            # A forced pass on an overflow lane (a forced rate redial included)
            # is judged against the full bound, as today: the soft reserve
            # never ends in a refusal there.
            occupied = rung.total
            regular_only = fast_reserve is not None and (fast_reserve_hard or not force)
            if bound is not None and regular_only:
                bound, occupied = bound - fast_reserve, rung.total - rung.fast
            verdict = None
            if self.strict_share and bound is not None and not share_exempt:
                congestion = occupied / bound
                verdict = lane_share.strict_share_verdict(
                    rung.organizations,
                    organization,
                    lambda candidate_id, weight: lane_share.effective_weight(
                        weight,
                        _cached_fraction(rung, candidate_id),
                        alpha=cache_priority_alpha,
                        congestion=congestion,
                    ),
                    active_since=now - self._window,
                    regular_only=regular_only,
                    bound=bound,
                    occupied=occupied,
                    force=force,
                )
                if verdict == "refuse":
                    self._share_counters.record(key, organization_id, "refuse")
                    return RungShed("fair_share_shed", overflow_ceiling=True, share_refused=True)
                if verdict == "borrow":
                    bound = None  # Past the bound to the borrow ceiling; rates still apply.
            if hard_bound and bound is not None and occupied >= bound:
                return RungShed("queue_bound")
            # A class cap is hard: marked as a hit overflow ceiling so no
            # priority overflow retries the rung (lane_saturation.overflow_target).
            if class_cap is not None and rung.classes.get(class_cap[0], 0) >= class_cap[1]:
                return RungShed("queue_bound", overflow_ceiling=True)
            if force and failover_cap is not None and rung.failover_forced >= failover_cap:
                return RungShed("queue_bound", overflow_ceiling=True)
            # The admitted count itself must stay within the ceiling, so a
            # fractional ceiling floors: 1.5x a bound of 5 holds 7, never 8.
            if force and overflow_ceiling is not None and rung.total + 1 > overflow_ceiling:
                return RungShed("queue_bound", overflow_ceiling=True)
            # A forced admission skips the soft limits exactly as the free
            # caller's historical overflow does (a priority overflow's only
            # extra limit is the ceiling above), so a forced retry can never
            # shed on the same window again and loop; a scheduled rate redial
            # rechecks the rate windows (a priority one against its ceiling).
            if not force or rate_retry:
                shed = self._shed_reason(
                    rung,
                    organization,
                    now=now,
                    bound=None if force and overflow_ceiling is not None else bound,
                    fair_share=fair_share,
                    requests_per_minute=requests_per_minute,
                    tokens_per_minute=tokens_per_minute,
                    cache_priority_alpha=cache_priority_alpha,
                    reserved_tokens=reserved_tokens,
                    warm_session=warm_session,
                    fresh_spill_fraction=fresh_spill_fraction,
                    skip_rate=rate_retry,
                    occupied=occupied,
                    regular_only=regular_only,
                )
                if shed is not None:
                    return shed
            if verdict == "borrow":
                self._share_counters.record(key, organization_id, "borrow")
            organization.inflight += 1
            rung.total += 1
            # Every policy reservation feeds the dispatch window, not only
            # rate-authored ones: a bound-only rung that later throttles must
            # clamp its learned ceiling to a REAL observed rate, never to an
            # empty window's floor of one.
            rung.window.append((now, reserved_tokens))
            rung.window_requests += 1
            rung.window_tokens += reserved_tokens
            ticket = f"rung-{uuid.uuid4().hex}"
            self._ticket_windows[ticket] = (now, reserved_tokens)
            self._tickets[ticket] = (key, organization_id)
            if class_cap is not None:
                rung.classes[class_cap[0]] = rung.classes.get(class_cap[0], 0) + 1
                self._ticket_classes[ticket] = class_cap[0]
            if fast:
                rung.fast += 1
                organization.fast += 1
                self._fast_tickets.add(ticket)
            if force and failover_cap is not None:
                rung.failover_forced += 1
                self._failover_tickets.add(ticket)
            return ticket

    def share_counters(self, *, per_rung: bool = False) -> list[lane_share.LaneShareCounter]:
        """Strict-share counts per (rung, organization), or per rung with ``per_rung``."""
        with self._lock:
            counters = self._share_counters
            return counters.per_rung() if per_rung else counters.per_organization()

    def can_admit(
        self,
        key: RungLoadKey,
        *,
        organization_id: str,
        weight: int,
        bound: int | None,
        fair_share: bool,
        requests_per_minute: int | None,
        tokens_per_minute: int | None,
        cache_priority_alpha: float | None,
        reserved_tokens: int,
        fast_reserve: int | None = None,
    ) -> bool:
        """Check current local headroom without reserving or consuming a rate-window slot.

        This is an elective recovery hint only. Dispatch still performs the atomic
        reservation and may shed if competing traffic consumed the headroom meanwhile.
        ``fast_reserve`` judges an ordinary trial against the regular share
        exactly as ``reserve`` does (pass ``None`` for a ``:fast`` trial).
        """
        now = self._clock()
        with self._lock:
            rung = self._rungs.get(key)
            if rung is None:
                return True
            organization = rung.organizations.setdefault(organization_id, _OrganizationLoad())
            organization.last_seen = now
            organization.weight = weight
            self._prune(key, rung, now)
            self._prune_window(rung, now)
            occupied = rung.total
            if bound is not None and fast_reserve is not None:
                if rung.total >= bound:
                    return False
                bound, occupied = bound - fast_reserve, rung.total - rung.fast
            return (
                self._shed_reason(
                    rung,
                    organization,
                    now=now,
                    bound=bound,
                    occupied=occupied,
                    regular_only=fast_reserve is not None,
                    fair_share=fair_share,
                    requests_per_minute=requests_per_minute,
                    tokens_per_minute=tokens_per_minute,
                    cache_priority_alpha=cache_priority_alpha,
                    reserved_tokens=reserved_tokens,
                    warm_session=True,
                    fresh_spill_fraction=None,
                )
                is None
            )

    def _shed_reason(
        self,
        rung: _RungLoad,
        organization: _OrganizationLoad,
        *,
        now: float,
        bound: int | None,
        fair_share: bool,
        requests_per_minute: int | None,
        tokens_per_minute: int | None,
        cache_priority_alpha: float | None,
        reserved_tokens: int,
        warm_session: bool,
        fresh_spill_fraction: float | None,
        skip_rate: bool = False,
        occupied: int | None = None,
        regular_only: bool = False,
    ) -> RungShed | None:
        """Decide one reservation under the registry lock; ``None`` admits.

        ``occupied`` is the in-flight count ``bound`` is judged against
        (default the rung's total; the regular count under a ``:fast`` reserve).
        ``regular_only`` counts each organization's regular reservations only
        in fair share, so holding :fast never costs an organization its share.

        The bound is hard: at or beyond it every arrival spills, which is the
        queue-death fix. Fresh sessions (no warm sticky standing on this rung)
        spill earlier, at ``bound * fresh_spill_fraction``, reserving the top
        slice of the bound for sessions whose provider cache lives here. The
        rate check sheds a dispatch the sliding window cannot absorb under the
        working ceiling (the authored rate clamped by the learned one) BEFORE
        the provider answers 429. Below all of those, fairness sheds an
        over-share organization only when the remaining slots are reserved for
        other recently active under-share organizations; otherwise unused
        capacity is borrowable. Shares stay EXACT (a 3:1:1 weighting of a
        bound of 8 guarantees 4.8:1.6:1.6, never a per-share rounding), and
        only the AGGREGATE reservation is floored to whole slots: slots are
        indivisible, so the sub-slot remainder of the summed deficits is
        capacity no organization could occupy right now, and reserving it
        would strand the bound's last slots against sustained demand (three
        equal organizations on a bound of 8 would otherwise freeze at 6).
        With ``cache_priority_alpha`` authored, every share reads EFFECTIVE
        weights ``weight * (1 + alpha * congestion * cached_fraction)``, so the
        boost is zero on an idle rung and strongest exactly at saturation.
        """
        held = rung.total if occupied is None else occupied
        if bound is not None:
            if held >= bound:
                return RungShed("queue_bound")
            if (
                fresh_spill_fraction is not None
                and not warm_session
                and held >= bound * fresh_spill_fraction
            ):
                return RungShed("fresh_session_spill")
        working_rpm = self._working_rpm(rung, requests_per_minute, now)
        if not skip_rate and working_rpm is not None and rung.window_requests + 1 > working_rpm:
            return RungShed("rate_limit", learned_requests_per_minute=rung.learned_rpm)
        # Burst allowance: a single request whose worst-case reservation alone
        # exceeds the token cap must still be admissible into an EMPTY window
        # (deepseek p99 input is 230k tokens against 125k/worker pilot caps),
        # or the cap becomes a permanent shed loop for big prompts rather than
        # rate limiting. It then occupies the window and blocks further
        # dispatches until it slides out.
        if (
            not skip_rate
            and tokens_per_minute is not None
            and rung.window_tokens > 0
            and rung.window_tokens + reserved_tokens > tokens_per_minute
        ):
            return RungShed("rate_limit", learned_requests_per_minute=rung.learned_rpm)
        if not fair_share or bound is None:
            return None
        congestion = held / bound
        recency_floor = organization.last_seen - self._window
        # Each ACTIVE organization's effective weight is resolved once; the
        # requesting organization is always active (its last_seen was just
        # stamped), so the ``next`` below cannot exhaust.
        weighted = [
            (
                candidate,
                lane_share.effective_weight(
                    candidate.weight,
                    _cached_fraction(rung, candidate_id),
                    alpha=cache_priority_alpha,
                    congestion=congestion,
                ),
            )
            for candidate_id, candidate in rung.organizations.items()
            if candidate.inflight > 0 or candidate.last_seen >= recency_floor
        ]
        total_weight = sum(weight for _candidate, weight in weighted)
        own_weight = next(weight for candidate, weight in weighted if candidate is organization)
        share = bound * own_weight / total_weight

        def holding(candidate: _OrganizationLoad) -> int:
            return candidate.inflight - candidate.fast if regular_only else candidate.inflight

        if holding(organization) + 1 <= share:
            return None
        reserved_deficit = sum(
            max(0.0, bound * weight / total_weight - holding(candidate))
            for candidate, weight in weighted
            if candidate is not organization
        )
        if held + 1 + int(reserved_deficit) > bound:
            return RungShed("fair_share_shed")
        return None

    def _working_rpm(self, rung: _RungLoad, authored: int | None, now: float) -> float | None:
        """Return the rung's working request ceiling, advancing calibration.

        The working ceiling is the authored rate clamped by the learned one.
        Lazily applied here (no timer thread): an expired learned ceiling (no
        throttle for the expiry horizon) is forgotten, and every elapsed
        recovery interval since the last creep raises the learned ceiling by
        the creep fraction (at least one request), capped at the authored rate
        when one is authored and unbounded otherwise, because each creep step
        is exactly "send a few more and see whether they make it further".

        Args:
            rung: The rung's mutable state, under the registry lock.
            authored: The authored per-worker requests-per-minute, if any.
            now: Monotonic decision time.

        Returns:
            The working ceiling, or ``None`` when nothing limits requests.
        """
        learned = rung.learned_rpm
        if learned is not None:
            if now - rung.learned_throttled_at >= LEARNED_EXPIRY_SECONDS:
                learned = None
            else:
                steps = int((now - rung.learned_crept_at) // LEARNED_RECOVERY_INTERVAL_SECONDS)
                for _ in range(steps):
                    learned += max(1.0, float(math.ceil(LEARNED_CREEP_FRACTION * learned)))
                    if authored is not None and learned >= authored:
                        learned = float(authored)
                        break
                if steps:
                    rung.learned_crept_at += steps * LEARNED_RECOVERY_INTERVAL_SECONDS
            rung.learned_rpm = learned
        if learned is None:
            return None if authored is None else float(authored)
        if authored is None:
            return learned
        return min(float(authored), learned)

    def record_throttle(self, key: RungLoadKey) -> None:
        """Clamp one rung's learned request ceiling after a provider throttle.

        The ceiling becomes the dispatch rate actually observed in the sliding
        window at this moment times the clamp factor: the provider just proved
        the observed rate is too high, so the worker assumes it throttles
        there again and lets recovery creep re-discover the real headroom. The
        value is a float and may sit below one request per minute (floored
        only at a small positive minimum), because per-worker ceilings
        multiply across the fleet and some provider accounts allow less than
        one request per worker per minute.

        Args:
            key: Physical rung identity.
        """
        now = self._clock()
        with self._lock:
            rung = self._rungs.setdefault(key, _RungLoad())
            self._prune_window(rung, now)
            rung.learned_rpm = max(LEARNED_MINIMUM_RPM, rung.window_requests * LEARNED_CLAMP_FACTOR)
            rung.learned_throttled_at = now
            rung.learned_crept_at = now

    def record_settle(
        self,
        key: RungLoadKey,
        organization_id: str,
        *,
        cached_tokens: int,
        input_tokens: int,
    ) -> None:
        """Fold one settled attempt's cached-token fraction into the org EWMA.

        Args:
            key: Physical rung identity.
            organization_id: The settling organization.
            cached_tokens: Provider-reported cached input tokens.
            input_tokens: Provider-reported TOTAL input tokens, which already
                include the cached ones (the same semantics settlement billing
                subtracts against), so the fraction is cached over total,
                clamped in case a provider ever reports cached outside
                [0, total].
        """
        if input_tokens <= 0:
            return
        sample = min(max(cached_tokens, 0), input_tokens) / input_tokens
        now = self._clock()
        with self._lock:
            # A long stream can settle after its organization's request-recency
            # entry was pruned; the estimate lives apart from that entry, so
            # the sample still counts without re-marking the organization
            # active for fairness.
            rung = self._rungs.setdefault(key, _RungLoad())
            self._prune_cache_fractions(rung, now)
            signal = rung.cache_fractions.get(organization_id)
            if signal is None:
                rung.cache_fractions[organization_id] = _CacheSignal(sample, now)
                return
            elapsed = max(EWMA_MINIMUM_STEP_SECONDS, now - signal.sampled_at)
            retained = 0.5 ** (elapsed / EWMA_HALF_LIFE_SECONDS)
            signal.fraction = signal.fraction * retained + sample * (1.0 - retained)
            signal.sampled_at = now

    def cached_fraction(self, key: RungLoadKey, organization_id: str) -> float:
        """Return one organization's live cached-fraction estimate on a rung.

        The same time-decayed EWMA the cache-priority fairness term weights,
        read for the cross-rung throttle decision: it tells the waterfall how
        much warm provider cache the organization actually holds on the rung
        that just throttled. Zero when the organization has no live sample
        there (never settled with usage on this worker, or its last sample is
        older than the retention horizon), which is deliberately the fail-over
        answer. Retention is enforced HERE, at read time, not only by the
        amortized sweep: a rung without an admission policy never reserves
        through this registry and a throttled attempt settles without usage,
        so nothing else is guaranteed to have pruned a returning
        organization's stale evidence before its throttle is decided.

        Args:
            key: Physical rung identity.
            organization_id: The requesting organization.

        Returns:
            The estimate in ``[0, 1]``, or ``0.0`` without a live signal.
        """
        horizon = self._clock() - EWMA_RETENTION_SECONDS
        with self._lock:
            rung = self._rungs.get(key)
            if rung is None:
                return 0.0
            signal = rung.cache_fractions.get(organization_id)
            if signal is None or signal.sampled_at < horizon:
                return 0.0
            return signal.fraction

    def learned_ceilings(self) -> dict[str, float]:
        """Return live learned request ceilings keyed by rung, for metrics.

        Keys are ``deployment_id:connection-prefix`` (catalog identifiers,
        content-free); only rungs currently holding a learned ceiling appear,
        so the map stays as small as the set of recently throttled rungs.
        Values are floats because a ceiling can sit below one per minute.
        """
        with self._lock:
            return {
                f"{deployment_id}:{connection[:8]}": rung.learned_rpm
                for (deployment_id, connection), rung in self._rungs.items()
                if rung.learned_rpm is not None
            }

    def bind(self, ticket: str, attempt_id: str) -> None:
        """Attach one reservation to its durable attempt for settle release.

        Args:
            ticket: Reservation returned by :meth:`reserve`.
            attempt_id: The durably reserved attempt now holding the slot.
        """
        with self._lock:
            if ticket in self._tickets:
                self._attempts[attempt_id] = ticket
        if self.fleet is not None:
            self.fleet.bind(ticket, attempt_id)

    def release_ticket(self, ticket: str) -> None:
        """Release one reservation that never dispatched; idempotent.

        Args:
            ticket: Reservation returned by :meth:`reserve`.
        """
        with self._lock:
            self._release_locked(ticket)
        if self.fleet is not None:
            self.fleet.release_ticket(ticket)

    def release_attempt(
        self, attempt_id: str, *, throttled: bool = False, usage: FleetUsage | None = None
    ) -> None:
        """Release the reservation held by one settled attempt; idempotent.

        Args:
            attempt_id: The settled or abandoned attempt.
            throttled: The provider throttled it (passed to the fleet gate).
            usage: Its settled usage and first-token time, when reported.
        """
        with self._lock:
            ticket = self._attempts.pop(attempt_id, None)
            if ticket is not None:
                self._release_locked(ticket)
        if self.fleet is not None:
            self.fleet.release_attempt(attempt_id, throttled=throttled, usage=usage)

    def inflight(self, key: RungLoadKey, organization_id: str | None = None) -> int:
        """Return one rung's total or per-organization in-flight count.

        Args:
            key: Physical rung identity.
            organization_id: Scope the count to one organization when given.
        """
        with self._lock:
            rung = self._rungs.get(key)
            if rung is None:
                return 0
            if organization_id is None:
                return rung.total
            organization = rung.organizations.get(organization_id)
            return 0 if organization is None else organization.inflight

    def fast_inflight(self, key: RungLoadKey) -> int:
        """Return one rung's in-flight ``:fast`` reservation count."""
        with self._lock:
            rung = self._rungs.get(key)
            return 0 if rung is None else rung.fast

    def failover_inflight(self, key: RungLoadKey) -> int:
        """Return one rung's in-flight forced FAILOVER pass count."""
        with self._lock:
            rung = self._rungs.get(key)
            return 0 if rung is None else rung.failover_forced

    def _release_locked(self, ticket: str) -> None:
        """Return one reserved slot to its rung under the registry lock."""
        entry = self._tickets.pop(ticket, None)
        self._ticket_windows.pop(ticket, None)
        if entry is None:
            return
        key, organization_id = entry
        request_class = self._ticket_classes.pop(ticket, None)
        was_fast = ticket in self._fast_tickets
        self._fast_tickets.discard(ticket)
        was_failover = ticket in self._failover_tickets
        self._failover_tickets.discard(ticket)
        rung = self._rungs.get(key)
        if rung is None:
            return
        if was_failover and rung.failover_forced > 0:
            rung.failover_forced -= 1
        if request_class is not None and rung.classes.get(request_class, 0) > 0:
            rung.classes[request_class] -= 1
        if was_fast and rung.fast > 0:
            rung.fast -= 1
        organization = rung.organizations.get(organization_id)
        if organization is not None and organization.inflight > 0:
            organization.inflight -= 1
            if was_fast and organization.fast > 0:
                organization.fast -= 1
        if rung.total > 0:
            rung.total -= 1

    def _prune(self, key: RungLoadKey, rung: _RungLoad, now: float) -> None:
        """Drop idle organizations past the activity window, bounding memory.

        Cache estimates are pruned on their own (longer) horizon and their own
        amortized cadence, so this per-reservation scan stays bounded by the
        organizations active within the ten-second window. A rung entry itself
        survives while it holds any organization, cache estimate, window
        entry, or learned ceiling, because the learned ceiling and estimates
        must outlive the traffic that taught them.
        """
        stale = [
            organization_id
            for organization_id, load in rung.organizations.items()
            if load.inflight == 0 and load.last_seen < now - self._window
        ]
        for organization_id in stale:
            del rung.organizations[organization_id]
        self._prune_cache_fractions(rung, now)
        if (
            rung.total == 0
            and not rung.organizations
            and not rung.cache_fractions
            and not rung.window
            and rung.learned_rpm is None
        ):
            self._rungs.pop(key, None)

    @staticmethod
    def _prune_cache_fractions(rung: _RungLoad, now: float) -> None:
        """Sweep expired cache estimates at most once per prune interval.

        Retention is hour-scale while reservations are per-request, so the
        sweep is amortized: between intervals the map is only read (O(1) per
        lookup), keeping the hot path independent of how many organizations
        settled on the rung in the last hour.
        """
        if now - rung.cache_pruned_at < EWMA_PRUNE_INTERVAL_SECONDS:
            return
        rung.cache_pruned_at = now
        horizon = now - EWMA_RETENTION_SECONDS
        stale = [
            organization_id
            for organization_id, signal in rung.cache_fractions.items()
            if signal.sampled_at < horizon
        ]
        for organization_id in stale:
            del rung.cache_fractions[organization_id]

    def _prune_window(self, rung: _RungLoad, now: float) -> None:
        """Slide one rung's dispatch window forward, keeping totals exact."""
        horizon = now - RATE_WINDOW_SECONDS
        window = rung.window
        while window and window[0][0] <= horizon:
            _reserved_at, tokens = window.popleft()
            rung.window_requests -= 1
            rung.window_tokens -= tokens
