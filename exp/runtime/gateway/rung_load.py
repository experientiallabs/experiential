"""Per-rung load state and calculations performed under the admission registry lock."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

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


@dataclass
class _OrganizationLoad:
    """Per-organization in-flight count and recency on one rung.

    Attributes:
        inflight: Number of outstanding reservations. Defaults to 0.
        last_seen: Monotonic time of the latest activity. Defaults to 0.0.
        weight: Relative share of capacity under contention. Defaults to 1.
        fast: Outstanding reservations in the fast class. Defaults to 0.
    """

    inflight: int = 0
    last_seen: float = 0.0
    weight: int = 1
    # Of ``inflight``, the organization's :fast reservations (a reserve's
    # fair share counts only the regular ones).
    fast: int = 0


@dataclass
class _CacheSignal:
    """One organization's cache EWMA on one rung and its last sample time.

    Attributes:
        fraction: Estimated fraction of input tokens served from cache.
        sampled_at: Monotonic time of the last cache sample.
    """

    fraction: float
    sampled_at: float


@dataclass
class _RungLoad:
    """Aggregate, per-organization, and rate-window state for one rung.

    Attributes:
        total: Number of outstanding reservations on this deployment. Defaults to 0.
        organizations: Per-organization counters contributing to this load. Empty by default.
        cache_fractions: Cache estimates retained independently of admission activity. Empty by
            default.
        cache_pruned_at: Monotonic time of the last cache sweep. Defaults to 0.0.
        window: Dispatch times and reserved token counts in the rate window. Empty by default.
        window_requests: Requests remaining in the sliding window. Defaults to 0.
        window_tokens: Tokens reserved within the sliding window. Defaults to 0.
        learned_rpm: Request rate inferred from provider throttles, if known.
        learned_throttled_at: Monotonic time of the last provider throttle. Defaults to 0.0.
        learned_crept_at: Time through which rate recovery has been applied. Defaults to 0.0.
        classes: In-flight reservations by caller priority class. Empty by default.
        fast: Outstanding reservations in the fast class. Defaults to 0.
        failover_forced: Active reservations forced through a failover pass. Defaults to 0.
    """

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


def cached_fraction(rung: _RungLoad, organization_id: str) -> float:
    """Return one organization's live cache estimate on this rung, else zero."""
    signal = rung.cache_fractions.get(organization_id)
    return 0.0 if signal is None else signal.fraction


def effective_rpm(rung: _RungLoad, authored: int | None, now: float) -> float | None:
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


def prune_cache_fractions(rung: _RungLoad, now: float) -> None:
    """Sweep expired cache estimates at most once per prune interval.

    Retention is hour-scale while reservations are per-request, so the
    sweep is amortized: between intervals the map is only read (O(1) per
    lookup), keeping the hot path independent of how many organizations
    settled on the rung in the last hour.

    Args:
        rung: Mutable cache estimates owned by the locked admission registry.
        now: Monotonic time at which to check the retention horizon.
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


def prune_window(rung: _RungLoad, now: float) -> None:
    """Expire reservations at or before the start of the sliding rate window.

    Args:
        rung: Load counters and ordered reservations held under the registry lock.
        now: Monotonic time at which to enforce the request and token limits.
    """
    horizon = now - RATE_WINDOW_SECONDS
    window = rung.window
    while window and window[0][0] <= horizon:
        _reserved_at, tokens = window.popleft()
        rung.window_requests -= 1
        rung.window_tokens -= tokens


def record_cache_sample(rung: _RungLoad, organization_id: str, sample: float, now: float) -> None:
    """Update one cache fraction without renewing the fairness reservation.

    Args:
        rung: Mutable load under the worker registry lock.
        organization_id: Organization receiving the cache hit.
        sample: Fraction of the settled input served from cache, from zero to one.
        now: Monotonic sample time in seconds.
    """
    prune_cache_fractions(rung, now)
    signal = rung.cache_fractions.get(organization_id)
    if signal is None:
        rung.cache_fractions[organization_id] = _CacheSignal(sample, now)
        return
    elapsed = max(EWMA_MINIMUM_STEP_SECONDS, now - signal.sampled_at)
    retained = 0.5 ** (elapsed / EWMA_HALF_LIFE_SECONDS)
    signal.fraction = signal.fraction * retained + sample * (1.0 - retained)
    signal.sampled_at = now
