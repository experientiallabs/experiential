"""Bounded native retries, failover selection and dispatch disclosures."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final, Literal

from exp.common.models.dispatch_policy import GatewayThrottleRedialPolicy
from exp.common.models.gateway_catalog import ExactModelDeployment, FailoverMode
from exp.runtime.gateway.contracts import GatewayFailure, GatewayFailureClass
from exp.runtime.gateway.health import (
    DeploymentHealthKey,
    DeploymentHealthRegistry,
    claim_route_from,
)
from exp.runtime.gateway.native_content_filter import other_providers
from exp.runtime.gateway.native_context_window import wider_windows
from exp.runtime.gateway.native_fallback_rules import (
    FallbackRules,
    RungFamilies,
    fresh_family_count,
    reserve_fresh_families,
    untried_depths,
)
from exp.runtime.gateway.routing import GatewayRoute

# The frozen native retry policy.
MAXIMUM_TOTAL_ATTEMPTS = 8
MAXIMUM_SAME_DEPLOYMENT_ATTEMPTS = 2

# Only throttles trade prompt-cache continuity against immediate failover.
# Operator schedules permit bounded redials; absent a schedule the cache
# threshold or failover mode decides whether to advance or surface the 429.
# Timeouts keep their classifier's retry flags: a 408 can retry; a silent
# first-byte stall must advance and is not a cache-preserving failure.
_CACHE_PRESERVING_NO_FAILOVER_CLASSES = frozenset({GatewayFailureClass.THROTTLED})

# A warm throttle surfaces only while the prompt cache outlives its Retry-After;
# a plan's hours-long usage window (2026-11-16) advances cold instead.
CACHE_PRESERVING_MAX_WAIT_SECONDS: Final[int] = 60

ThrottleDisposition = Literal[
    "throttle_surfaced_cache_preserving", "throttle_failover_cold", "throttle_backoff"
]
"""How a policy-authoring pool disposed of one throttle, as a disclosure code.

``throttle_surfaced_cache_preserving`` ended the ladder so the caller retries
the warm rung; ``throttle_failover_cold`` advanced past it; ``throttle_backoff``
re-dialed the same rung after the data plane waited out the pool's
``throttle_redial`` backoff. The failover code lands as the cold attempt's
``dispatch_reason`` with the throttled rung as its ``preferred_deployment``
(the counterfactual the cold restart is measured against); the backoff code
lands as the redial's ``dispatch_reason`` on the same rung; the surfaced
branch reserves no further attempt, so it is counted on the worker's
control-plane metrics instead.
"""
THROTTLE_SURFACED_CACHE_PRESERVING: Final[ThrottleDisposition] = (
    "throttle_surfaced_cache_preserving"
)
THROTTLE_FAILOVER_COLD: Final[ThrottleDisposition] = "throttle_failover_cold"
THROTTLE_BACKOFF: Final[ThrottleDisposition] = "throttle_backoff"


def throttle_disposition(
    failure: GatewayFailure,
    *,
    throttle_cache_threshold: float | None,
    cached_fraction: float,
) -> ThrottleDisposition | None:
    """Decide one throttle by the cache actually at stake, when a threshold is authored.

    Pure: the same inputs always name the same disposition, so the waterfall
    decision and its disclosure can each call it without sharing state.

    Args:
        failure: The classified failure that ended the previous dispatch.
        throttle_cache_threshold: The pool's authored cached-fraction floor,
            or ``None`` when the pool leaves the failover mode's rule in force.
        cached_fraction: The requesting organization's observed cached-token
            fraction on the throttled rung (0 without evidence).

    Returns:
        The disposition, or ``None`` when the failure is not a throttle or
        no threshold is authored (the caller applies the mode's own rule).
    """
    if (
        throttle_cache_threshold is None
        or failure.failure_class not in _CACHE_PRESERVING_NO_FAILOVER_CLASSES
    ):
        return None
    short_wait = (failure.retry_after_seconds or 0) <= CACHE_PRESERVING_MAX_WAIT_SECONDS
    if cached_fraction >= throttle_cache_threshold and short_wait:
        return THROTTLE_SURFACED_CACHE_PRESERVING
    return THROTTLE_FAILOVER_COLD


def dispatch_disclosure(
    route: GatewayRoute,
    candidate: int,
    *,
    policy_sheds: list[tuple[int, str]],
    forced_overflow: bool,
    sticky_preferred: bool = False,
    throttle_backoff: bool = False,
) -> tuple[str | None, ExactModelDeployment | None]:
    """Name why the chosen rung serves and the bypassed preferred rung, if any.

    Emission is gated so an alias the platform never opted in keeps byte-null
    disclosure columns. On a ``maximize_cache_affinity`` pool every attempt
    discloses against its own stage's first rung: ``affinity`` on the happy
    path (``affinity_sticky`` when a live sticky binding, not rendezvous,
    chose request depth 0), the shed reason when the stage lead was policy-shed in this
    reservation, ``rung_dead`` when it was bypassed by health or an earlier
    failure, ``saturated_overflow`` when the ladder force-admitted past a
    bound. On any other pool a disclosure appears only when a dispatch policy
    actually bypassed a rung in this reservation (a shed, or a
    ``throttle_failover_cold`` advance past a throttled warm rung under an
    authored ``throttle_cache_threshold``), and the preferred rung is the
    bypassed rung itself (the counterfactual the bypass is measured against).
    A post-backoff redial of a throttled rung is ``throttle_backoff`` on every
    pool: the chosen rung is the preferred rung, so no counterfactual is named.
    That holds when the redialed rung's own dispatch policy shed the redial
    and the accounting force-admitted it there anyway: the shed is remembered
    in ``policy_sheds`` and counted, but ``throttle_backoff`` wins over
    ``saturated_overflow`` and over the shed reason, because the caller waited
    the backoff for exactly this rung and the attempt row must say so.

    Args:
        route: Frozen ordered route for this request.
        candidate: The route depth about to dispatch.
        policy_sheds: ``(depth, reason)`` for every policy bypass this
            reservation, in ladder order.
        forced_overflow: Whether this dispatch was forced past a bound.
        sticky_preferred: Whether the route's depth 0 was chosen by a sticky
            spill binding rather than rendezvous order.
        throttle_backoff: Whether this dispatch re-dials the rung that just
            throttled after the data plane waited the pool's backoff.

    Returns:
        ``(dispatch_reason, preferred_deployment)``; the deployment is
        ``None`` whenever the chosen rung IS the disclosure's preferred rung.
    """
    if throttle_backoff:
        return THROTTLE_BACKOFF, None
    stage = route.snapshot.stage_for_depth(candidate)
    if stage.failover_mode == "maximize_cache_affinity":
        target_depth = route.snapshot.deployment_ids.index(stage.deployment_ids[0])
        if forced_overflow:
            reason = "saturated_overflow"
        elif candidate == target_depth:
            reason = "affinity_sticky" if sticky_preferred and candidate == 0 else "affinity"
        else:
            lead_shed = next((shed for depth, shed in policy_sheds if depth == target_depth), None)
            reason = lead_shed or "rung_dead"
    elif forced_overflow:
        target_depth = policy_sheds[0][0]
        reason = "saturated_overflow"
    elif policy_sheds:
        target_depth, reason = policy_sheds[0]
    else:
        return None, None
    if target_depth == candidate:
        return reason, None
    return reason, route.deployments[target_depth]


def next_route_candidate(
    *,
    health: DeploymentHealthRegistry,
    keys: tuple[DeploymentHealthKey, ...],
    failure: GatewayFailure,
    current_depth: int,
    attempt_counts: list[int],
    total_attempts: int,
    refusal_failover: bool,
    failover_mode: FailoverMode = "maximize_availability",
    throttle_cache_threshold: float | None = None,
    cached_fraction: float = 0.0,
    throttle_redial: GatewayThrottleRedialPolicy | None = None,
    throttle_backoff: bool = False,
    throttle_redial_budget: int = 0,
    maximum_total_attempts: int = MAXIMUM_TOTAL_ATTEMPTS,
    maximum_same_deployment_attempts: int = MAXIMUM_SAME_DEPLOYMENT_ATTEMPTS,
    fallback_rules: FallbackRules = (),
    physical_route_cap: int | None = None,
    physical_attempt_counts: list[int] | None = None,
    context_windows: Sequence[int | None] = (),
    rung_families: RungFamilies = (),
    providers: Sequence[str] = (),
) -> int | None:
    """Choose a safe retry or later exact deployment without changing logical model.

    The hard total cap ends the ladder, a retryable failure redials the same
    deployment while its bounded count and a health claim allow, and otherwise
    a failover-eligible failure (or an opted-in typed refusal) advances to the
    first claimable deployment this request has not dispatched yet, in route
    order: a rung skipped earlier (shed at its bound, passed over by affinity
    order) is revisited before later ones, and a rung already dispatched is
    never dialed again except by the same-deployment redial above.

    A pool authoring ``throttle_redial`` turns a throttle into a bounded
    backoff-and-redial on the warm rung first: when the data plane reports it
    has waited the schedule (``throttle_backoff``), the same rung is claimed
    through its own throttle window while the per-rung redial cap and the
    total cap allow. With a schedule authored a throttle never surfaces
    mid-ladder; once the redials are spent (or the data plane declined to
    wait, because the wait would not fit the deadline or the rung was not
    worth it) the throttle advances like any failover-eligible failure, and
    the caller sees a 429 only when the whole ladder is exhausted.

    A throttle (429) is the one failure whose failover is a cache-stakes
    decision. When the pool authors ``throttle_cache_threshold`` it is the
    authoritative throttle control under every ``failover_mode``: the throttle
    surfaces to the caller (who retries the warm rung after the provider's
    backoff, keeping its prompt cache) exactly when ``cached_fraction``, the
    requesting organization's observed cached-token fraction on the throttled
    rung, is at or above the threshold, and fails over cold otherwise. A
    threshold of ``0.0`` therefore always surfaces, and an organization with
    no cache evidence on the rung (fraction 0) always fails over: a request is
    never stranded to protect cache that does not exist. Without a threshold
    the mode's fixed rule applies: ``maximize_cache`` surfaces every throttle,
    while ``maximize_cache_affinity`` deliberately does NOT share that
    short-circuit (its cache story is the deterministic rendezvous alternate)
    and fails over exactly like ``maximize_availability``. In both shapes a
    same-request redial of the throttled rung is impossible, because the 429
    sets the rung's throttle window before the next candidate is chosen, so
    surfacing is the only cache-preserving move.

    Timeouts are identical in every mode: a retryable 408 redials the warm
    rung via its own ``retryable_same_deployment`` flag, while a
    first-byte/header-phase stall is a dead lane the classifier marks
    non-redialable and so still fails over. Operational deadness (auth,
    not-found, provider 5xx, transport) and client errors are identical in
    every mode too: deadness always fails over, client errors never do.

    A provider context-window rejection advances once, only to a wider rung
    (``native_context_window``). A transport failure is never decided by cache
    stakes: it (like a ``malformed_tool_call``) takes an untried sibling before any redial.
    When a request's only dial failed and no sibling can serve, its redial
    through the rung's open circuit gets the forced claim a fresh first dial
    would; any later redial stays behind the circuit.

    Args:
        health: Revision-isolated circuit and throttle registry.
        keys: One health key per ordered route deployment.
        failure: The classified failure that ended the previous dispatch.
        current_depth: Route position of the failed dispatch.
        attempt_counts: Physical dispatch counts per route position.
        total_attempts: Physical dispatches so far across the whole request.
        refusal_failover: Whether a typed precommit refusal may advance.
        failover_mode: The pool's per-model failover policy.
        throttle_cache_threshold: The pool's authored cached-fraction floor
            for surfacing a throttle, or ``None`` to keep the mode's rule.
        cached_fraction: The requesting organization's observed cached-token
            fraction on the rung at ``current_depth`` (0 without evidence);
            read only against an authored threshold.
        throttle_redial: The pool's authored backoff-and-redial schedule, or
            ``None`` to keep throttles failover-only.
        throttle_backoff: Whether the data plane waited the schedule's
            backoff and asks to redial the throttled rung.
        throttle_redial_budget: Post-backoff redials this request may still
            make on the rung at ``current_depth`` (its admission-time budget
            less the redials already reserved there); the budget counts only
            post-backoff redials, so an earlier retryable-class redial there
            never spends it.
        maximum_total_attempts: Hard cap across retries and deployments.
        maximum_same_deployment_attempts: Initial dispatch plus safe retries
            per deployment.
        fallback_rules: Each depth's ``failover_only_on`` set (``None`` for an
            unrestricted rung); empty when no rung authored one. A rule rung is
            claimed only when the failure spells one of its tokens, and then
            even for a class the route policy would not advance.
        physical_route_cap: Physical dispatches allowed per route position.
        physical_attempt_counts: Physical dispatch counts per route position.
        context_windows: Each depth's advertised context window (``None``
            when the catalog states none); empty when unknown for the route.
            Read only for a provider context-window rejection.
        rung_families: Each depth's family; a tight budget reaches an undialed
            one before any redial or sibling (``reserve_fresh_families``).
        providers: Each depth's upstream (``rung_upstream``), for a content-filter refusal.

    Returns:
        The claimed route index, or ``None`` when the ladder is exhausted.
    """
    if total_attempts >= maximum_total_attempts:
        return None
    physical_counts = physical_attempt_counts or attempt_counts
    refusal_eligible = failure.failure_class == GatewayFailureClass.REFUSAL and refusal_failover
    remaining_attempts = maximum_total_attempts - total_attempts
    rules = fallback_rules or (None,) * len(keys)
    unrestricted = failure.failover_eligible or refusal_eligible
    depths = untried_depths(
        rules, failure, physical_counts, current_depth, unrestricted=unrestricted
    )
    depths = wider_windows(depths, failure, current_depth, context_windows)
    depths = other_providers(depths, failure, current_depth, providers, refusal_failover, rules)
    # A redial spends an attempt on a family already dialed, so it waits while
    # the attempts left are all needed to reach the undialed ones; those come
    # first in the ladder (``reserve_fresh_families``).
    reserved = bool(rung_families) and (
        fresh_family_count(depths, rung_families, physical_counts) >= remaining_attempts
    )
    if rung_families:
        depths = reserve_fresh_families(depths, rung_families, physical_counts, remaining_attempts)
    same_permitted = (
        physical_route_cap is None or physical_counts[current_depth] < physical_route_cap
    )
    same_redial = (
        same_permitted
        and failure.retryable_same_deployment
        and attempt_counts[current_depth] < maximum_same_deployment_attempts
    )
    # A reset (a redial meets the same burst) and a malformed tool call (its rung
    # resamples it likeliest) take an untried sibling, and its cache miss, first.
    sibling_first = (
        failure.failure_class == GatewayFailureClass.TRANSPORT or failure.malformed_tool_call
    )
    if same_redial and not sibling_first and not reserved and health.claim(keys[current_depth]):
        return current_depth
    throttled = failure.failure_class in _CACHE_PRESERVING_NO_FAILOVER_CLASSES
    if throttle_redial is not None and throttled:
        # The data plane waited the pool's backoff: redial the warm rung
        # through its own throttle window while the redial cap allows.
        if (
            throttle_backoff
            and same_permitted
            and not reserved
            and throttle_redial_budget > 0
            and health.claim_throttle_redial(keys[current_depth])
        ):
            return current_depth
    else:
        # A throttle either surfaces (the caller retries the warm rung after
        # the backoff window, keeping its cache) or advances cold. An authored
        # threshold decides by the cache at stake; otherwise maximize_cache alone surfaces.
        disposition = throttle_disposition(
            failure,
            throttle_cache_threshold=throttle_cache_threshold,
            cached_fraction=cached_fraction,
        )
        if disposition == THROTTLE_SURFACED_CACHE_PRESERVING:
            return None
        warm_mode = disposition is None and failover_mode == "maximize_cache"
        short_wait = (failure.retry_after_seconds or 0) <= CACHE_PRESERVING_MAX_WAIT_SECONDS
        if warm_mode and throttled and short_wait:
            return None
    candidate = claim_route_from(health, keys, 0, depths) if depths else None
    if candidate is None and same_redial:
        if health.claim(keys[current_depth]):
            candidate = current_depth
        elif total_attempts <= 1:
            # The request's one dial failed, nothing else can serve, and the
            # circuit is open: load shedding, not a verdict. A fresh request would
            # be force-admitted here, so this redial is too (a throttle refuses).
            candidate = claim_route_from(health, keys, 0, (current_depth,))
    return candidate
