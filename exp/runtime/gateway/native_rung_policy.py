"""Per-reservation dispatch-policy decisions for the native waterfall.

The accounting bridge reserves every physical dispatch immediately before
network work; these helpers make the two policy decisions it needs at that
moment without owning state of their own. ``reserve_rung_slot`` asks the
worker's load registry whether a policy-bounded rung admits the dispatch or
sheds it sideways, folding in the affinity pool's warm-session standing.
``failed_dispatch_candidate`` turns a classified failure into the ladder's
next candidate, reading the requesting organization's observed cached
fraction on the failed rung so a pool authoring ``throttle_cache_threshold``
can dispose of a throttle by the cache actually at stake, and honoring a
post-backoff redial under an authored ``throttle_redial`` schedule.
``throttle_redial_budgets`` applies the same cache-stakes gate at
admission, per rung, so the data plane knows how long each rung is worth
waiting on before the first throttle arrives.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections.abc import Callable

from exp.common.core.artifacts import JsonObject
from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.runtime.gateway.class_throttles import (
    class_concurrency_cap,
    fast_on_rung,
    fast_reserve_slots,
)
from exp.runtime.gateway.contracts import (
    GatewayEvent,
    GatewayFailure,
    GatewayFailureClass,
    GatewayRequest,
)
from exp.runtime.gateway.fleet_lanes import FleetLane, FleetUsage
from exp.runtime.gateway.health import DeploymentHealthKey, DeploymentHealthRegistry
from exp.runtime.gateway.lane_saturation import failover_overflow_cap, priority_overflow_ceiling
from exp.runtime.gateway.native_content_filter import route_providers
from exp.runtime.gateway.native_context_window import route_context_windows
from exp.runtime.gateway.native_execution import (
    InflightRequest,
    deployment_health_key,
    rung_load_key,
)
from exp.runtime.gateway.native_fallback_rules import route_fallback_rules, route_rung_families
from exp.runtime.gateway.native_retry import (
    THROTTLE_BACKOFF,
    THROTTLE_FAILOVER_COLD,
    ThrottleDisposition,
    next_route_candidate,
    throttle_disposition,
)
from exp.runtime.gateway.native_settlement import (
    first_token_at_from_settlement,
    graceful_transport_retirement,
    settlement_rate_limit,
)
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.rung_admission import RungLoadRegistry, RungShed, RungShedReason
from exp.runtime.gateway.sticky_affinity import StickySpillRegistry

_logger = logging.getLogger(__name__)


def reserve_rung_slot(
    loads: RungLoadRegistry,
    sticky: StickySpillRegistry,
    entry: InflightRequest,
    deployment: ExactModelDeployment,
    *,
    reserved_tokens: int,
    force: bool,
    rate_retry: bool = False,
    failover_pass: bool = False,
) -> str | RungShed | None:
    """Reserve one policy-bounded slot on a rung, or report the shed.

    Args:
        loads: The worker's per-rung in-flight and rate-window registry.
        sticky: The worker-local conversation-to-rung bindings.
        entry: The owning in-flight request (organization and weight).
        deployment: The claimed rung about to dispatch.
        reserved_tokens: Worst-case tokens this dispatch reserves, counted
            against the rung's token window when one is authored.
        force: Admit past soft policy limits when overflow is explicitly allowed.
        rate_retry: Skip only rate-window checks after scheduled backoff.
        failover_pass: A forced pass of a FAILOVER (``failover_pass``): the
            rung's bound, refusing or not, admits it while the rung holds
            fewer than ``failover_overflow_cap(bound)`` such passes in flight,
            so a request whose rung already failed is not ended by a sibling's
            saturation bound, yet a dead lane cannot move its whole load here.

    Returns:
        An opaque reservation ticket, the shed disclosure, or ``None``
        when the rung authors no admission policy (the untouched default).
    """
    policy = deployment.gateway.dispatch
    authored = policy is not None and (
        policy.concurrency_bound is not None
        or policy.requests_per_minute is not None
        or policy.tokens_per_minute is not None
        or policy.fleet is not None
    )
    # A host class cap on a self-hosted rung (class_throttles); None elsewhere.
    class_cap = class_concurrency_cap(entry.authorization, deployment)
    if not authored and loads.default_bound is None and class_cap is None:
        return None
    # An unauthored bound falls back to the worker's default lane share.
    applies_default = policy is None or policy.concurrency_bound is None
    bound = loads.default_bound if applies_default else policy.concurrency_bound
    # Scoped routes carry admission-verified warmth for THIS rung. Ordinary
    # direct affinity routes instead read their live conversation binding. Never
    # let that unscoped binding stand in for tenant/prefix/credential evidence.
    # Either warm standing bypasses only the fresh-session early threshold.
    # The early threshold
    # only exists on affinity pools AND for requests that carry a fingerprint
    # (chat/Responses admission): a surface with no session concept
    # (embeddings, images) must never be classed fresh wholesale. A chat or
    # Responses request from an organization with prompt caching off has no
    # fingerprint and no cache to protect, so it is always a fresh session:
    # turning caching off never buys the warm sessions' top slice.
    caching_off = entry.authorization.prompt_caching_disabled and isinstance(
        entry.request, GatewayRequest
    )
    fresh_fraction = (
        policy.fresh_session_spill_fraction
        if policy is not None
        and entry.route.snapshot.stage_for_depth(
            entry.route.snapshot.deployment_ids.index(deployment.deployment_id)
        ).failover_mode
        == "maximize_cache_affinity"
        and (entry.affinity_fingerprint is not None or caching_off)
        else None
    )
    warm_session = not caching_off
    if (
        fresh_fraction is not None
        and entry.affinity_fingerprint is not None
        and not (
            # A refusing rung the host's fleet-wide cache placement names is
            # warm standing even with no binding on THIS worker: it is kept
            # through every shed (``shed_keeps_pin``), so classing it fresh
            # would answer a free caller 429 below the hard bound, in the very
            # top slice reserved for sessions whose cache lives here.
            keeps_cache_placement(entry.route, deployment)
        )
    ):
        warm_session = (
            entry.verified_warm_deployment_id == deployment.deployment_id
            and time.monotonic() < entry.verified_warm_until_monotonic
            if entry.recovery_scoped
            else sticky.bound_deployment(entry.affinity_fingerprint) == deployment.deployment_id
        )
    tokens_per_minute = None if policy is None else policy.tokens_per_minute
    refusing = applies_default or (policy is not None and policy.saturation == "refuse")
    selected_first = entry.route.resolved_route_id is not None and entry.total_attempts == 0
    # A :fast request on our GPU (class_throttles.fast_on_rung) takes the
    # upper half of the bound and leaves everyone else the lower half, or, on
    # a rung with an always-on reserve, the reserved slots stay its own.
    fast = fast_on_rung(entry.authorization, deployment)
    fast_reserve = fast_reserve_slots(deployment)
    priority = entry.authorization.priority_admission
    result = loads.reserve(
        rung_load_key(deployment),
        organization_id=entry.authorization.organization_id,
        weight=entry.authorization.fair_share_weight,
        bound=bound,
        # Weighted fairness is on for every bounded rung (dispatch_policy.fair_share).
        fair_share=True,
        requests_per_minute=None if policy is None else policy.requests_per_minute,
        tokens_per_minute=tokens_per_minute,
        cache_priority_alpha=None if policy is None else policy.cache_priority_alpha,
        reserved_tokens=reserved_tokens if tokens_per_minute is not None else 0,
        warm_session=warm_session,
        fresh_spill_fraction=fresh_fraction,
        force=force,
        # A refusing bound (the worker default, or an authored refuse) stays
        # hard for a free caller. A priority caller's shed overflows it
        # (lane_saturation.overflow_target), capped by its level; so does its
        # caller-selected first dial, which overflows even a soft bound.
        hard_bound=refusing and not priority and not failover_pass,
        overflow_ceiling=priority_overflow_ceiling(
            bound,
            priority,
            default_bound=applies_default,
            authored=(None, None)
            if policy is None
            else (policy.priority_overflow_paying, policy.priority_overflow_pro),
        )
        if (refusing or selected_first) and not failover_pass
        else None,
        rate_retry=rate_retry,
        class_cap=class_cap,
        fast=fast,
        fast_reserve=fast_reserve,
        # A refusing lane's reserve is hard; an overflow lane's stays soft, so
        # regular traffic past its share overflows as today (fast first claim).
        fast_reserve_hard=refusing,
        failover_cap=failover_overflow_cap(bound) if failover_pass else None,
        # Strict lane share (``lane_share``) judges a request's FIRST dispatch:
        # a failover, a throttle redial, a tool-search or repair round, and a
        # reasoning-pinned or refusing cache-placed rung keep continuity (they
        # still count toward the organization's holding).
        share_exempt=loads.strict_share
        and (
            entry.total_attempts > 0
            or shed_keeps_pin(
                entry.route, entry.route.snapshot.deployment_ids.index(deployment.deployment_id)
            )
        ),
    )
    if isinstance(result, str) and policy is not None and policy.fleet is not None:
        # The fleet-wide limits (fleet_lanes), asked only once this worker's
        # own policy admitted, so a local shed never spends fleet budget. Hard:
        # a hit overflow ceiling, so no forced pass lands back on the lane.
        lane = FleetLane(deployment.deployment_id, rung_load_key(deployment)[1], policy.fleet)
        fleet_shed = loads.fleet_acquire(
            result,
            lane,
            reserved_tokens=reserved_tokens,
            deadline_seconds=max(0.0, entry.deadline_monotonic - time.monotonic()),
        )
        if fleet_shed is not None:
            refuse = policy.fleet.saturation == "refuse"
            # A refusal is disclosed as a capacity shed: a rate shed on a
            # post-backoff redial would otherwise be redialed in place.
            reason: RungShedReason = (
                "rate_limit" if fleet_shed.reason == "rate" and not refuse else "queue_bound"
            )
            result = RungShed(reason, overflow_ceiling=True, fleet=True, fleet_refuse=refuse)
    if isinstance(result, RungShed) and applies_default and result.reason == "queue_bound":
        result = dataclasses.replace(result, default_bound=True)
    if isinstance(result, RungShed) and result.reason == "rate_limit":
        _logger.debug(
            "gateway rate-limit shed on deployment %r (learned ceiling %s/min)",
            deployment.deployment_id,
            result.learned_requests_per_minute,
        )
    return result


def bind_sticky_dispatch(
    sticky: StickySpillRegistry,
    entry: InflightRequest,
    deployment: ExactModelDeployment,
) -> None:
    """Refresh ordinary direct affinity placement, never scoped cache evidence."""
    if entry.route.snapshot.model_stages or entry.affinity_fingerprint is None:
        return
    if entry.route.snapshot.failover_mode != "maximize_cache_affinity":
        return
    policy = deployment.gateway.dispatch
    if policy is None or policy.sticky_spill_seconds is None:
        return
    sticky.bind(
        entry.affinity_fingerprint,
        deployment.deployment_id,
        ttl_seconds=float(policy.sticky_spill_seconds),
    )


def failed_dispatch_candidate(
    *,
    health: DeploymentHealthRegistry,
    loads: RungLoadRegistry,
    keys: tuple[DeploymentHealthKey, ...],
    entry: InflightRequest,
    failure: GatewayFailure,
    current_depth: int,
    throttle_backoff: bool = False,
) -> tuple[int | None, ThrottleDisposition | None]:
    """Choose the ladder's next candidate after one classified failure.

    Reads the cache at stake on the failed rung (the requesting organization's
    EWMA of its settled cached fraction there, zero without evidence) and
    hands it with the pool's authored ``throttle_cache_threshold`` to the
    frozen candidate policy, so a throttle is surfaced or failed over by the
    warm cache it would abandon. Without a threshold the fraction is inert.
    On a pool authoring ``throttle_redial`` a throttle instead redials the
    warm rung when the data plane has waited the backoff, advances cold once
    the redials are spent, and the disposition names which happened.

    Args:
        health: Revision-isolated circuit and throttle registry.
        loads: The worker's per-rung load registry holding the cache EWMA.
        keys: One health key per ordered route deployment.
        entry: The owning in-flight request.
        failure: The classified failure that ended the previous dispatch.
        current_depth: Route position of the failed dispatch.
        throttle_backoff: Whether the data plane waited the pool's backoff
            and asks to redial the throttled rung.

    Returns:
        ``(candidate, disposition)``: the claimed route index or ``None``
        when the ladder is exhausted, and the throttle disposition when the
        failure was a throttle on a threshold- or schedule-authoring pool
        (else ``None``).
    """
    route = entry.route
    stage = route.snapshot.stage_for_depth(current_depth)
    threshold = stage.throttle_cache_threshold
    redial = stage.throttle_redial
    deployment = route.deployments[current_depth]
    cached_fraction = loads.cached_fraction(
        rung_load_key(deployment), entry.authorization.organization_id
    )
    candidate = next_route_candidate(
        health=health,
        keys=keys,
        failure=failure,
        current_depth=current_depth,
        attempt_counts=entry.ordinary_attempt_counts,
        total_attempts=entry.total_attempts,
        refusal_failover=entry.authorization.refusal_failover,
        failover_mode=stage.failover_mode,
        throttle_cache_threshold=threshold,
        cached_fraction=cached_fraction,
        throttle_redial=redial,
        throttle_backoff=throttle_backoff,
        throttle_redial_budget=(
            entry.throttle_redial_budgets[current_depth] - entry.throttle_redials[current_depth]
        ),
        fallback_rules=route_fallback_rules(route),
        maximum_total_attempts=entry.attempt_policy.maximum_total_attempts,
        maximum_same_deployment_attempts=entry.attempt_policy.maximum_same_deployment_attempts,
        physical_route_cap=entry.attempt_policy.physical_route_cap,
        physical_attempt_counts=entry.attempt_counts,
        context_windows=route_context_windows(route),
        rung_families=route_rung_families(route, entry.denied_destination_pools),
        providers=route_providers(route),
    )
    disposition = throttle_disposition(
        failure,
        throttle_cache_threshold=threshold,
        cached_fraction=cached_fraction,
    )
    if redial is not None and failure.failure_class == GatewayFailureClass.THROTTLED:
        # With a schedule authored a throttle never surfaces mid-ladder: it
        # either redials the warm rung or advances cold past it, and an
        # exhausted ladder is a plain exhausted throttle.
        if candidate == current_depth:
            disposition = THROTTLE_BACKOFF
        elif candidate is not None:
            disposition = THROTTLE_FAILOVER_COLD
        else:
            disposition = None
    if disposition is not None:
        _logger.debug(
            "gateway throttle on deployment %r disposed %s (cached fraction %.3f, threshold %s)",
            deployment.deployment_id,
            disposition,
            cached_fraction,
            threshold,
        )
    return candidate, disposition


def keeps_cache_placement(route: GatewayRoute, deployment: ExactModelDeployment) -> bool:
    """Whether ``deployment`` is the route's cache-placed rung with a hard authored bound.

    The opt-in is the rung's own ``concurrency_bound`` with ``saturation="refuse"``:
    the operator declared the bound hard, so a placed session there is refused
    rather than spilled. A rung bounded only by the worker default, or authoring
    ``overflow``, keeps the historical sideways spill.

    Args:
        route: The admitted route.
        deployment: The rung being reserved.

    Returns:
        Whether a policy shed of the rung keeps a placed session there.
    """
    policy = deployment.gateway.dispatch
    return (
        deployment.deployment_id == route.cache_placed_deployment_id
        and policy is not None
        and policy.concurrency_bound is not None
        and policy.saturation == "refuse"
    )


def shed_keeps_pin(route: GatewayRoute, candidate: int) -> bool:
    """Whether a policy shed of ``candidate`` must force-admit it rather than spill sideways.

    True for the issuing rung of a reasoning-pinned route and for the rung the
    host's cache placement names (``cache_placed_deployment_id``) when that rung
    authors a ``concurrency_bound`` with ``saturation="refuse"``
    (``keeps_cache_placement``). A soft or default bound keeps the historical
    sideways spill for placed sessions. A reasoning
    pin's fallbacks dispatch without the request's sealed reasoning; a cache
    placement's fallbacks hold none of the conversation's prompt cache and
    recompute its whole prefix (on Experiential Cloud's twin vLLM nodes, a
    100k-token prefill per spilled turn). Both losses are reserved for a real
    failover-eligible failure on the rung (a throttle once its redial budget is
    spent, provider quota, unavailability, transport), never for a per-worker
    rate or concurrency shed the rung itself authored, which trips under
    ordinary load. The shed is disclosed as ``saturated_overflow`` exactly as a
    one-rung ladder's is, and where the rung's overflow rule refuses (always
    for a non-priority caller on a placed rung, and for a priority caller's
    rate-window shed) it answers the ``lane_saturated`` 429 so the caller
    retries onto the same warm rung.

    Args:
        route: The admitted route.
        candidate: Route position of the rung that shed.

    Returns:
        Whether the accounting keeps the candidate and admits it past the policy.
    """
    deployment = route.deployments[candidate]
    if keeps_cache_placement(route, deployment):
        return True
    return route.reasoning_pinned_deployment_id is not None and not route.requires_reasoning_strip(
        deployment
    )


def shed_keeps_rung(
    route: GatewayRoute,
    candidate: int,
    redial_depth: int | None,
    last_failure: GatewayFailure | None,
    shed_reason: RungShedReason,
) -> bool:
    """Whether a policy shed of ``candidate`` force-admits it instead of spilling sideways.

    Two cases keep the rung. A post-backoff throttle redial
    (``candidate == redial_depth``) shed by the rung's RATE WINDOW
    (``rate_limit``, the authored per-worker ``requests_per_minute`` or
    ``tokens_per_minute``): the per-minute windows are pacing, and a redial
    that already waited the pool's ``throttle_redial`` schedule has paid its
    pacing on the provider's own 429 clock, so converting it into a cold
    failover would abandon the cache the caller waited to keep for a prompt a
    fallback may never finish within its first-byte allowance. The redial
    count stays bounded by the rung's admission-time budget and the request's
    attempt cap. The rung's ``concurrency_bound`` (``queue_bound``, and the
    ``fresh_session_spill`` early threshold on it) and its ``fair_share_shed``
    are NOT bypassed by a redial: the bound is the per-worker hard ceiling that
    protects the provider connection and the other tenants on the rung, and it
    stays hard for everyone, so a redial shed by it spills sideways exactly
    like any other dispatch. The other case is the issuing rung of a
    reasoning-pinned route, or a refusing cache-placed rung, on the request's first
    dispatch (``shed_keeps_pin``), before any real failure on it, for every
    shed reason. Every other shed spills.

    Args:
        route: The admitted route.
        candidate: Route position of the rung that shed.
        redial_depth: The rung a post-backoff redial re-dials, or ``None``
            when this reservation is not a redial.
        last_failure: The classified failure that ended the previous
            dispatch, or ``None`` on the request's first reservation.
        shed_reason: Why the rung's dispatch policy refused the reservation.

    Returns:
        Whether the accounting keeps the candidate and admits it past the policy.
    """
    if candidate == redial_depth and shed_reason == "rate_limit":
        return True
    return last_failure is None and shed_keeps_pin(route, candidate)


def throttle_redial_budgets(
    loads: RungLoadRegistry,
    route: GatewayRoute,
    organization_id: str,
    *,
    sticky_deployment_id: str | None = None,
) -> tuple[int, ...]:
    """Size, per rung, how many post-backoff redials this request may spend there.

    Read once at admission so the data plane knows before the first throttle
    how long each rung is worth waiting on. Every budget is zero on a pool
    without a ``throttle_redial`` schedule (the historical failover-only
    throttle). With a schedule and no ``throttle_cache_threshold`` every rung
    gets the schedule's full ``max_attempts``: the operator asked for backoff
    on this pool. With both, the budget is decided rung by rung under three
    rules, in this order:

    1. No cold alternative: the LAST rung of the admitted route gets the full
       ``max_attempts`` regardless of cache evidence. ``route`` is the route
       as admitted, already narrowed to the rungs that are live and can serve
       this request, and a throttle advances cold only to later rungs, so a
       throttle on the last rung has nowhere to fail over. A zero budget
       there would surface the 429 at once while a bounded wait could still
       have served the request. A single-rung route is the same case.
    2. Warm sticky session: the rung the request's affinity fingerprint is
       bound to in the worker's ``StickySpillRegistry``
       (``sticky_deployment_id``) gets the full ``max_attempts``. The binding
       is direct evidence that the conversation's provider cache lives on
       that rung, the same warm standing ``reserve_rung_slot`` honors. The
       issuing rung of a reasoning continuation
       (``route.reasoning_pinned_deployment_id``) is the same case: it alone
       can replay the request's thinking, so failing over past it costs the
       turn's continuity as well as its cache, and it waits the whole
       schedule before its fallbacks are tried.
    3. Otherwise the budget scales with the cache at stake: the full
       ``max_attempts`` when the requesting organization's observed cached
       fraction on the rung meets the threshold, a proportional share
       (``floor(max_attempts * fraction / threshold)``) below it, and zero
       with no cache evidence, so a request with little to lose fails over
       sooner and one with nothing to lose fails over at once.

    Rules 1 and 2 exist because the fraction rule 3 reads is the WORKER-LOCAL
    time-decayed EWMA of the organization's settled cached fraction on the
    rung: it is zero when the organization has no live sample on this worker
    (a throttled attempt settles without usage, and a conversation trickling
    a few requests per hour across many workers leaves most of them without
    one) even when the same conversation is over ninety percent cached at the
    provider. Missing evidence must therefore never zero the budget when
    waiting is the only move (rule 1) or the obviously right one (rule 2).
    The fraction is the admission-time EWMA, at most seconds older than the
    reading a failure-time decision would take.

    Args:
        loads: The worker's per-rung load registry holding the cache EWMA.
        route: The admitted route, narrowed to the rungs that can serve this
            request, in dispatch order.
        organization_id: The requesting organization.
        sticky_deployment_id: The rung the request's affinity fingerprint
            holds a live sticky binding to, or ``None`` without one.

    Returns:
        One redial budget per route deployment, in route order.
    """
    snapshot = route.snapshot
    last_depth = len(route.deployments) - 1
    pinned_deployment_id = route.reasoning_pinned_deployment_id
    budgets: list[int] = []
    for depth, deployment in enumerate(route.deployments):
        stage = snapshot.stage_for_depth(depth)
        schedule = stage.throttle_redial
        threshold = stage.throttle_cache_threshold
        if schedule is None:
            budgets.append(0)
            continue
        if (
            threshold is None
            or threshold <= 0
            or depth == last_depth
            or deployment.deployment_id == sticky_deployment_id
            or deployment.deployment_id == pinned_deployment_id
        ):
            budgets.append(schedule.max_attempts)
            continue
        fraction = loads.cached_fraction(rung_load_key(deployment), organization_id)
        share = min(1.0, fraction / threshold)
        budgets.append(int(schedule.max_attempts * share))
    return tuple(budgets)


def record_cache_fraction(
    loads: RungLoadRegistry,
    entry: InflightRequest,
    attempt_id: str,
    terminal: GatewayEvent,
    *,
    lock: threading.Lock,
    sample_gate: Callable[[str], bool] | None,
) -> None:
    """Fold only actual provider cache evidence into the rung fairness sample once.

    Args:
        loads: Existing worker admission registry receiving the observed sample.
        entry: Request-local attempt ownership and completed-sample membership.
        attempt_id: Durable physical attempt being settled.
        terminal: Final event; estimated disconnect usage never establishes cache warmth.
        lock: Accounting lock protecting the existing membership test and mark.
        sample_gate: Optional hosted funding eligibility check, run outside the lock.
    """
    usage = terminal.usage
    if usage is None or usage.input_tokens is None or terminal.usage_estimated:
        return
    depth = entry.attempt_depths.get(attempt_id)
    if depth is None:
        return
    if sample_gate is not None:
        # Promo-funded (or otherwise excluded) attempts must not buy
        # fair-share weight; an erroring gate skips the sample rather
        # than admit one the host meant to exclude.
        try:
            if not sample_gate(attempt_id):
                return
        except Exception:  # noqa: BLE001 - the sample is telemetry, never worth failing settle.
            return
    with lock:
        if attempt_id in entry.cache_recorded_attempts:
            return
        entry.cache_recorded_attempts.add(attempt_id)
    cached = usage.cached_input_tokens
    loads.record_settle(
        rung_load_key(entry.route.deployments[depth]),
        entry.authorization.organization_id,
        cached_tokens=0 if cached is None else cached,
        input_tokens=usage.input_tokens,
    )


def record_attempt_health(
    health: DeploymentHealthRegistry,
    loads: RungLoadRegistry,
    entry: InflightRequest,
    attempt_id: str,
    *,
    opened: bool = False,
    failure: GatewayFailure | None,
    settlement: JsonObject | None = None,
) -> None:
    """Apply one settled attempt's outcome to the deployment circuits and lane ejection.

    Restore successful opens; exhausted provider windows throttle until reset.

    Args:
        health: The worker's circuit, throttle and lane-ejection registry.
        loads: The worker's per-rung load registry (slot release, learned ceiling).
        entry: The owning in-flight request.
        attempt_id: The settled attempt.
        opened: Whether the provider dispatch opened successfully.
        failure: The terminal failure, or ``None`` for a success.
        settlement: The settlement payload carrying the harvested rate-limit headers.
    """
    # Slot and health releases are idempotent across settlement, abandon, and sweep.
    loads.release_attempt(
        attempt_id,
        throttled=failure is not None and failure.failure_class == GatewayFailureClass.THROTTLED,
        usage=settled_usage(settlement),
    )
    depth = entry.attempt_depths.get(attempt_id)
    if depth is None:
        return
    deployment = entry.route.deployments[depth]
    key = deployment_health_key(entry.authorization, deployment)
    if graceful_transport_retirement(settlement, failure):
        # Retiring a connection says nothing about provider health. Release
        # a probe without clearing prior real failures or recording success.
        health.release_probe(key, attempt_id)
        return
    # A provider-stated reset is armed before any success can lift a hintless
    # window, so no request slips through between the two.
    exhausted = settlement_rate_limit(settlement).exhausted_reset_after_seconds
    if exhausted is not None:
        health.exhausted(key, exhausted)
    if opened:
        health.dispatch_opened(key, attempt_id)
    if failure is not None:
        policy = deployment.gateway.dispatch
        if failure.failure_class == GatewayFailureClass.THROTTLED and (
            policy is not None
            and (
                policy.concurrency_bound is not None
                or policy.requests_per_minute is not None
                or policy.tokens_per_minute is not None
            )
        ):
            # Clamp the learned ceiling to the observed rate; recovery creep
            # rediscovers headroom. Only admission-participating rungs reserve
            # through the registry, providing a real window and enforcing the ceiling.
            loads.record_throttle(rung_load_key(deployment))
        health.failed(key, failure, attempt_id)
    else:
        health.succeeded(key, attempt_id)


def _count(usage: JsonObject, key: str) -> int | None:
    """Accept a nonnegative integer token count and discard malformed values."""
    value = usage.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        return None
    return value


def settled_usage(settlement: JsonObject | None) -> FleetUsage:
    """Return what a settlement reports for the fleet gate (fields ``None`` when absent).

    Malformed or partial usage reports no tokens, so the gate keeps the full
    reservation counted rather than crediting back a guess.
    """
    if settlement is None:
        return FleetUsage()
    first = first_token_at_from_settlement(settlement)
    first_token_at = None if first is None else first.timestamp()
    usage = settlement.get("usage")
    if not isinstance(usage, dict):
        return FleetUsage(first_token_at=first_token_at)
    input_tokens, output_tokens = _count(usage, "input_tokens"), _count(usage, "output_tokens")
    # A dispatch that settled with usage processed tokens: an all-zero report is
    # the provider failing to count (native_settlement._credible_usage), never a
    # reason to credit the whole reservation back.
    total = None if input_tokens is None or output_tokens is None else input_tokens + output_tokens
    return FleetUsage(
        used_tokens=total if total else None,
        # An all-zero report is not a decode-rate sample either.
        output_tokens=output_tokens if total else None,
        first_token_at=first_token_at,
    )


LANE_EJECTED = "lane_ejected"
"""Dispatch reason of an attempt dialed in place of a rung this worker ejected."""


def ejection_disclosure(
    health: DeploymentHealthRegistry,
    keys: tuple[DeploymentHealthKey, ...],
    route: GatewayRoute,
    ladder: tuple[int, ...],
    candidate: int,
    disclosed: tuple[str | None, ExactModelDeployment | None],
) -> tuple[str | None, ExactModelDeployment | None]:
    """Name the ejected lane a first dial or failover was ordered past, if any.

    The claim walk orders an ejected lane last (``DeploymentHealthRegistry.order``),
    so an ejected depth ahead of ``candidate`` in ``ladder`` is the rung this
    dispatch replaced. It is disclosed as ``dispatch_reason =
    lane_ejected`` with that rung as the ``preferred_deployment``, exactly like
    a policy shed, so the ledger tells a worker's dead-lane ejection apart from
    a platform-side lane hold. A reason another rule already named (a shed,
    an overflow, a throttle backoff) wins; only an undisclosed attempt or the
    affinity pool's generic ``rung_dead`` takes the ejection's name.

    Args:
        health: The worker's circuit and lane-ejection registry.
        keys: One health key per route depth.
        route: The request's admitted route.
        ladder: The depths this walk could claim, in its preference order
            (route order, or fresh families first under a tight budget).
        candidate: The depth about to dispatch.
        disclosed: The ``(dispatch_reason, preferred_deployment)`` already chosen.

    Returns:
        The disclosure to record.
    """
    if disclosed[0] not in (None, "rung_dead"):
        return disclosed
    ahead = (
        ladder[: ladder.index(candidate)]
        if candidate in ladder
        else tuple(depth for depth in ladder if depth < candidate)
    )
    for depth in ahead:
        if health.lane_ejected(keys[depth]):
            return LANE_EJECTED, route.deployments[depth]
    return disclosed
