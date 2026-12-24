"""Tests for deployment health circuit classification of provider failures."""

from __future__ import annotations

import pytest

from exp.runtime.gateway.contracts import GatewayFailure, GatewayFailureClass, GatewayHeaderTimeout
from exp.runtime.gateway.failover_pass import no_failure_claim, sideways_claim
from exp.runtime.gateway.health import (
    PLAN_WINDOW_MAXIMUM_SECONDS,
    DeploymentHealthKey,
    DeploymentHealthRegistry,
    claim_route_from,
    health_failure_cause,
)
from exp.runtime.gateway.lane_ejection import LaneEjectionPolicy

_KEY: DeploymentHealthKey = ("catalog", "deployment", "connection")


def _failure(failure_class: GatewayFailureClass) -> GatewayFailure:
    """Build one sanitized failure of the given class for circuit accounting.

    Args:
        failure_class: Failure class applied to the health registry.

    Returns:
        A minimal sanitized failure carrying only the class under test.
    """
    return GatewayFailure(failure_class=failure_class, safe_message="scripted failure")


@pytest.mark.parametrize("failure_class", list(GatewayFailureClass))
@pytest.mark.parametrize("customer_owned", [False, True])
def test_shared_failure_categories_preserve_every_circuit_policy(
    failure_class: GatewayFailureClass, customer_owned: bool
) -> None:
    """Every failure keeps its threshold, cooldown and refusal accounting semantics."""
    operational = {
        GatewayFailureClass.TRANSPORT,
        GatewayFailureClass.TIMEOUT,
        GatewayFailureClass.MALFORMED_RESPONSE,
        GatewayFailureClass.PROVIDER_INTERNAL,
    }
    hard = {
        GatewayFailureClass.PROVIDER_AUTHENTICATION,
        GatewayFailureClass.PROVIDER_NOT_FOUND,
        GatewayFailureClass.PROVIDER_QUOTA,
    }
    expected = (
        "transport"
        if failure_class in operational
        else "credential"
        if failure_class in hard
        else "throttle"
        if failure_class == GatewayFailureClass.THROTTLED
        else None
    )
    assert health_failure_cause(failure_class) == expected
    now = [100.0]
    registry = DeploymentHealthRegistry(
        failure_threshold=2, open_seconds=30, throttle_seconds=20, clock=lambda: now[0]
    )
    failure = _failure(failure_class).model_copy(update={"customer_owned": customer_owned})
    registry.failed(_KEY, failure)
    assert registry.suppressed(_KEY) is (expected in ("credential", "throttle"))
    registry.failed(_KEY, failure)
    assert registry.suppressed(_KEY) is (expected is not None)
    state = registry._states[_KEY]  # noqa: SLF001 - preserve refusal-only bookkeeping too.
    assert state.refusal_count == (2 if failure_class == GatewayFailureClass.REFUSAL else 0)
    now[0] += 21
    assert registry.suppressed(_KEY) is (expected in ("credential", "transport"))
    now[0] += 10
    assert registry.claim(_KEY)


def test_caller_invalid_request_bursts_never_open_the_circuit() -> None:
    """A storm of caller-fault rejections keeps the deployment fully admissible."""
    registry = DeploymentHealthRegistry(failure_threshold=2, clock=lambda: 100.0)

    for _ in range(50):
        registry.failed(_KEY, _failure(GatewayFailureClass.INVALID_REQUEST))

    assert registry.claim(_KEY)


def test_unsupported_capability_rejections_never_open_the_circuit() -> None:
    """Preflight capability rejections are caller-corrected and never suppress routes."""
    registry = DeploymentHealthRegistry(failure_threshold=2, clock=lambda: 100.0)

    for _ in range(50):
        registry.failed(_KEY, _failure(GatewayFailureClass.UNSUPPORTED_CAPABILITY))

    assert registry.claim(_KEY)


def test_empty_completions_never_open_the_circuit_but_release_probe_state() -> None:
    """An empty completion is the model's answer to the content, not rung deadness.

    2026-09-15: one Claude Code session re-sent the same prompt every minute
    and OpenAI answered each with a 4-token empty message; as a
    ``provider_internal`` those failures would have opened the luna rung's
    circuit on that worker for every other caller. The class never counts
    toward the threshold and never resets genuine progress, while a probe
    that answered empty is still consumed like any other outcome.
    """
    registry = DeploymentHealthRegistry(failure_threshold=2, clock=lambda: 100.0)

    for _ in range(50):
        registry.failed(_KEY, _failure(GatewayFailureClass.EMPTY_COMPLETION))
    assert registry.claim(_KEY)

    registry.failed(_KEY, _failure(GatewayFailureClass.TRANSPORT))
    registry.failed(_KEY, _failure(GatewayFailureClass.EMPTY_COMPLETION))
    assert registry.claim(_KEY)
    registry.failed(_KEY, _failure(GatewayFailureClass.TRANSPORT))
    assert not registry.claim(_KEY)

    state = registry._states[_KEY]  # noqa: SLF001 - probe bookkeeping is the assertion.
    state.half_open_probe = True
    registry.failed(_KEY, _failure(GatewayFailureClass.EMPTY_COMPLETION))
    assert not state.half_open_probe


def test_caller_invalid_requests_do_not_reset_operational_failure_progress() -> None:
    """Interleaved caller faults neither add to nor clear genuine failure counts."""
    registry = DeploymentHealthRegistry(failure_threshold=2, clock=lambda: 100.0)

    registry.failed(_KEY, _failure(GatewayFailureClass.TRANSPORT))
    registry.failed(_KEY, _failure(GatewayFailureClass.INVALID_REQUEST))
    assert registry.claim(_KEY)
    registry.failed(_KEY, _failure(GatewayFailureClass.TRANSPORT))

    assert not registry.claim(_KEY)


def test_operational_failures_still_open_the_circuit() -> None:
    """Genuine provider health failures keep opening the circuit at the threshold."""
    for failure_class in (
        GatewayFailureClass.TRANSPORT,
        GatewayFailureClass.TIMEOUT,
        GatewayFailureClass.MALFORMED_RESPONSE,
        GatewayFailureClass.PROVIDER_INTERNAL,
    ):
        registry = DeploymentHealthRegistry(failure_threshold=2, clock=lambda: 100.0)

        registry.failed(_KEY, _failure(failure_class))
        registry.failed(_KEY, _failure(failure_class))

        assert not registry.claim(_KEY)


def test_provider_quota_opens_the_circuit_immediately_like_other_hard_deadness() -> None:
    """An unfunded provider account (402) suppresses the rung after ONE failure.

    Without this, the billing-dead deployment stays first-in-line and burns one
    wasted attempt per request before every failover; with it, the circuit opens
    at once and the half-open probe rediscovers the rung when the operator
    funds or enables the account.
    """
    registry = DeploymentHealthRegistry(failure_threshold=2, clock=lambda: 100.0)

    registry.failed(_KEY, _failure(GatewayFailureClass.PROVIDER_QUOTA))

    assert not registry.claim(_KEY)


def test_throttle_storms_still_suppress_the_deployment() -> None:
    """Provider throttling keeps its authoritative suppression window."""
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: 100.0)

    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))

    assert not registry.claim(_KEY)


def test_forced_claim_admits_every_request_through_an_open_circuit() -> None:
    """Forced claims stay available for concurrent traffic once probes are taken."""
    registry = DeploymentHealthRegistry(failure_threshold=1, clock=lambda: 100.0)

    registry.failed(_KEY, _failure(GatewayFailureClass.TRANSPORT))
    assert not registry.claim(_KEY)
    assert registry.claim_last_resort(_KEY)
    assert not registry.claim_last_resort(_KEY)

    assert registry.claim_forced(_KEY)
    assert registry.claim_forced(_KEY)


def test_forced_claim_still_respects_the_throttle_window() -> None:
    """A provider-requested backoff window refuses even forced dispatch."""
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])

    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))

    assert not registry.claim_forced(_KEY)
    now[0] += 31
    assert registry.claim_forced(_KEY)


@pytest.mark.parametrize(
    ("retry_after", "expected_window"),
    [(2, 5.0), (7_200, 7_200.0), (999_999, 21_600.0)],
)
def test_retry_after_sizes_the_throttle_window_clamped(
    retry_after: int, expected_window: float
) -> None:
    """A provider-stated wait sizes the window inside the [5s, 6h] clamp.

    A short or degenerate wait floors at five seconds, an in-range wait (an
    hourly quota reset) suppresses for exactly what the provider asked, and an
    absurd wait ceilings at six hours; a throttle carrying no wait keeps the
    fixed default window.
    """
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    registry.failed(
        _KEY,
        GatewayFailure(
            failure_class=GatewayFailureClass.THROTTLED,
            safe_message="scripted throttle",
            retry_after_seconds=retry_after,
        ),
    )
    now[0] = 100.0 + expected_window - 0.5
    assert not registry.claim(_KEY)
    now[0] = 100.0 + expected_window + 0.5
    assert registry.claim(_KEY)


def test_throttle_without_retry_after_keeps_the_default_window() -> None:
    """An absent wait falls back to the registry's fixed throttle window."""
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    now[0] = 129.0
    assert not registry.claim(_KEY)
    now[0] = 131.0
    assert registry.claim(_KEY)


def test_a_lone_lane_dispatches_the_next_request_after_one_hintless_429() -> None:
    """A single-lane route probes a hintless window instead of refusing every caller.

    One 429 with no Retry-After used to refuse the whole model on the worker for
    the default window while the provider kept serving. The next first dial now
    takes a paced probe; concurrent ones within the interval still refuse, so a
    real throttle is not stampeded, and the probe's own success lifts the window.
    """
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))

    assert claim_route_from(registry, (_KEY,), 0) is None
    assert claim_route_from(registry, (_KEY,), 0, throttle_probe=True) == 0
    registry.bind_throttle_probe(_KEY, "probe-one")
    # Paced: a concurrent request inside the interval is still refused.
    assert claim_route_from(registry, (_KEY,), 0, throttle_probe=True) is None
    assert registry.throttled_remaining_seconds((_KEY,)) is not None

    # The provider served the probe: the hintless window lifts at once.
    registry.succeeded(_KEY, "probe-one")
    assert registry.claim(_KEY)
    assert registry.throttled_remaining_seconds((_KEY,)) is None


def test_only_the_probe_attempt_lifts_the_window() -> None:
    """An older request finishing lifts nothing; the reserved probe's success does."""
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))

    assert registry.claim_throttle_probe(_KEY)
    # Dispatched before the 429, settling now: not evidence about the probe.
    registry.succeeded(_KEY, "older-request")
    registry.dispatch_opened(_KEY, "older-request")
    assert not registry.claim(_KEY)
    # An unrelated release between claim and reservation cannot drop the probe.
    registry.release_probe(_KEY, "other-request")
    registry.bind_throttle_probe(_KEY, "probe-one")
    registry.dispatch_opened(_KEY, "probe-one")
    assert registry.claim(_KEY)


def test_a_probe_bound_outside_a_window_is_not_a_probe() -> None:
    """A reservation made while no hintless window runs records nothing."""
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    registry.bind_throttle_probe(_KEY, "plain-request")
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    registry.succeeded(_KEY, "plain-request")
    assert not registry.claim(_KEY)


def test_a_reset_reported_beside_a_probe_success_keeps_suppression() -> None:
    """A plan reset the probe's own response reports outranks the probe's success."""
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    assert registry.claim_throttle_probe(_KEY)
    registry.bind_throttle_probe(_KEY, "probe-one")
    registry.exhausted(_KEY, 600.0)
    registry.succeeded(_KEY, "probe-one")
    assert not registry.claim(_KEY)
    assert not registry.claim_throttle_probe(_KEY)


def test_a_probe_that_is_throttled_again_keeps_the_window_and_the_pace() -> None:
    """A probe answered with another 429 re-arms the window; no instant re-probe."""
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    assert registry.claim_throttle_probe(_KEY)
    registry.bind_throttle_probe(_KEY, "probe-one")
    now[0] += 0.5
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED), "probe-one")
    assert not registry.claim(_KEY)
    assert not registry.claim_throttle_probe(_KEY)
    now[0] += 0.5
    assert registry.claim_throttle_probe(_KEY)


def test_a_newer_429_outranks_a_probe_dispatched_before_it() -> None:
    """A 429 from another request after the probe left keeps the window."""
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    assert registry.claim_throttle_probe(_KEY)
    registry.bind_throttle_probe(_KEY, "probe-one")
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED), "other-request")
    registry.succeeded(_KEY, "probe-one")
    assert not registry.claim(_KEY)


def test_probe_pacing_is_shared_by_revisions_of_one_lane() -> None:
    """Two catalog revisions of one physical lane share one probe pace."""
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: 100.0)
    old: DeploymentHealthKey = ("revision-one", "deployment", "connection")
    new: DeploymentHealthKey = ("revision-two", "deployment", "connection")
    for key in (old, new):
        registry.failed(key, _failure(GatewayFailureClass.THROTTLED))
    assert registry.claim_throttle_probe(old)
    assert not registry.claim_throttle_probe(new)


def test_a_success_without_a_probe_leaves_the_throttle_window() -> None:
    """Only a probed window lifts on success, so unprobed suppression is unchanged."""
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: 100.0)
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    registry.succeeded(_KEY)
    assert not registry.claim(_KEY)
    assert not registry.claim_forced(_KEY)


@pytest.mark.parametrize("retry_after", [2, 60])
def test_a_provider_stated_retry_after_is_never_probed(retry_after: int) -> None:
    """A wait the provider stated keeps the typed refusal for its whole window."""
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    registry.failed(
        _KEY,
        GatewayFailure(
            failure_class=GatewayFailureClass.THROTTLED,
            safe_message="scripted throttle",
            retry_after_seconds=retry_after,
        ),
    )
    window = max(float(retry_after), 5.0)
    now[0] = 100.0 + window - 0.5
    assert claim_route_from(registry, (_KEY,), 0, throttle_probe=True) is None
    remaining = registry.throttled_remaining_seconds((_KEY,))
    assert remaining is not None and remaining > 0
    now[0] = 100.0 + window + 0.5
    assert claim_route_from(registry, (_KEY,), 0, throttle_probe=True) == 0


def test_a_plan_reset_window_is_never_probed() -> None:
    """A usage window the provider reported exhausted stays suppressed until reset."""
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    registry.exhausted(_KEY, 3_600.0)
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    assert not registry.claim_throttle_probe(_KEY)


def test_a_multi_lane_route_still_skips_the_throttled_rung() -> None:
    """A hintless 429 on one rung still moves traffic to its unthrottled sibling."""
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    throttled: DeploymentHealthKey = ("catalog", "deployment-a", "connection")
    sibling: DeploymentHealthKey = ("catalog", "deployment-b", "connection")
    keys = (throttled, sibling)
    registry.failed(throttled, _failure(GatewayFailureClass.THROTTLED))

    for _ in range(5):
        assert claim_route_from(registry, keys, 0, throttle_probe=True) == 1
        now[0] += 1.0
    # No probe was spent on the throttled rung, so its window still stands.
    registry.succeeded(throttled, "sibling-era-request")
    assert not registry.claim(throttled)


def test_suppressed_is_a_read_only_probe() -> None:
    """``suppressed`` reports throttle and circuit windows without claiming.

    Unlike ``claim`` it must not consume the half-open probe: a sticky-affinity
    lookup that peeked would otherwise steal the one probe real dispatch needs.
    """
    now = [100.0]
    registry = DeploymentHealthRegistry(
        failure_threshold=1, open_seconds=30.0, throttle_seconds=30.0, clock=lambda: now[0]
    )
    assert not registry.suppressed(_KEY)
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    assert registry.suppressed(_KEY)
    now[0] = 131.0
    assert not registry.suppressed(_KEY)
    registry.failed(_KEY, _failure(GatewayFailureClass.TRANSPORT))
    assert registry.suppressed(_KEY)
    for _ in range(3):
        assert registry.suppressed(_KEY)
    now[0] = 162.0
    assert not registry.suppressed(_KEY)
    # The half-open probe is still available to the first real claim.
    assert registry.claim(_KEY)


def test_throttled_remaining_seconds_names_a_fully_throttled_route() -> None:
    """Report the remaining wait for a fully throttled route.

    The longest remaining window is reported only when EVERY key is inside
    a throttle window; any dispatchable deployment (or an empty route) yields
    None so the caller-facing throttled class is never invented.
    """
    now = [100.0]
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: now[0])
    first: DeploymentHealthKey = ("catalog", "deployment-one", "connection")
    second: DeploymentHealthKey = ("catalog", "deployment-two", "connection")

    assert registry.throttled_remaining_seconds(()) is None
    assert registry.throttled_remaining_seconds((first,)) is None

    registry.failed(first, _failure(GatewayFailureClass.THROTTLED))
    now[0] += 10.0
    registry.failed(second, _failure(GatewayFailureClass.THROTTLED))
    remaining = registry.throttled_remaining_seconds((first, second))
    assert remaining == 30.0

    # One key outside its window makes the route dispatchable again.
    now[0] += 21.0
    assert registry.throttled_remaining_seconds((first, second)) is None
    # Judged over the depths a reservation could claim: a selected first dial
    # (depth 0 only) on a throttled rung is throttled whatever its fallbacks are.
    assert registry.throttled_remaining_seconds((second, first), (0,)) == 9.0
    assert registry.throttled_remaining_seconds((first, second), ()) is None


def test_circuit_failure_names_the_account_failure_holding_the_circuit_open() -> None:
    """An account-opened circuit reports its sanitized failure while it refuses a claim.

    Reported inside the cooldown and while the half-open probe is in flight,
    reduced to class, message and ownership (no other request's provider
    detail), and gone once a claim would succeed or the rung succeeds.
    """
    now = [100.0]
    registry = DeploymentHealthRegistry(open_seconds=30.0, clock=lambda: now[0])
    quota = GatewayFailure(
        failure_class=GatewayFailureClass.PROVIDER_QUOTA,
        safe_message="provider account quota or billing is exhausted",
        provider_detail="Insufficient balance for request abc",
        failover_eligible=True,
    )
    assert registry.circuit_failure((_KEY,), (0,)) is None

    registry.failed(_KEY, quota)
    assert registry.circuit_failure((_KEY,), (0,)) == GatewayFailure(
        failure_class=GatewayFailureClass.PROVIDER_QUOTA,
        safe_message="provider account quota or billing is exhausted",
    )
    assert registry.circuit_failure((_KEY,), ()) is None

    now[0] += 31.0
    assert registry.claim(_KEY)  # The half-open probe.
    assert registry.circuit_failure((_KEY,), (0,)) is not None
    registry.release_probe(_KEY)
    assert registry.circuit_failure((_KEY,), (0,)) is None

    registry.failed(_KEY, quota)
    registry.succeeded(_KEY)
    assert registry.circuit_failure((_KEY,), (0,)) is None


def test_circuit_failure_requires_every_depth_held_open_by_an_account_failure() -> None:
    """A claimable depth, or one held open by operational failures, reports nothing."""
    registry = DeploymentHealthRegistry(failure_threshold=2, clock=lambda: 100.0)
    first: DeploymentHealthKey = ("catalog", "deployment-one", "connection")
    second: DeploymentHealthKey = ("catalog", "deployment-two", "connection")
    registry.failed(first, _failure(GatewayFailureClass.PROVIDER_AUTHENTICATION))

    assert registry.circuit_failure((first, second), (0, 1)) is None
    assert registry.circuit_failure((first, second), (0,)) is not None

    registry.failed(second, _failure(GatewayFailureClass.TRANSPORT))
    registry.failed(second, _failure(GatewayFailureClass.TRANSPORT))
    assert not registry.claim(second)
    assert registry.circuit_failure((first, second), (0, 1)) is None

    # Operational failures that reopen an account-opened circuit replace its cause.
    registry.failed(first, _failure(GatewayFailureClass.TRANSPORT))
    assert registry.circuit_failure((first, second), (0,)) is None


def test_a_newer_throttle_window_outranks_the_account_failure_only_while_it_runs() -> None:
    """The newest observation names the refusal; an expired throttle hands it back.

    A throttle (a 429 or a plan window at 100 percent) settled after the
    account failure is the current cause while its window runs. Once it ends
    with the account-opened circuit still refusing claims, the account failure
    is the cause again.
    """
    now = [100.0]
    registry = DeploymentHealthRegistry(open_seconds=60.0, clock=lambda: now[0])
    registry.failed(_KEY, _failure(GatewayFailureClass.PROVIDER_QUOTA))
    assert registry.circuit_failure((_KEY,), (0,)) is not None
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    assert registry.circuit_failure((_KEY,), (0,)) is None
    assert registry.throttled_remaining_seconds((_KEY,), (0,)) is not None
    now[0] += 31.0  # The default 30 s throttle window ends; the 60 s circuit does not.
    assert registry.throttled_remaining_seconds((_KEY,), (0,)) is None
    assert registry.circuit_failure((_KEY,), (0,)) is not None

    registry.exhausted(_KEY, 120.0)
    assert registry.circuit_failure((_KEY,), (0,)) is None
    # An account failure observed after the window is newer again, and a short
    # throttle after it outranks it only for its own window, not the older one.
    registry.failed(_KEY, _failure(GatewayFailureClass.PROVIDER_AUTHENTICATION))
    assert registry.circuit_failure((_KEY,), (0,)) is not None
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    assert registry.circuit_failure((_KEY,), (0,)) is None
    now[0] += 31.0  # The short window ends inside the older 120 s plan window.
    assert registry.throttled_remaining_seconds((_KEY,), (0,)) is not None
    assert registry.circuit_failure((_KEY,), (0,)) is not None


def test_a_tenant_origin_account_failure_is_never_named() -> None:
    """A customer-addressed origin's failure stays opaque: the circuit opens, no cause is kept."""
    registry = DeploymentHealthRegistry(clock=lambda: 100.0)
    registry.failed(
        _KEY,
        GatewayFailure(
            failure_class=GatewayFailureClass.PROVIDER_AUTHENTICATION,
            safe_message="provider rejected its credential",
            tenant_origin=True,
        ),
    )
    assert not registry.claim(_KEY)
    assert registry.circuit_failure((_KEY,), (0,)) is None


def test_throttle_redial_claim_passes_the_window_but_not_an_open_circuit() -> None:
    """A post-backoff redial re-enters the throttled rung; a dead rung still refuses it."""
    now = [100.0]
    registry = DeploymentHealthRegistry(
        failure_threshold=1, throttle_seconds=30.0, clock=lambda: now[0]
    )

    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    # Every other claim honors the window the provider asked for...
    assert not registry.claim(_KEY)
    assert not registry.claim_last_resort(_KEY)
    assert not registry.claim_forced(_KEY)
    # ...while the request that waited the backoff is the one probing back.
    assert registry.claim_throttle_redial(_KEY)

    # Operational deadness marked meanwhile opens the circuit: no redial.
    registry.failed(_KEY, _failure(GatewayFailureClass.TRANSPORT))
    assert not registry.claim_throttle_redial(_KEY)


def test_exhausted_plan_window_suppresses_the_rung_for_the_stated_reset() -> None:
    """A reported 100 percent window throttles the deployment until the provider's reset."""
    now = [1_000.0]
    registry = DeploymentHealthRegistry(clock=lambda: now[0])
    key = ("catalog", "plan-a", "connection")

    registry.exhausted(key, 3_600)

    assert registry.suppressed(key)
    assert not registry.claim(key)
    assert not registry.claim_forced(key)
    now[0] += 3_601
    assert not registry.suppressed(key)
    assert registry.claim(key)


def test_exhaustion_windows_are_clamped_and_never_shortened() -> None:
    """A weekly reset holds all week; garbage is clamped; a shorter report never shortens."""
    now = [0.0]
    registry = DeploymentHealthRegistry(clock=lambda: now[0])
    key = ("catalog", "plan-a", "connection")

    week = 7 * 24 * 3_600
    registry.exhausted(key, week)
    now[0] = 6 * 3_600 + 1
    assert registry.suppressed(key), "a weekly window outlives the generic Retry-After cap"
    now[0] = week - 1
    assert registry.suppressed(key)
    now[0] = week + 1
    assert not registry.suppressed(key)

    registry.exhausted(key, 365 * 24 * 3_600)
    now[0] += PLAN_WINDOW_MAXIMUM_SECONDS + 1
    assert not registry.suppressed(key), "an absurd reset is clamped to the plan ceiling"

    registry.exhausted(key, 1_000)
    registry.exhausted(key, 1)
    now[0] += 900
    assert registry.suppressed(key)


def test_an_ejected_lane_is_ordered_last_across_revisions_and_claimed_last() -> None:
    """Ejection keys on the physical lane, so another catalog revision sees it too."""
    clock = [0.0]
    health = DeploymentHealthRegistry(
        failure_threshold=100,
        lane_ejection=LaneEjectionPolicy(),
        clock=lambda: clock[0],
    )
    dead = ("revision-one", "deployment-dead", "connection-dead")
    live = ("revision-one", "deployment-live", "connection-live")
    for _ in range(3):
        health.failed(dead, _failure(GatewayFailureClass.TRANSPORT))
    keys = (dead, live)
    assert health.order(keys, [0, 1]) == [1, 0]
    assert claim_route_from(health, keys, 0) == 1
    # A single-rung route still dials the ejected lane.
    assert claim_route_from(health, (dead,), 0) == 0
    other_revision = ("revision-two", "deployment-dead", "connection-dead")
    assert health.lane_ejected(other_revision)
    # Half-open after the cooldown: the first claim probes, the rest wait.
    clock[0] = 31.0
    assert health.order(keys, [0, 1]) == [0, 1]
    assert claim_route_from(health, keys, 0) == 0
    assert health.order(keys, [0, 1]) == [1, 0]
    health.succeeded(dead)
    assert health.order(keys, [0, 1]) == [0, 1]


def test_a_hung_lane_is_ejected_on_header_timeouts_and_a_byok_variant_is_not() -> None:
    """Two header timeouts in ten minutes order the lane last; its BYOK variant keeps its order."""
    clock = [0.0]
    health = DeploymentHealthRegistry(
        failure_threshold=100,
        lane_ejection=LaneEjectionPolicy(),
        clock=lambda: clock[0],
    )
    hung = ("revision-one", "mp-hung", "connection-house")
    variant = ("revision-one", "mp-hung-c-connection-one", "connection-byok")
    live = ("revision-one", "mp-live", "connection-house")
    timeout = GatewayFailure(
        failure_class=GatewayFailureClass.TIMEOUT,
        safe_message="provider did not send response headers in time",
        header_timeout=GatewayHeaderTimeout.ALLOWANCE,
    )
    health.failed(hung, timeout)
    clock[0] = 300.0
    assert health.order((hung, live), [0, 1]) == [0, 1]
    health.failed(hung, timeout)
    assert health.order((hung, live), [0, 1]) == [1, 0]
    assert not health.lane_ejected(variant)


def test_a_sideways_spill_keeps_the_probe_permission() -> None:
    """A probed rung shed before reservation spills to another lane's own probe."""
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: 100.0)
    first: DeploymentHealthKey = ("catalog", "deployment-a", "connection-a")
    second: DeploymentHealthKey = ("catalog", "deployment-b", "connection-b")
    keys = (first, second)
    for key in keys:
        registry.failed(key, _failure(GatewayFailureClass.THROTTLED))
    assert no_failure_claim(registry, keys, (0, 1), selected_first=False, start=0) == 0
    registry.release_probe(first)
    assert sideways_claim(None, registry, keys, (0, 1), 0) is None
    assert sideways_claim(None, registry, keys, (0, 1), 0, throttle_probe=True) == 1


def test_a_throttle_redial_reservation_is_not_bound_as_a_probe() -> None:
    """Only a dial with no failure of its own binds; a redial keeps prior behavior."""
    registry = DeploymentHealthRegistry(throttle_seconds=30.0, clock=lambda: 100.0)
    registry.failed(_KEY, _failure(GatewayFailureClass.THROTTLED))
    registry.bind_throttle_probe(_KEY, "redial", probe=False)
    registry.succeeded(_KEY, "redial")
    assert not registry.claim(_KEY)


def test_healthy_traffic_across_catalog_publishes_retains_no_state() -> None:
    """Keys that only ever succeed leave nothing behind, however many catalogs publish."""
    registry = DeploymentHealthRegistry(clock=lambda: 100.0)
    for index in range(1_000):
        key: DeploymentHealthKey = (f"catalog-{index}", "deployment", "connection")
        assert registry.claim(key)
        registry.dispatch_opened(key, f"attempt-{index}")
        registry.succeeded(key, f"attempt-{index}")
    assert len(registry._states) == 0  # noqa: SLF001 - assert the registry stays bounded.


def test_recovered_key_is_pruned_and_a_throttled_key_is_kept() -> None:
    """A success drops a key with no remaining suppression; a live throttle window stays."""
    registry = DeploymentHealthRegistry(failure_threshold=2, clock=lambda: 100.0)
    recovered: DeploymentHealthKey = ("catalog", "recovered", "connection")
    throttled: DeploymentHealthKey = ("catalog", "throttled", "connection")
    registry.failed(recovered, _failure(GatewayFailureClass.TRANSPORT))
    assert recovered in registry._states  # noqa: SLF001 - negative state is recorded.
    registry.succeeded(recovered)
    assert recovered not in registry._states  # noqa: SLF001 - recovered state is pruned.
    assert registry.claim(recovered)
    registry.failed(throttled, _failure(GatewayFailureClass.THROTTLED))
    registry.succeeded(throttled)
    assert throttled in registry._states  # noqa: SLF001 - the live window is kept.
    assert registry.suppressed(throttled)
