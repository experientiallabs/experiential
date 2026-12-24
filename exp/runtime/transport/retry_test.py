"""Tests for bounded same-endpoint retry classification, cancellation and billing evidence."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import httpx
import pytest

from exp.runtime.transport import requests
from exp.runtime.transport.contracts import (
    ProviderDeadlineExceeded,
    ProviderTransportError,
    RequestDeadline,
    parse_retry_after,
)
from exp.runtime.transport.httpx_transport import HttpxAsyncJsonTransport
from exp.runtime.transport.retry import (
    RetryPolicy,
    classify_retry,
    classify_unrepeatable_retry,
    is_known_unbilled_failure,
    run_with_retry,
    run_with_retry_async,
)

_IMMEDIATE_RETRY = RetryPolicy(maximum_attempts=2, initial_delay_seconds=0, maximum_delay_seconds=0)


@pytest.mark.parametrize(
    ("exception", "retryable"),
    [
        (ProviderTransportError("unavailable", status_code=503), True),
        (ProviderTransportError("bad request", status_code=400), False),
        (ProviderTransportError("network"), True),
        (TimeoutError("slow"), True),
        (ValueError("invalid request"), False),
    ],
)
def test_retry_classification_is_transport_specific(exception: Exception, retryable: bool) -> None:
    """Only transport-shaped errors retry, with no semantic failover branch."""
    assert classify_retry(exception).retryable is retryable


@pytest.mark.parametrize(
    ("exception", "retryable"),
    [
        (ProviderTransportError("unavailable", status_code=503), False),
        (ProviderTransportError("rate limited", status_code=429), False),
        (ProviderTransportError("certified refusal", status_code=429, known_unbilled=True), True),
        (
            ProviderTransportError(
                "lost keyed result", status_code=409, error_code="idempotency_replay_unavailable"
            ),
            False,
        ),
        (ProviderTransportError("bad request", status_code=400), False),
        (ProviderTransportError("network"), False),
        (TimeoutError("slow"), False),
        (ConnectionResetError("reset"), False),
        (ValueError("invalid request"), False),
    ],
)
def test_an_unrepeatable_wire_never_resends_an_unknown_outcome(
    exception: Exception, retryable: bool
) -> None:
    """Without deduplication, an HTTP error alone cannot establish a safe resend."""
    assert classify_unrepeatable_retry(exception).retryable is retryable


def test_retry_runs_a_bounded_same_operation() -> None:
    """A retry returns the later success and records deterministic delay behavior."""
    attempts = 0
    delays: list[float] = []

    def operation() -> str:
        """Fail once with a retryable status, then succeed."""
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ProviderTransportError("busy", status_code=429)
        return "ok"

    assert (
        run_with_retry(
            operation,
            policy=RetryPolicy(maximum_attempts=2, initial_delay_seconds=0.5),
            sleep=delays.append,
            random_sample=lambda: 1.0,
        )
        == "ok"
    )
    assert attempts == 2
    assert delays == [0.5]


def test_ordinary_backoff_waits_a_full_jitter_share_of_a_capped_exponential_window() -> None:
    """Without a server minimum each wait is a uniform share of ``min(cap, base * 2**n)``."""
    delays: list[float] = []
    samples = iter([0.5, 0.25, 1.0, 0.0])

    def operation() -> str:
        """Fail with ordinary overload every time."""
        raise ProviderTransportError("busy", status_code=503)

    with pytest.raises(ProviderTransportError):
        run_with_retry(
            operation,
            policy=RetryPolicy(
                maximum_attempts=5, initial_delay_seconds=0.5, maximum_delay_seconds=1.5
            ),
            sleep=delays.append,
            random_sample=lambda: next(samples),
        )
    # Windows 0.5, 1.0, 1.5 (capped), 1.5 (capped); a zero-length wait is not slept.
    assert delays == [0.25, 0.25, 1.5]


@pytest.mark.parametrize("status", [429, 503])
def test_retry_after_on_overload_is_a_minimum_even_with_a_zero_jitter_sample(status: int) -> None:
    """A Retry-After on 429 or 503 is never undercut by full jitter."""
    delays: list[float] = []
    attempts = 0

    def operation() -> str:
        """Overload once with a server minimum, then succeed."""
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ProviderTransportError("busy", status_code=status, retry_after_seconds=1.25)
        return "ok"

    assert (
        run_with_retry(
            operation, policy=RetryPolicy(), sleep=delays.append, random_sample=lambda: 0.0
        )
        == "ok"
    )
    assert delays == [1.25]


@pytest.mark.parametrize("hint", [3.0, 10_000.0, parse_retry_after("9" * 1_000)])
def test_server_minimum_above_policy_ceiling_never_retries_early(hint: float) -> None:
    """An unserviceable Retry-After propagates the original failure without sleeping or retrying."""
    failure = ProviderTransportError("busy", status_code=429, retry_after_seconds=hint)
    attempts = 0
    delays: list[float] = []

    def operation() -> str:
        """Count attempts and retain original exception identity."""
        nonlocal attempts
        attempts += 1
        raise failure

    with pytest.raises(ProviderTransportError) as caught:
        run_with_retry(operation, policy=RetryPolicy(), sleep=delays.append)
    assert caught.value is failure
    assert attempts == 1
    assert delays == []
    assert not is_known_unbilled_failure(caught.value)


def test_retry_after_jitter_never_precedes_server_minimum() -> None:
    """Jitter spreads retries only inside remaining explicit policy headroom."""
    attempts = 0
    delays: list[float] = []

    def operation() -> str:
        """Simulate an ordinary, potentially billed provider throttle."""
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise ProviderTransportError("busy", status_code=429, retry_after_seconds=1)
        return "ok"

    assert (
        run_with_retry(
            operation, policy=RetryPolicy(), sleep=delays.append, random_sample=lambda: 0.5
        )
        == "ok"
    )
    assert attempts == 3
    assert delays == [1.5, 1.5]


@dataclass
class _RetryClock:
    """Deterministic wall-time substitute for retry and deadline tests.

    Attributes:
        now: Monotonic test time.
        sleeps: Requested delays without real elapsed wall time.
    """

    now: float = 10.0
    sleeps: list[float] = field(default_factory=list)

    async def sleep(self, seconds: float) -> None:
        """Advance the injected clock without waiting on wall time."""
        self.sleeps.append(seconds)
        self.now += seconds


def test_real_http_retry_after_waits_long_enough_to_admit() -> None:
    """A one-second refusal succeeds after its server wait instead of exhausting at 0.75s."""
    clock = _RetryClock()
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        """Admit only after one virtual second has passed."""
        del request
        nonlocal attempts
        attempts += 1
        if clock.now < 11:
            return httpx.Response(429, json={}, headers={"Retry-After": "1"})
        return httpx.Response(200, json={"ok": True})

    async def scenario() -> None:
        """Exercise the production HTTPX decoder and retry loop with no network."""
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            transport = HttpxAsyncJsonTransport(client)

            async def operation(timeout: float) -> dict[str, bool]:
                """Turn the production response metadata into its typed retry error."""
                response = await transport.post(
                    "https://provider.test/v1", headers={}, payload={}, timeout_seconds=timeout
                )
                requests._successful_body(response)
                return {"ok": True}

            assert await run_with_retry_async(
                operation,
                policy=RetryPolicy(),
                deadline=RequestDeadline.after(10, now_monotonic=clock.now),
                sleep=clock.sleep,
                now_monotonic=lambda: clock.now,
                random_sample=lambda: 0.5,
            ) == {"ok": True}

    asyncio.run(scenario())
    assert attempts == 2
    assert clock.sleeps == [1.5]


def test_certified_admission_retries_do_not_consume_paid_attempts() -> None:
    """Five refusals before a success fit a one-paid-attempt policy and fixed deadline."""
    clock = _RetryClock()
    timeouts: list[float] = []

    async def operation(timeout: float) -> str:
        """Reject before dispatch five times, then perform the one admitted operation."""
        timeouts.append(timeout)
        if len(timeouts) <= 5:
            raise ProviderTransportError(
                "admission busy", status_code=429, retry_after_seconds=1, known_unbilled=True
            )
        return "ok"

    assert (
        asyncio.run(
            run_with_retry_async(
                operation,
                policy=RetryPolicy(maximum_attempts=1),
                deadline=RequestDeadline.after(30, now_monotonic=clock.now),
                sleep=clock.sleep,
                now_monotonic=lambda: clock.now,
                random_sample=lambda: 0,
            )
        )
        == "ok"
    )
    assert len(timeouts) == 6
    assert all(later < earlier for earlier, later in zip(timeouts, timeouts[1:], strict=False))
    assert clock.sleeps == [1, 1, 1, 2, 2]


@pytest.mark.parametrize("unknown_first", [False, True])
def test_admission_deadline_retains_aggregate_billing_proof(unknown_first: bool) -> None:
    """An unpaid final429 cannot erase an earlier ambiguous dispatch when time expires."""
    clock = _RetryClock()
    attempts = 0

    async def operation(timeout: float) -> str:
        """Optionally lose one dispatch response before later certified refusals."""
        del timeout
        nonlocal attempts
        attempts += 1
        if unknown_first and attempts == 1:
            raise ProviderTransportError("lost response")
        raise ProviderTransportError(
            "admission busy", status_code=429, retry_after_seconds=1, known_unbilled=True
        )

    with pytest.raises(ProviderDeadlineExceeded) as caught:
        asyncio.run(
            run_with_retry_async(
                operation,
                policy=RetryPolicy(),
                deadline=RequestDeadline.after(2.5, now_monotonic=clock.now),
                sleep=clock.sleep,
                now_monotonic=lambda: clock.now,
                random_sample=lambda: 0,
            )
        )
    assert is_known_unbilled_failure(caught.value) is not unknown_first
    assert sum(clock.sleeps) < 2.5


@pytest.mark.parametrize("known_unbilled", [False, True])
def test_cancellation_during_backoff_keeps_dispatch_provenance(known_unbilled: bool) -> None:
    """Cancelling unpaid admission wait is free; cancelling after uncertain dispatch is not."""
    sleeping = asyncio.Event()

    async def operation(timeout: float) -> str:
        """Reject using the selected trusted or ordinary upstream throttle."""
        del timeout
        raise ProviderTransportError("busy", status_code=429, known_unbilled=known_unbilled)

    async def sleep(seconds: float) -> None:
        """Signal retry wait and block until the caller cancels."""
        del seconds
        sleeping.set()
        await asyncio.Event().wait()

    async def scenario() -> None:
        """Cancel the real loop during its backoff, preserving CancelledError semantics."""
        task = asyncio.create_task(
            run_with_retry_async(
                operation, policy=RetryPolicy(), deadline=RequestDeadline.after(10), sleep=sleep
            )
        )
        await sleeping.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert is_known_unbilled_failure(caught.value) is known_unbilled

    asyncio.run(scenario())


def test_cancellation_during_dispatch_never_claims_unbilled() -> None:
    """A prior unpaid refusal cannot certify the currently in-flight network attempt."""
    started = asyncio.Event()
    attempts = 0

    async def operation(timeout: float) -> str:
        """Refuse once, then block after the next request was dispatched."""
        del timeout
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ProviderTransportError("busy", status_code=429, known_unbilled=True)
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("active operation returned")

    async def no_wait(seconds: float) -> None:
        """Permit the second attempt without spending real time."""
        del seconds

    async def scenario() -> None:
        """Cancel active I/O and inspect the aggregate request proof."""
        task = asyncio.create_task(
            run_with_retry_async(
                operation, policy=RetryPolicy(), deadline=RequestDeadline.after(10), sleep=no_wait
            )
        )
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert not is_known_unbilled_failure(caught.value)

    asyncio.run(scenario())


def test_overlong_admission_sleep_raises_typed_deadline_with_unpaid_proof() -> None:
    """The absolute request deadline also interrupts an unexpectedly stalled sleeper."""

    async def operation(timeout: float) -> str:
        """Return only an authenticated pre-dispatch refusal."""
        del timeout
        raise ProviderTransportError("busy", status_code=429, known_unbilled=True)

    async def sleep(seconds: float) -> None:
        """Simulate scheduling delay lasting beyond the approved request deadline."""
        del seconds
        await asyncio.Event().wait()

    with pytest.raises(ProviderDeadlineExceeded) as caught:
        asyncio.run(
            run_with_retry_async(
                operation,
                policy=RetryPolicy(initial_delay_seconds=0.001),
                deadline=RequestDeadline.after(0.05),
                sleep=sleep,
                random_sample=lambda: 0,
            )
        )
    assert is_known_unbilled_failure(caught.value)


@pytest.mark.parametrize("hint", [1, 3])
def test_directed_throttle_does_not_retry_before_unserviceable_hint(hint: float) -> None:
    """A server hint beyond the deadline or delay ceiling cannot trigger an early retry."""
    attempts = 0
    clock = _RetryClock()
    failure = ProviderTransportError("busy", status_code=429, retry_after_seconds=hint)

    async def operation(timeout: float) -> str:
        """Always return the same unknown-billing throttle for exact error identity checks."""
        del timeout
        nonlocal attempts
        attempts += 1
        raise failure

    expected = ProviderDeadlineExceeded if hint == 1 else ProviderTransportError
    with pytest.raises(expected) as caught:
        asyncio.run(
            run_with_retry_async(
                operation,
                policy=RetryPolicy(),
                deadline=RequestDeadline.after(0.5, now_monotonic=clock.now),
                sleep=clock.sleep,
                now_monotonic=lambda: clock.now,
                random_sample=lambda: 0,
            )
        )
    assert attempts == 1
    assert clock.sleeps == []
    assert not is_known_unbilled_failure(caught.value)


@pytest.mark.parametrize("succeed", [False, True])
def test_server_minimum_can_exceed_backoff_ceiling_within_request_deadline(succeed: bool) -> None:
    """Ordinary five-second throttles retain three potentially paid attempts and exact pacing."""
    clock = _RetryClock()
    attempts = 0
    failure = ProviderTransportError("busy", status_code=429, retry_after_seconds=5)

    async def operation(timeout: float) -> str:
        """Succeed after two ordinary upstream throttles, or exhaust the unchanged allowance."""
        del timeout
        nonlocal attempts
        attempts += 1
        if succeed and attempts == 3:
            return "ok"
        raise failure

    async def scenario() -> str:
        """Use one 30-second deadline without changing the default two-second backoff bound."""
        return await run_with_retry_async(
            operation,
            policy=RetryPolicy(),
            deadline=RequestDeadline.after(30, now_monotonic=clock.now),
            sleep=clock.sleep,
            now_monotonic=lambda: clock.now,
            random_sample=lambda: 0.5,
        )

    if succeed:
        assert asyncio.run(scenario()) == "ok"
    else:
        with pytest.raises(ProviderTransportError) as caught:
            asyncio.run(scenario())
        assert caught.value is failure
        assert not is_known_unbilled_failure(caught.value)
    assert attempts == 3
    assert clock.sleeps == [6, 6]


def test_retry_loop_never_refreshes_the_absolute_deadline() -> None:
    """A retry sees less remaining time instead of receiving a fresh full budget."""
    observed_timeouts: list[float] = []

    async def operation(timeout_seconds: float) -> str:
        """Record attempt bounds, failing once before returning a result."""
        observed_timeouts.append(timeout_seconds)
        if len(observed_timeouts) == 1:
            await asyncio.sleep(0.01)
            raise ProviderTransportError("temporary")
        return "ok"

    result = asyncio.run(
        run_with_retry_async(
            operation,
            policy=_IMMEDIATE_RETRY,
            deadline=RequestDeadline.after(1),
        )
    )

    assert result == "ok"
    assert len(observed_timeouts) == 2
    assert observed_timeouts[1] < observed_timeouts[0]


def test_backoff_cannot_run_past_the_request_deadline() -> None:
    """Retry backoff fails closed when it would consume the remaining budget."""

    async def operation(timeout_seconds: float) -> str:
        """Always fail with a retryable connection error."""
        del timeout_seconds
        raise ProviderTransportError("temporary")

    with pytest.raises(ProviderDeadlineExceeded, match="deadline exceeded"):
        asyncio.run(
            run_with_retry_async(
                operation,
                policy=RetryPolicy(maximum_attempts=2, initial_delay_seconds=1),
                deadline=RequestDeadline.after(0.05),
                random_sample=lambda: 1.0,
            )
        )
