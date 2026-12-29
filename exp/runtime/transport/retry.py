"""Same-endpoint retry policies, deadlines and dispatch evidence."""

from __future__ import annotations

import asyncio
import math
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from exp.runtime.transport.contracts import (
    ProviderDeadlineExceeded,
    ProviderTransportError,
    RequestDeadline,
)

_RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class _RequestAttemptEvidence:
    """Aggregate proof attached by an owning retry loop to its terminal exception.

    Attributes:
        attempts: Total attempts actually started, including ambiguous in-flight requests.
        unbilled_attempts: Attempts positively rejected before any billable backend dispatch.
    """

    attempts: int
    unbilled_attempts: int


def retain_request_attempt_evidence(
    error: BaseException, *, attempts: int, unbilled_attempts: int
) -> None:
    """Retain aggregate dispatch proof without replacing exception or cancellation identity."""
    if not 0 <= unbilled_attempts <= attempts:
        raise ValueError("unbilled attempts must be a subset of all attempts")
    error.__dict__["_exp_request_attempt_evidence"] = _RequestAttemptEvidence(
        attempts, unbilled_attempts
    )


def is_known_unbilled_failure(error: BaseException) -> bool:
    """Return true only when the owning retry loop certifies every started attempt was free.

    A single attempt's ``known_unbilled`` flag is insufficient: any earlier unknown outcome
    keeps the entire failed request's reservation conservative. Cancellation during active
    I/O likewise has a started attempt without a matching non-dispatch receipt.
    """
    return known_unbilled_attempts(error) > 0


def known_unbilled_attempts(error: BaseException) -> int:
    """Return the exact certified count only if every started request attempt was unpaid.

    Durable failure receipts retain this count so a crash before caller-level exclusion
    persistence cannot discard the owning retry loop's aggregate accounting proof.
    """
    evidence = getattr(error, "_exp_request_attempt_evidence", None)
    return (
        evidence.attempts
        if (
            isinstance(evidence, _RequestAttemptEvidence)
            and evidence.attempts > 0
            and evidence.attempts == evidence.unbilled_attempts
        )
        else 0
    )


def propagate_request_attempt_evidence(source: BaseException, target: BaseException) -> None:
    """Preserve exact owning-loop evidence when a controlled boundary translates an error.

    This copies only one explicitly supplied exception's evidence. Following arbitrary cause
    chains could accidentally treat an earlier unpaid refusal as proof about a later dispatch.
    """
    evidence = getattr(source, "_exp_request_attempt_evidence", None)
    if isinstance(evidence, _RequestAttemptEvidence):
        target.__dict__["_exp_request_attempt_evidence"] = evidence


@dataclass(frozen=True)
class RetryClassification:
    """Whether an error merits one or more same-endpoint retry attempts.

    Attributes:
        retryable: Whether the caller may retry the operation.
        reason: Reason for the retry decision.
    """

    retryable: bool
    reason: str


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential retry policy without provider failover semantics.

    Attributes:
        maximum_attempts: Maximum potentially billable attempts. The async loop may separately
            wait for certified non-dispatch responses until its fixed request deadline.
        initial_delay_seconds: Initial backoff for ordinary transport failures.
        maximum_delay_seconds: Registered cap of the exponential backoff window and its
            jitter. Ordinary retries wait a full-jitter sample of the window. Async server-directed
            minimum waits may exceed it within the existing absolute request deadline. The
            sync helper has no request deadline, so this remains its total per-retry wait bound.
    """

    maximum_attempts: int = 3
    initial_delay_seconds: float = 0.25
    maximum_delay_seconds: float = 2.0

    def __post_init__(self) -> None:
        """Reject attempt and delay bounds that cannot describe a finite retry schedule."""
        if self.maximum_attempts < 1:
            raise ValueError("maximum_attempts must be at least one")
        if not math.isfinite(self.initial_delay_seconds) or self.initial_delay_seconds < 0:
            raise ValueError("initial_delay_seconds must be finite and nonnegative")
        if not math.isfinite(self.maximum_delay_seconds):
            raise ValueError("maximum_delay_seconds must be finite")
        if self.maximum_delay_seconds < self.initial_delay_seconds:
            raise ValueError("maximum_delay_seconds cannot be smaller than initial_delay_seconds")


def classify_retry(exception: Exception) -> RetryClassification:
    """Classify one error without consulting provider-specific failover policy.

    Args:
        exception: Error raised by one request attempt.

    Returns:
        A stable retry decision and concise reason.
    """
    if isinstance(exception, ProviderTransportError):
        if exception.error_code == "idempotency_replay_unavailable":
            return RetryClassification(retryable=False, reason="outcome_unknown")
        if exception.status_code is None:
            return RetryClassification(retryable=True, reason="transport")
        if exception.status_code in _RETRYABLE_STATUS_CODES:
            return RetryClassification(retryable=True, reason=f"http_{exception.status_code}")
        return RetryClassification(retryable=False, reason=f"http_{exception.status_code}")
    if isinstance(exception, TimeoutError):
        return RetryClassification(retryable=True, reason="timeout")
    if isinstance(exception, OSError):
        return RetryClassification(retryable=True, reason="os_error")
    return RetryClassification(retryable=False, reason="non_transport_error")


def classify_unrepeatable_retry(exception: Exception) -> RetryClassification:
    """Classify one error for a wire that cannot deduplicate a resend of the same request.

    A timeout, transport failure or retryable HTTP answer does not prove that a request
    was never executed. Without deduplication, only a trusted certified non-dispatch refusal
    may retry. A lost completed keyed result remains unknown under either wire policy.

    Args:
        exception: Error raised by one request attempt.

    Returns:
        A stable retry decision and concise reason.
    """
    classification = classify_retry(exception)
    if classification.retryable and not is_unbilled_attempt(exception):
        return RetryClassification(retryable=False, reason="outcome_unknown")
    return classification


def run_with_retry[ResultT](
    operation: Callable[[], ResultT],
    *,
    policy: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
    classify: Callable[[Exception], RetryClassification] = classify_retry,
    random_sample: Callable[[], float] = random.random,
) -> ResultT:
    """Run one idempotent request operation with bounded same-endpoint retries.

    Args:
        operation: A single idempotent provider request attempt.
        policy: Attempt and delay limits.
        sleep: Delay function, injectable for deterministic tests.
        classify: Retry classifier applied to each attempt's error.
        random_sample: Source of random samples for retry jitter.

    Returns:
        The operation's first successful result.

    Raises:
        Exception: The first non-retryable error or last retryable error.
    """
    delay = policy.initial_delay_seconds
    attempts = 0
    unbilled_attempts = 0
    try:
        for attempt in range(1, policy.maximum_attempts + 1):
            attempts += 1
            try:
                return operation()
            except Exception as exc:
                unbilled_attempts += int(is_unbilled_attempt(exc))
                classification = classify(exc)
                if not classification.retryable or attempt == policy.maximum_attempts:
                    raise
                wait = retry_delay_seconds(
                    exc, delay=delay, policy=policy, random_sample=random_sample
                )
                if wait is None:
                    raise
                if wait > 0:
                    sleep(wait)
                delay = min(delay * 2, policy.maximum_delay_seconds)
    except BaseException as error:
        retain_request_attempt_evidence(
            error, attempts=attempts, unbilled_attempts=unbilled_attempts
        )
        raise
    raise RuntimeError("retry loop exhausted without running an attempt")


def is_unbilled_attempt(error: BaseException) -> bool:
    """Recognize only an explicit trusted adapter's pre-dispatch HTTP 429 assertion."""
    return (
        isinstance(error, ProviderTransportError)
        and error.status_code == 429
        and error.known_unbilled is True
    )


def retry_delay_seconds(
    error: Exception,
    *,
    delay: float,
    policy: RetryPolicy,
    random_sample: Callable[[], float],
    server_wait_ceiling_seconds: float | None = None,
) -> float | None:
    """Respect a server minimum, otherwise wait a full-jitter share of the exponential backoff.

    Ordinary failures wait a uniform sample of ``[0, delay]`` (full jitter), so processes that
    failed together under load do not retry together. A server Retry-After (honoured on 429,
    503 and every other retryable status) or a certified non-dispatch refusal is a minimum:
    the wait never starts before it, and bounded jitter is added above it.

    Args:
        error: The preceding attempt's safe failure metadata.
        delay: Current exponential backoff, already bounded by policy.
        policy: Exponential backoff and jitter bound.
        random_sample: Injected uniform sample in [0, 1].
        server_wait_ceiling_seconds: Remaining absolute request time for async callers. A
            server minimum may exceed the backoff ceiling only within this bound. Without
            it, the sync helper keeps the policy's explicit total delay ceiling.

    Returns:
        The next wait, or None if the server minimum cannot fit its applicable bound.
        Jitter never advances the server's retry time or extends the request deadline.
    """
    hint = error.retry_after_seconds if isinstance(error, ProviderTransportError) else None
    ceiling = policy.maximum_delay_seconds
    if hint is not None and hint > ceiling and server_wait_ceiling_seconds is not None:
        ceiling = server_wait_ceiling_seconds
    floor = max(delay, hint or 0.0)
    if floor > ceiling:
        return None
    sample = random_sample()
    if not math.isfinite(sample) or not 0 <= sample <= 1:
        raise ValueError("retry random sample must be finite and between zero and one")
    if hint is None and not is_unbilled_attempt(error):
        return floor * sample
    headroom = min(ceiling - floor, floor, policy.maximum_delay_seconds)
    return floor + headroom * sample


async def run_with_retry_async[ResultT](
    operation: Callable[[float], Awaitable[ResultT]],
    *,
    policy: RetryPolicy,
    deadline: RequestDeadline,
    attempt_timeout_seconds: float | None = None,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    classify: Callable[[Exception], RetryClassification] = classify_retry,
    random_sample: Callable[[], float] = random.random,
    now_monotonic: Callable[[], float] = time.monotonic,
) -> ResultT:
    """Run one async attempt loop under a single absolute deadline.

    Args:
        operation: One same-endpoint attempt receiving its current timeout.
        policy: Total attempt and backoff bounds for the whole operation.
        deadline: Absolute request-wide deadline shared by every attempt.
        attempt_timeout_seconds: Optional smaller provider-derived per-attempt bound.
        sleep: Async delay function, injectable for deterministic tests.
        classify: Retry classifier applied to each attempt error.
        random_sample: Jitter source in [0, 1], injectable for deterministic tests.
        now_monotonic: Clock for the fixed request deadline.

    Returns:
        The first successful result.

    Raises:
        ProviderDeadlineExceeded: Queueing, an attempt, or backoff exhausts the deadline.
        Exception: The first non-retryable error or last retryable error.
    """
    delay = policy.initial_delay_seconds
    attempts = 0
    unbilled_attempts = 0
    try:
        while True:
            timeout_seconds = deadline.attempt_timeout(
                attempt_timeout_seconds, now_monotonic=now_monotonic()
            )
            attempts += 1
            try:
                async with asyncio.timeout(timeout_seconds):
                    return await operation(timeout_seconds)
            except TimeoutError as exc:
                error: Exception
                if deadline.remaining_seconds(now_monotonic=now_monotonic()) <= 0:
                    error = ProviderDeadlineExceeded("provider request deadline exceeded")
                else:
                    error = ProviderTransportError("provider request timed out")
                error.__cause__ = exc
            except Exception as exc:  # noqa: BLE001 - the injected classifier owns retry policy.
                error = exc
            unbilled = is_unbilled_attempt(error)
            unbilled_attempts += int(unbilled)
            classification = classify(error)
            if (
                not classification.retryable
                or attempts - unbilled_attempts >= policy.maximum_attempts
            ):
                raise error
            remaining = deadline.remaining_seconds(now_monotonic=now_monotonic())
            wait = retry_delay_seconds(
                error,
                delay=delay,
                policy=policy,
                random_sample=random_sample,
                server_wait_ceiling_seconds=remaining,
            )
            # Admission retries require positive pacing even when the caller selects immediate
            # ordinary retries. A zero-delay policy cannot create a deadline-long busy loop.
            if wait is None or (unbilled and wait <= 0):
                raise error
            if remaining <= wait:
                raise ProviderDeadlineExceeded("provider request deadline exceeded") from error
            if wait > 0:
                try:
                    async with asyncio.timeout(remaining):
                        await sleep(wait)
                except TimeoutError as exc:
                    raise ProviderDeadlineExceeded("provider request deadline exceeded") from exc
            delay = min(delay * 2, policy.maximum_delay_seconds)
    except BaseException as failure:
        retain_request_attempt_evidence(
            failure, attempts=attempts, unbilled_attempts=unbilled_attempts
        )
        raise
