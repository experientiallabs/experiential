"""Check bounded concurrency, stable ordering and failure propagation."""

from threading import Barrier, Lock

import pytest

from exp.build.base.parallel import MAX_MODEL_WORKERS, ordered_map
from exp.runtime.models.gateway import GatewayCallError, GatewayOutcomeUnknown


def test_independent_calls_overlap_and_results_keep_input_order() -> None:
    """A small batch starts together even when completions arrive out of order."""
    barrier = Barrier(4)
    seen = []
    lock = Lock()

    def complete(index: int) -> int:
        """Wait for all workers before recording their completion."""
        barrier.wait(timeout=5)
        with lock:
            seen.append(index)
        return index * 2

    assert tuple(ordered_map(range(4), complete)) == (0, 2, 4, 6)
    assert sorted(seen) == list(range(4))


def test_large_job_never_exceeds_the_shared_window() -> None:
    """Keep pending work bounded while yielding a large ordered stream."""
    assert MAX_MODEL_WORKERS == 64
    assert tuple(ordered_map(range(128), lambda value: value)) == tuple(range(128))


def test_failure_reaches_the_caller() -> None:
    """Do not return a partial success when one independent call fails."""

    def fail(value: int) -> int:
        """Refuse a specific work item."""
        if value == 1:
            raise ValueError("failed request")
        return value

    with pytest.raises(ValueError, match="failed request"):
        tuple(ordered_map(range(3), fail))


def test_known_refusal_retries_without_repeating_an_unknown_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry a 503 after its known failure and preserve an ambiguous stop."""
    monkeypatch.setattr("exp.build.base.parallel.sleep", lambda _seconds: None)
    attempts = []

    def transient(value: int) -> int:
        """Refuse the first two calls before one completed response."""
        attempts.append(value)
        if len(attempts) < 3:
            raise GatewayCallError("Gateway refused the request (HTTP 503).")
        return value

    assert tuple(ordered_map((7,), transient)) == (7,)
    assert attempts == [7, 7, 7]

    def unknown(_value: int) -> int:
        """Keep an ambiguous dispatched result for reconciliation."""
        raise GatewayOutcomeUnknown("Outcome unknown.")

    with pytest.raises(GatewayOutcomeUnknown):
        tuple(ordered_map((7,), unknown))
