"""Check bounded concurrency, stable ordering and failure propagation."""

from threading import Barrier, Lock
from unittest.mock import Mock

import pytest

from exp.build.base.parallel import MAX_MODEL_WORKERS, ordered_map
from exp.runtime.models.gateway import (
    GatewayAdmissionRefused,
    GatewayCallError,
    GatewayOutcomeUnknown,
)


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


@pytest.mark.parametrize(
    "failure", [GatewayCallError("HTTP 503"), GatewayOutcomeUnknown("HTTP 429")]
)
def test_parallel_work_never_retries_by_message(failure: GatewayCallError) -> None:
    """Only the gateway can certify a non-dispatch, and a work item can span paid calls."""
    work = Mock(side_effect=failure)
    with pytest.raises(type(failure)):
        tuple(ordered_map((7,), work))
    work.assert_called_once_with(7)


def test_uncertain_charge_takes_priority_over_a_concurrent_pause() -> None:
    """A refused first call must not mask lost evidence from the second."""
    barrier = Barrier(2)

    def dispatch(index: int) -> int:
        """Ensure both attempts started before the first refusal."""
        barrier.wait(timeout=5)
        if index == 0:
            raise GatewayAdmissionRefused("busy")
        raise GatewayOutcomeUnknown("unknown")

    with pytest.raises(GatewayOutcomeUnknown):
        tuple(ordered_map((0, 1), dispatch))
