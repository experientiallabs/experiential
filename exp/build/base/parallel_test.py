"""Check bounded concurrency, stable ordering and failure propagation."""

from collections.abc import Iterator
from threading import Barrier, Event, Lock
from unittest.mock import Mock

import pytest

from exp.build.base.parallel import MAX_MODEL_WORKERS, collect_ordered, ordered_map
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


def test_collection_refills_a_free_slot_while_first_call_is_blocked() -> None:
    """Keep a bounded set of active calls even when a long first family stalls delivery."""
    finished = 0
    lock = Lock()
    last_started = Event()

    def source() -> Iterator[int]:
        """Fail if more than two items are consumed before their work completes."""
        for i in range(8):
            with lock:
                assert i - finished < 2
            yield i

    def run(index: int) -> int:
        """Only release the first item after the other slot has reached the last item."""
        nonlocal finished
        if index == 0:
            assert last_started.wait(timeout=5)
        elif index == 7:
            last_started.set()
        with lock:
            finished += 1
        return index

    assert collect_ordered(source(), run, max_workers=2) == tuple(range(8))


def test_serial_collection_keeps_every_item() -> None:
    """A one-worker deployment must finish the entire iterator."""
    assert collect_ordered(iter(range(4)), str, max_workers=1) == ("0", "1", "2", "3")


def test_collection_stops_on_failure_and_drains_an_uncertain_charge() -> None:
    """A simultaneous refusal cannot mask uncertainty or cause new work to start."""
    consumed = []
    barrier = Barrier(2)

    def source() -> Iterator[int]:
        """Record items admitted for dispatch."""
        for index in range(4):
            consumed.append(index)
            yield index

    def dispatch(index: int) -> int:
        """Both active calls fail, in either order."""
        barrier.wait(timeout=5)
        if index == 0:
            raise GatewayAdmissionRefused("busy")
        raise GatewayOutcomeUnknown("unknown")

    with pytest.raises(GatewayOutcomeUnknown, match="unknown"):
        collect_ordered(source(), dispatch, max_workers=2)
    assert consumed == [0, 1]
