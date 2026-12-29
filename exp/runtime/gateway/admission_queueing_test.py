"""Tests for the opt-in first-attempt admission queueing record."""

from __future__ import annotations

import json

import pytest

from exp.runtime.gateway.admission_queueing import AdmissionQueueingMarks


def _payload(**fields: object) -> str:
    """A start_attempt payload in the data plane's compact JSON."""
    return json.dumps(
        {"request_id": "request-1", "attempt_ordinal": 0, **fields}, separators=(",", ":")
    )


def test_a_first_attempt_is_recorded_once_and_taken() -> None:
    """The figures the data plane sent come back once, with the entry moment."""
    marks = AdmissionQueueingMarks()
    marks.enabled = True
    argument = _payload(permit_wait_ms=3, handoff_ms=41)
    assert marks.note(argument) is argument
    record = marks.take("request-1")
    assert record is not None
    assert (record.permit_wait_ms, record.handoff_ms) == (3, 41)
    assert record.entered_monotonic > 0
    assert marks.take("request-1") is None


@pytest.mark.parametrize(
    "argument",
    [
        _payload(permit_wait_ms=None, handoff_ms=None),  # a later attempt
        _payload(),  # an older data plane
        _payload(handoff_ms=-1),
        _payload(handoff_ms=True),
        _payload(handoff_ms=1.5),
        _payload(handoff_ms=4, permit_wait_ms="3"),
        '{"handoff_ms":4,',  # malformed, never raises
        json.dumps({"handoff_ms": 4}, separators=(",", ":")),  # no request id
    ],
)
def test_anything_but_a_well_formed_first_attempt_records_nothing(argument: str) -> None:
    """Later attempts, older data planes and malformed payloads pass through unrecorded."""
    marks = AdmissionQueueingMarks()
    marks.enabled = True
    assert marks.note(argument) is argument
    assert marks.take("request-1") is None


def test_a_disabled_record_does_no_work() -> None:
    """The default (the local engine) records nothing."""
    marks = AdmissionQueueingMarks()
    marks.note(_payload(permit_wait_ms=3, handoff_ms=41))
    assert marks.take("request-1") is None


def test_untaken_records_are_bounded_oldest_first() -> None:
    """Requests whose host never takes the record cannot grow it past its capacity."""
    marks = AdmissionQueueingMarks(capacity=2)
    marks.enabled = True
    for index in range(3):
        marks.note(
            json.dumps(
                {"request_id": f"request-{index}", "handoff_ms": index}, separators=(",", ":")
            )
        )
    assert marks.take("request-0") is None
    assert [marks.take(f"request-{index}") is not None for index in (1, 2)] == [True, True]
