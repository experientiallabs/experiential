"""Tests for the native component contracts' admission-timing helpers."""

from __future__ import annotations

from exp.runtime.gateway.native_components import (
    AdmissionTiming,
    AdmissionTimingRecorder,
    admission_timing,
    note_admission_timing,
)


def test_stages_tile_the_interval_from_accept_to_the_reservation_call() -> None:
    """Each stage is the gap between consecutive monotonic marks, in milliseconds."""
    timing = admission_timing(
        accepted=10.0, replied=10.020, entered=10.5205, reserving=10.5305, permit_wait_ms=3
    )
    assert timing == AdmissionTiming(
        admit_tail_ms=20.0, handoff_ms=500.5, permit_wait_ms=3, selection_ms=10.0
    )


def test_missing_marks_leave_their_stages_unknown() -> None:
    """An admit path that stamped nothing reports unknown, never zero."""
    timing = admission_timing(
        accepted=None, replied=None, entered=1.0, reserving=1.0, permit_wait_ms=None
    )
    assert timing.admit_tail_ms is None
    assert timing.handoff_ms is None
    assert timing.permit_wait_ms is None
    assert timing.selection_ms == 0.0


def test_a_clock_step_backwards_never_reports_a_negative_stage() -> None:
    """Marks taken out of order clamp to zero rather than a negative duration."""
    timing = admission_timing(
        accepted=5.0, replied=4.0, entered=3.0, reserving=2.0, permit_wait_ms=0
    )
    assert (timing.admit_tail_ms, timing.handoff_ms, timing.selection_ms) == (0.0, 0.0, 0.0)


def test_a_ledger_without_the_capability_is_never_called() -> None:
    """Only ledgers that implement the recorder receive the breakdown."""

    class Plain:
        pass

    note_admission_timing(
        Plain(),
        "attempt-1",
        admission_timing(accepted=0.0, replied=0.0, entered=0.0, reserving=0.0, permit_wait_ms=0),
    )
    assert not isinstance(Plain(), AdmissionTimingRecorder)
