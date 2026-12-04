"""Chaos proofs for the segment writer: long storage outages must not fill the disk."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from exp.runtime.capture.segments import writer as writer_module
from exp.runtime.capture.segments.framing import AppendResult
from exp.runtime.capture.segments.writer_test import ORG, Clock, MemoryUploader, consent, writer
from exp.runtime.capture.segments.writer_types import (
    METADATA_RESERVE_BYTES,
    RETAINED_REFUSE_FAILING_SECONDS,
)


def _disk_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.iterdir() if p.is_file())


def test_metadata_only_records_stay_inside_the_reserve_while_storage_is_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Storage is down: content fills its budget, then each request writes a metadata-only record.

    The reserve is meant to bound those records (64 MiB by default). A record
    that does not fit must become a counted LOST, and the disk must stay within
    ``max_bytes``. Today the metadata bytes are moved into ``_held`` right after
    each append and ``_metadata_held`` drops back to 0, so the reserve only bounds
    records framing at the same instant: the disk grows without bound.
    """
    clock, uploader = Clock(), MemoryUploader()
    uploader.fail = True
    # Built with the real reserve (the settings validator reads it), then the
    # reserve is shrunk to 64 KiB so the proof needs thousands, not 100k, records.
    reserve = 64 * 1024
    max_bytes = METADATA_RESERVE_BYTES + 4 * 1024 * 1024
    w = writer(tmp_path, clock, uploader, max_bytes=max_bytes, seal_bytes=1024 * 1024)
    monkeypatch.setattr(writer_module, "METADATA_RESERVE_BYTES", reserve)
    max_bytes = reserve + 4 * 1024 * 1024
    w._settings = w._settings.model_copy(update={"max_bytes": max_bytes})  # noqa: SLF001
    big = os.urandom(3 * 1024 * 1024 - 4096)
    assert w.append(ORG, big, kind="span_batch", consent=consent(clock)) is AppendResult.STORED
    results = [
        w.append(ORG, b"x" * 2048, kind="span_batch", consent=consent(clock), request_id=f"r{i}")
        for i in range(3000)
    ]
    w.tick()  # uploads fail; nothing leaves the disk
    assert AppendResult.METADATA_ONLY in results
    on_disk = _disk_bytes(tmp_path / "segments")
    assert on_disk <= max_bytes, f"{on_disk} bytes on disk exceed the {max_bytes} byte budget"
    assert w.health().pending_bytes <= max_bytes


def test_contract_traffic_is_refused_before_s3_outage_loses_its_copies(tmp_path: Path) -> None:
    """Storage is down past the one-hour upload window (the permit deadline caps every record).

    D2: traffic under a written retention contract is refused rather than served
    without its copy. Once uploads have failed continuously for
    ``RETAINED_REFUSE_FAILING_SECONDS``, admission says no until one upload
    succeeds. Only contract records admitted BEFORE the outage was detectable
    (the first minute) can still expire: that bound is the honest one, since
    nothing can deliver a record storage refuses for an hour.
    """
    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = writer(tmp_path, clock, uploader, losses=losses)
    uploader.fail = True
    admitted_after_detection = 0
    admitted_before = 0
    outage_seconds = 0.0
    for _minute in range(61):
        if w.accepting_retained(1024):
            w.append(ORG, b"contract", kind="span_batch", consent=consent(clock, retained=True))
            if outage_seconds > RETAINED_REFUSE_FAILING_SECONDS:
                admitted_after_detection += 1
            else:
                admitted_before += 1
        clock.advance(60)
        outage_seconds += 60
        w.tick()
    clock.advance(60)
    w.tick()
    assert admitted_after_detection == 0, "contract traffic admitted during a detected outage"
    lost = sum(1 for cause, retained in losses if cause == "segment_expired:lost" and retained)
    assert lost <= admitted_before
    # One successful upload re-admits contract traffic at once.
    uploader.fail = False
    w.append(ORG, b"ordinary", kind="span_batch", consent=consent(clock))
    clock.advance(3)
    w.tick()
    assert w.accepting_retained(1024)
