"""Resealing the torn segment a dead process left behind."""

from __future__ import annotations

import hashlib
import io
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

from exp.runtime.capture.segments.framing import (
    DEFAULT_HEADER_CODEC,
    DEFAULT_SEGMENT_FORMAT,
    FileRange,
    RecordKind,
    SegmentConsent,
    SegmentRecordHeader,
    framed_bytes,
    iter_segment_records,
    read_segment_index,
    write_sealed_segment,
)
from exp.runtime.capture.segments.writer_recovery import reseal_torn_segment

NOW = datetime(2026, 11, 16, 12, 0, tzinfo=UTC)


def _segment(path: Path) -> bytes:
    """Write a recoverable segment and return its bytes."""
    payload = b"payload"
    header = SegmentRecordHeader(
        kind=RecordKind.SPAN_BATCH,
        org_id=UUID("11111111-2222-4333-8444-555555555555"),
        consent=SegmentConsent(generation=1, expires_at=NOW + timedelta(hours=1), captured_at=NOW),
        payload_bytes=len(payload),
        payload_sha256=hashlib.sha256(payload).hexdigest(),
    )
    write_sealed_segment(
        path, "gateway", NOW, iter([(header, io.BytesIO(payload))]), codec=DEFAULT_HEADER_CODEC
    )
    return path.read_bytes()


def _reseal(path: Path, directory: Path) -> tuple[Path | None, bool]:
    """Run the recovery pass on the supplied segment."""
    return reseal_torn_segment(
        path,
        target=directory / f"{'9' * 32}.xseg",
        source="gateway",
        wall=lambda: NOW,
        codec=DEFAULT_HEADER_CODEC,
        segment_format=DEFAULT_SEGMENT_FORMAT,
    )


def test_an_unsealed_segment_of_whole_records_is_sealed_without_counting_a_loss(
    tmp_path: Path,
) -> None:
    """Only a record cut mid-write is a loss; a file ending after its records is not."""
    whole = tmp_path / f"{'3' * 32}.xseg"
    data = _segment(whole)
    torn = tmp_path / f"{'4' * 32}.xseg"
    entry = read_segment_index(FileRange(io.BytesIO(data))).records[0]
    torn.write_bytes(data[: entry.offset + framed_bytes(entry)])
    target, cut = _reseal(torn, tmp_path)
    assert target is not None
    assert not cut
    assert not torn.exists()
    records = list(
        iter_segment_records(FileRange(io.BytesIO(target.read_bytes())), codec=DEFAULT_HEADER_CODEC)
    )
    assert len(records) == 1


def test_a_record_cut_mid_write_is_reported_and_an_empty_result_removes_the_file(
    tmp_path: Path,
) -> None:
    """Nothing whole means no sealed copy; the cut is returned for the caller to count."""
    data = _segment(tmp_path / f"{'3' * 32}.xseg")
    torn = tmp_path / f"{'4' * 32}.xseg"
    torn.write_bytes(data[:14])
    target, cut = _reseal(torn, tmp_path)
    assert target is None
    assert cut
    assert not torn.exists()


def test_a_footer_cut_mid_write_is_not_a_lost_record(tmp_path: Path) -> None:
    """A process that died while writing the footer lost nothing: every record is whole."""
    whole = tmp_path / f"{'3' * 32}.xseg"
    data = _segment(whole)
    torn = tmp_path / f"{'4' * 32}.xseg"
    entry = read_segment_index(FileRange(io.BytesIO(data))).records[0]
    end = entry.offset + framed_bytes(entry)
    torn.write_bytes(data[: end + 7])  # the record, then part of the footer frame
    target, cut = _reseal(torn, tmp_path)
    assert target is not None
    assert not cut
    records = list(
        iter_segment_records(FileRange(io.BytesIO(target.read_bytes())), codec=DEFAULT_HEADER_CODEC)
    )
    assert len(records) == 1
