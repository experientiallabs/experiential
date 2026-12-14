"""Segment framing: header rules, the default header schema, naming and announcements."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest
from pydantic import ValidationError

from exp.runtime.capture.segments.framing import (
    DEFAULT_HEADER_CODEC,
    DEFAULT_SEGMENT_FORMAT,
    FileRange,
    HeaderFields,
    LossFacts,
    RecordKind,
    SegmentConsent,
    SegmentFormat,
    SegmentFormatError,
    SegmentRecordHeader,
    header_shape_error,
    iter_segment_records,
    read_segment_index,
    recover_torn_segment,
    segment_announcement,
    write_sealed_segment,
)

ORG = UUID("11111111-2222-4333-8444-555555555555")
NOW = datetime(2026, 11, 16, 12, 0, tzinfo=UTC)
DIGEST = "0" * 64


def _consent(*, zdr: bool = False) -> SegmentConsent:
    """Return capture consent with the requested retention restriction."""
    return SegmentConsent(
        generation=1, zdr_routed=zdr, expires_at=NOW + timedelta(hours=1), captured_at=NOW
    )


def _capture_header(payload: bytes = b"x") -> SegmentRecordHeader:
    """Bind a capture header to the supplied payload bytes."""
    import hashlib

    return SegmentRecordHeader(
        kind=RecordKind.CAPTURE,
        org_id=ORG,
        request_id="request-1",
        complete=True,
        consent=_consent(),
        payload_bytes=len(payload),
        payload_sha256=hashlib.sha256(payload).hexdigest(),
    )


def test_header_shape_rules_by_kind() -> None:
    """Each kind carries exactly the facts it needs, and zero-retention content is refused."""
    loss = LossFacts(reason="budget", original_kind="capture", record_bytes=1, record_sha256=DIGEST)
    consent = _consent()
    common = {"request_id": "r", "complete": True}
    assert (
        header_shape_error(RecordKind.CAPTURE, consent, loss=None, payload_bytes=1, **common)
        is None
    )
    assert header_shape_error(RecordKind.CAPTURE, consent, loss=None, payload_bytes=0, **common)
    assert header_shape_error(RecordKind.CAPTURE, consent, loss=loss, payload_bytes=1, **common)
    assert (
        header_shape_error(RecordKind.METADATA_ONLY, consent, loss=loss, payload_bytes=0, **common)
        is None
    )
    assert header_shape_error(
        RecordKind.METADATA_ONLY, consent, loss=None, payload_bytes=0, **common
    )
    assert (
        header_shape_error(RecordKind.DISCARD, consent, loss=None, payload_bytes=0, **common)
        is None
    )
    assert (
        header_shape_error(
            RecordKind.SPAN_BATCH,
            consent,
            request_id=None,
            complete=None,
            loss=None,
            payload_bytes=3,
        )
        is None
    )
    assert header_shape_error(
        RecordKind.CAPTURE, _consent(zdr=True), loss=None, payload_bytes=1, **common
    )


def test_a_header_that_breaks_its_kind_is_not_constructible() -> None:
    """The default schema applies the shared rule at validation."""
    with pytest.raises(ValidationError):
        SegmentRecordHeader(
            kind=RecordKind.DISCARD,
            org_id=ORG,
            request_id="r",
            consent=_consent(),
            payload_bytes=5,
            payload_sha256=DIGEST,
        )


def test_the_default_codec_round_trips_and_omits_unset_facts() -> None:
    """Compact JSON without unset optional facts decodes to the same header."""
    header = _capture_header()
    data = DEFAULT_HEADER_CODEC.encode(header)
    assert DEFAULT_HEADER_CODEC.decode(data) == header
    assert "loss" not in json.loads(data)
    built = DEFAULT_HEADER_CODEC.build(
        HeaderFields(
            kind=RecordKind.SPAN_BATCH,
            org_id=ORG,
            request_id=None,
            complete=None,
            consent=_consent(),
            payload_bytes=1,
            payload_sha256=DIGEST,
        )
    )
    assert built.kind is RecordKind.SPAN_BATCH


def test_a_sealed_segment_reads_back_under_custom_format_names(tmp_path: Path) -> None:
    """Format names label the bytes: readers must be given the names the writer used."""
    custom = SegmentFormat(index_format="acme.segment", raw_capture_format="acme.raw")
    path = tmp_path / f"{'1' * 32}.xseg"
    payload = b"payload"
    header = _capture_header(payload)
    index = write_sealed_segment(
        path,
        "gateway",
        NOW,
        iter([(header, io.BytesIO(payload))]),
        codec=DEFAULT_HEADER_CODEC,
        segment_format=custom,
    )
    assert index.format == "acme.segment"
    data = path.read_bytes()
    records = list(
        iter_segment_records(
            FileRange(io.BytesIO(data)), codec=DEFAULT_HEADER_CODEC, segment_format=custom
        )
    )
    assert [record.header for record in records] == [header]
    with pytest.raises(SegmentFormatError):
        read_segment_index(FileRange(io.BytesIO(data)), segment_format=DEFAULT_SEGMENT_FORMAT)


def test_a_payload_that_does_not_match_its_digest_is_refused(tmp_path: Path) -> None:
    """The copy is checked against the header's digest and nothing is left behind."""
    path = tmp_path / f"{'2' * 32}.xseg"
    with pytest.raises(SegmentFormatError):
        write_sealed_segment(
            path,
            "gateway",
            NOW,
            iter([(_capture_header(b"abc"), io.BytesIO(b"abd"))]),
            codec=DEFAULT_HEADER_CODEC,
        )
    assert not path.exists()


def test_a_torn_segment_yields_only_its_whole_records(tmp_path: Path) -> None:
    """A file cut mid-record keeps the records before the cut."""
    path = tmp_path / f"{'3' * 32}.xseg"
    payload = b"payload"
    write_sealed_segment(
        path,
        "gateway",
        NOW,
        iter([(_capture_header(payload), io.BytesIO(payload))]),
        codec=DEFAULT_HEADER_CODEC,
    )
    data = path.read_bytes()
    torn = tmp_path / f"{'4' * 32}.xseg"
    torn.write_bytes(data[: len(b"XSEG\x01\n") + 12])
    assert list(recover_torn_segment(torn, codec=DEFAULT_HEADER_CODEC)) == []
    # Cut inside the footer: the whole record survives.
    cut = tmp_path / f"{'5' * 32}.xseg"
    cut.write_bytes(data[:-20])
    assert len(list(recover_torn_segment(cut, codec=DEFAULT_HEADER_CODEC))) == 1


def test_announcements_are_object_created_notifications() -> None:
    """The shape a store's own notification has, with a distinguishable source."""
    body = json.loads(segment_announcement("segments/gateway/a.xseg", 12, NOW))
    [record] = body["Records"]
    assert record["eventSource"] == DEFAULT_SEGMENT_FORMAT.announcement_source
    assert record["eventTime"] == "2026-11-16T12:00:00Z"
    assert record["s3"]["object"] == {"key": "segments/gateway/a.xseg", "size": 12}
    other = json.loads(segment_announcement("k", 1, NOW, source="acme:upload"))
    assert other["Records"][0]["eventSource"] == "acme:upload"
