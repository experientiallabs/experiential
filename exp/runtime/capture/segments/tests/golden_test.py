"""Golden bytes: the default segment format never changes under a writer's feet.

Readers of stored segments depend on the exact key layout, framing and header
JSON. This drives a fixed scenario through the writer with a deterministic
clock and segment id and pins the key, the SHA-256 of the segment bytes and
the announcement. A change here is a format change and needs a deliberate
update of the pinned digest.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import pytest

from exp.runtime.capture.segments.framing import (
    DEFAULT_HEADER_CODEC,
    LossFacts,
    RecordKind,
    SegmentConsent,
    SegmentRecordHeader,
    segment_announcement,
)
from exp.runtime.capture.segments.raw import RawCaptureSource, write_raw_capture
from exp.runtime.capture.segments.records_test import ORG, raw, record
from exp.runtime.capture.segments.writer import SegmentWriter
from exp.runtime.capture.segments.writer_types import SegmentWriterSettings

NOW = datetime(2026, 11, 16, 12, 0, tzinfo=UTC)
PINNED_KEY = "segments/gateway/2026/11/16/12/00000000000000000000000000000001.xseg"
PINNED_SHA256 = "4066c635d90f3172bb9da0bb2936a204846e3e1814edc479f16a0197a48b05b4"


class _Uploader:
    """Collect the keys and bytes a segment writer sends for upload."""

    def __init__(self) -> None:
        """Start with no uploaded objects."""
        self.objects: list[tuple[str, bytes]] = []

    def put_segment(self, key: str, file: Path, size: int) -> None:
        """Check the declared byte count and keep a copy of the segment."""
        data = file.read_bytes()
        assert len(data) == size
        self.objects.append((key, data))

    def close(self) -> None:
        """Nothing to release."""


def _segment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[str, bytes]:
    """Write one deterministic segment and return its destination key and bytes."""
    counter = itertools.count(1)
    monkeypatch.setattr("secrets.token_hex", lambda n=16: f"{next(counter):0{2 * n}x}")
    uploader = _Uploader()
    writer = SegmentWriter(
        SegmentWriterSettings(directory=tmp_path / "segments", source="gateway"),
        uploader,
        codec=DEFAULT_HEADER_CODEC,
        wall=lambda: NOW,
        monotonic=lambda: 1000.0,
        start=False,
    )
    consent = SegmentConsent(
        generation=3,
        retention_required=True,
        expires_at=NOW + timedelta(hours=1),
        captured_at=NOW,
        api_key_id="key-1",
    )
    source = RawCaptureSource.parse(raw(record("request-1")))
    writer.write_record(
        org_id=ORG,
        request_id="request-1",
        complete=True,
        consent=consent,
        estimate=len(source.record) + 65536,
        header_for=lambda size, digest: SegmentRecordHeader(
            kind=RecordKind.CAPTURE,
            org_id=ORG,
            request_id="request-1",
            complete=True,
            consent=consent,
            payload_bytes=size,
            payload_sha256=digest,
        ),
        write_payload=lambda write: write_raw_capture(write, source),
        loss=LossFacts(
            reason="segment_budget", original_kind="capture", record_bytes=1, record_sha256="a" * 64
        ),
    )
    writer.append(
        UUID("11111111-2222-4333-8444-555555555555"),
        b'{"spans":[{"name":"root"}]}',
        kind="span_batch",
        consent=consent,
        request_id="trace-1",
    )
    writer.write_metadata_only(
        ORG,
        "request-2",
        True,
        consent,
        LossFacts(
            reason="storage_plan",
            original_kind="capture",
            complete=True,
            protocol="responses",
            model="model",
            record_bytes=10,
            record_sha256="c" * 64,
        ),
    )
    writer.discard(ORG, "request-2", consent)
    writer.flush()
    writer.tick()
    writer.close(drain_seconds=0)
    [(key, data)] = uploader.objects
    return key, data


def test_the_default_segment_bytes_are_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Key, framing, header JSON and announcement of the default format."""
    key, data = _segment(tmp_path, monkeypatch)
    assert key == PINNED_KEY
    assert hashlib.sha256(data).hexdigest() == PINNED_SHA256
    announcement = json.loads(segment_announcement(key, len(data), NOW))
    assert announcement["Records"][0]["s3"]["object"] == {"key": key, "size": len(data)}
