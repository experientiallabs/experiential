"""Raw capture objects carry the engine's records exactly and refuse damaged ones."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import zstandard

from exp.runtime.capture.segments.raw import (
    RawCaptureError,
    RawCaptureSource,
    read_raw_capture,
    write_raw_capture,
)
from exp.runtime.capture.segments.records import parse_capture_record
from exp.runtime.capture.segments.records_test import ORG
from exp.runtime.capture.segments.records_test import raw as _raw
from exp.runtime.capture.segments.records_test import record as _record
from exp.runtime.capture.segments.records_test import split_record as _split_record


def _frame(raw: bytes | tuple[object, ...]) -> bytes:
    """Write one engine record as a raw capture in memory."""
    out = io.BytesIO()
    write_raw_capture(out.write, RawCaptureSource.parse(raw))
    return out.getvalue()


def _rewritten(blob: bytes, **changes: object) -> io.BytesIO:
    """Return ``blob`` recompressed with some header fields replaced."""
    line, _, rest = zstandard.ZstdDecompressor().decompressobj().decompress(blob).partition(b"\n")
    header = json.dumps({**json.loads(line), **changes}).encode()
    return io.BytesIO(zstandard.ZstdCompressor(write_checksum=True).compress(header + b"\n" + rest))


def test_a_whole_record_round_trips_byte_for_byte(tmp_path: Path) -> None:
    """The reader returns exactly the engine's bytes under the identity the header names."""
    raw = _raw(_record(response=False))
    capture = read_raw_capture(io.BytesIO(_frame(raw)), tmp_path)
    assert capture.record == raw
    header = capture.header
    assert (header.request_id, header.org_id, header.complete) == ("request-1", ORG, False)


def test_a_split_record_round_trips_every_part_byte_for_byte(tmp_path: Path) -> None:
    """Skeleton, marker and parts come back exactly, the parts as new files in the workdir."""
    raw = _split_record(tmp_path)
    workdir = tmp_path / "read"
    workdir.mkdir()
    capture = read_raw_capture(io.BytesIO(_frame(raw)), workdir)
    assert isinstance(capture.record, tuple)
    assert capture.record[1] == raw[1]
    original, restored = parse_capture_record(raw).split, parse_capture_record(capture.record).split
    assert original is not None
    assert restored is not None
    assert restored.marker == original.marker
    assert [(part.kind, part.size, part.path.read_bytes()) for part in restored.parts] == [
        (part.kind, part.size, part.path.read_bytes()) for part in original.parts
    ]
    assert all(part.path.parent == workdir for part in restored.parts)


def test_a_damaged_object_is_refused_and_leaves_no_part_files(tmp_path: Path) -> None:
    """Stream readers pass a frame cut inside its checksum as whole; this reader must not."""
    blob = _frame(_split_record(tmp_path))
    flipped = bytearray(blob)
    flipped[len(blob) // 2] ^= 0xFF
    workdir = tmp_path / "read"
    workdir.mkdir()
    for damaged in (blob[:-1], blob[:-4], blob[: len(blob) // 2], blob[:10], blob + b"\0", flipped):
        with pytest.raises(RawCaptureError):
            read_raw_capture(io.BytesIO(bytes(damaged)), workdir)
    assert list(workdir.iterdir()) == []


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"record_bytes": 1}, "more bytes than its header declares"),
        ({"record_bytes": 4096}, "ends before"),
        ({"record_bytes": 16 * 1024 * 1024 + 1}, "does not match version 1"),
        ({"payload": "split"}, "does not match version 1"),
        ({"version": 2}, "version is not supported"),
        ({"version": True}, "version is not supported"),
        ({"request_id": "r" * 64 * 1024}, "exceeds 64 KiB"),
    ],
)
def test_a_header_that_misstates_the_object_is_refused(
    tmp_path: Path, changes: dict[str, object], message: str
) -> None:
    """Declared sizes must match what follows, and an unknown version is never guessed at."""
    blob = _frame(_raw(_record()))
    with pytest.raises(RawCaptureError, match=message):
        read_raw_capture(_rewritten(blob, **changes), tmp_path)
