"""Segment format, budget tiers, the upload deadline rule, recovery and bounded memory."""

from __future__ import annotations

import io
import os
import threading
import tracemalloc
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from exp.runtime.capture.segments.framing import (
    DEFAULT_HEADER_CODEC,
    DEFAULT_SEGMENT_FORMAT,
    SEGMENT_PREFIX,
    AppendResult,
    FileRange,
    LossFacts,
    RecordKind,
    SegmentConsent,
    SegmentFormatError,
    SegmentRecordHeader,
    iter_segment_records,
    read_segment_index,
    segment_key,
)
from exp.runtime.capture.segments.writer import SegmentWriter
from exp.runtime.capture.segments.writer_types import (
    METADATA_RESERVE_BYTES,
    SegmentWriterSettings,
)

ORG = UUID("11111111-2222-4333-8444-555555555555")
NOW = datetime(2026, 11, 16, 12, 0, tzinfo=UTC)


class Clock:
    """A settable wall and monotonic clock."""

    def __init__(self) -> None:
        """Set up the fake."""
        self.wall = NOW
        self.mono = 1000.0

    def advance(self, seconds: float) -> None:
        """Advance."""
        self.wall += timedelta(seconds=seconds)
        self.mono += seconds


class MemoryUploader:
    """Keeps uploaded segment bytes; can be told to fail."""

    def __init__(self) -> None:
        """Set up the fake."""
        self.objects: dict[str, bytes] = {}
        self.fail = False
        self.attempts = 0

    def put_segment(self, key: str, file: Path, size: int) -> None:
        """Put segment."""
        self.attempts += 1
        if self.fail:
            msg = "storage down"
            raise ConnectionError(msg)
        data = file.read_bytes()
        assert len(data) == size
        self.objects[key] = data

    def close(self) -> None:
        """Close."""


def consent(clock: Clock, *, minutes: float = 60, retained: bool = False) -> SegmentConsent:
    """Consent."""
    return SegmentConsent(
        generation=7,
        retention_required=retained,
        expires_at=clock.wall + timedelta(minutes=minutes),
        captured_at=clock.wall,
    )


def writer(
    tmp_path: Path,
    clock: Clock,
    uploader: MemoryUploader,
    *,
    losses: list[tuple[str, bool]] | None = None,
    drops: list[tuple[str, int]] | None = None,
    max_bytes: int = 256 * 1024 * 1024,
    seal_bytes: int = 16 * 1024 * 1024,
) -> SegmentWriter:
    """A writer on the test clock with background threads off."""
    seen = losses if losses is not None else []
    settings = SegmentWriterSettings(
        directory=tmp_path / "segments",
        source="gateway",
        max_bytes=max_bytes,
        seal_bytes=seal_bytes,
    )
    return SegmentWriter(
        settings,
        uploader,
        codec=DEFAULT_HEADER_CODEC,
        on_loss=lambda cause, retained: seen.append((cause, retained)),
        on_drops=None if drops is None else lambda scope, count: drops.append((scope, count)),
        wall=lambda: clock.wall,
        monotonic=lambda: clock.mono,
        start=False,
    )


def crash(w: SegmentWriter) -> None:
    """The process dies: the OS closes its files, releasing its segment and owner locks."""
    for lane in w._lanes:  # noqa: SLF001 - simulate the crash
        if lane.segment is not None:
            lane.segment.file.close()
    held = w._owner._file  # noqa: SLF001 - the owner lock goes with the process
    assert held is not None
    held.close()


def read_back(data: bytes) -> list[SegmentRecordHeader]:
    """Read back."""
    return [
        record.header
        for record in iter_segment_records(FileRange(io.BytesIO(data)), codec=DEFAULT_HEADER_CODEC)
    ]


def test_append_seals_on_interval_and_uploads_under_the_hour_key(tmp_path: Path) -> None:
    """Append seals on interval and uploads under the hour key."""
    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader)
    assert (
        w.append(ORG, b'{"spans":[1]}', kind="span_batch", consent=consent(clock))
        is AppendResult.STORED
    )
    assert w.tick() == 0  # younger than the 2 s flush interval
    clock.advance(2.1)
    assert w.tick() == 1
    [(key, data)] = uploader.objects.items()
    assert key.startswith(f"{SEGMENT_PREFIX}gateway/2026/11/16/12/")
    [header] = read_back(data)
    assert header.kind is RecordKind.SPAN_BATCH
    assert header.consent.generation == 7
    assert header.org_id == ORG
    assert not list((tmp_path / "segments").glob("*.xseg"))
    assert w.counts().stored == 1
    assert w.counts().segments_uploaded == 1


def test_segment_seals_at_size_bound(tmp_path: Path) -> None:
    """Segment seals at size bound."""
    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader, seal_bytes=64 * 1024)
    blob = bytes(range(256)) * 400  # ~100 KiB, compresses poorly enough? use random
    import os

    blob = os.urandom(100 * 1024)
    w.append(ORG, blob, kind="span_batch", consent=consent(clock))
    assert w.tick() == 1  # sealed at once by size, no interval wait


def test_zdr_and_expired_consent_are_refused(tmp_path: Path) -> None:
    """Zdr and expired consent are refused."""
    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader)
    zdr = consent(clock).model_copy(update={"zdr_routed": True})
    assert w.append(ORG, b"x", kind="span_batch", consent=zdr) is AppendResult.REFUSED
    expired = consent(clock, minutes=-1)
    assert w.append(ORG, b"x", kind="span_batch", consent=expired) is AppendResult.REFUSED
    assert w.counts().refused == 2
    w.flush()
    assert w.tick() == 0


def test_header_refuses_zdr_content() -> None:
    """Header refuses zdr content."""
    clock = Clock()
    with pytest.raises(ValueError, match="zero-data-retention"):
        SegmentRecordHeader(
            kind=RecordKind.SPAN_BATCH,
            org_id=ORG,
            consent=consent(clock).model_copy(update={"zdr_routed": True}),
            payload_bytes=1,
            payload_sha256="0" * 64,
        )


def test_full_budget_writes_metadata_only_and_counts_per_tier(tmp_path: Path) -> None:
    """Full budget writes metadata only and counts per tier."""
    import os

    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    # Content room = (max - metadata reserve) * 0.75 for ordinary traffic.
    w = writer(
        tmp_path, clock, uploader, max_bytes=METADATA_RESERVE_BYTES + 4 * 1024 * 1024, losses=losses
    )
    big = os.urandom(5 * 1024 * 1024 // 2)
    assert w.append(ORG, big, kind="span_batch", consent=consent(clock)) is AppendResult.STORED
    # The second one does not fit the ordinary share: metadata only, never refused.
    result = w.append(ORG, big, kind="span_batch", consent=consent(clock), request_id="request-1")
    assert result is AppendResult.METADATA_ONLY
    counts = w.counts()
    assert counts.stored == 1
    assert counts.metadata_only == 1
    assert counts.metadata_only_retained == 0
    assert losses == [("segment_budget:metadata_only", False)]
    clock.advance(3)
    w.tick()
    headers = [h for data in uploader.objects.values() for h in read_back(data)]
    kinds = sorted(h.kind for h in headers)
    assert kinds == [RecordKind.METADATA_ONLY, RecordKind.SPAN_BATCH]
    meta = next(h for h in headers if h.kind is RecordKind.METADATA_ONLY)
    assert meta.loss is not None
    assert meta.loss.record_bytes == len(big)
    assert meta.payload_bytes == 0


def test_retained_traffic_uses_its_reserve_and_admission_can_ask(tmp_path: Path) -> None:
    """Retained traffic uses its reserve and admission can ask."""
    import os

    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader, max_bytes=METADATA_RESERVE_BYTES + 4 * 1024 * 1024)
    big = os.urandom(3 * 1024 * 1024 - 2048)
    w.append(ORG, big, kind="span_batch", consent=consent(clock))
    # Ordinary traffic is out of room, contract traffic still has its 25 percent.
    assert (
        w.append(ORG, os.urandom(500_000), kind="span_batch", consent=consent(clock, retained=True))
        is AppendResult.STORED
    )
    assert not w.accepting_retained(4 * 1024 * 1024)
    assert w.accepting_retained(1024)


def test_upload_retries_drop_records_past_their_deadline(tmp_path: Path) -> None:
    """Upload retries drop records past their deadline."""
    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = writer(tmp_path, clock, uploader, losses=losses)
    w.append(ORG, b"short", kind="span_batch", consent=consent(clock, minutes=1))
    w.append(ORG, b"long", kind="span_batch", consent=consent(clock, minutes=30, retained=True))
    uploader.fail = True
    clock.advance(2.5)
    assert w.tick() == 0
    assert w.counts().upload_failures == 1
    # Storage stays down past the first record's authority deadline.
    clock.advance(120)
    uploader.fail = False
    assert w.tick() == 1
    [data] = uploader.objects.values()
    [header] = read_back(data)
    assert header.consent.retention_required  # the long-lived record survived the compaction
    assert losses == [("segment_expired:lost", False)]
    assert w.counts().lost == 1


def test_upload_never_retried_once_every_deadline_passed(tmp_path: Path) -> None:
    """Upload never retried once every deadline passed."""
    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader)
    w.append(ORG, b"x", kind="span_batch", consent=consent(clock, minutes=1))
    uploader.fail = True
    clock.advance(2.5)
    w.tick()
    attempts = uploader.attempts
    clock.advance(600)
    uploader.fail = False
    assert w.tick() == 0
    assert uploader.attempts == attempts  # no upload after the authority deadline
    assert not list((tmp_path / "segments").glob("*.xseg"))
    assert w.health().pending_bytes == 0


def test_restart_uploads_sealed_and_torn_segments(tmp_path: Path) -> None:
    """Restart uploads sealed and torn segments."""
    clock, uploader = Clock(), MemoryUploader()
    first = writer(tmp_path, clock, uploader)
    first.append(ORG, b"sealed", kind="span_batch", consent=consent(clock))
    first.flush()  # sealed but never uploaded: the process dies
    first.append(ORG, b"torn-1", kind="span_batch", consent=consent(clock))
    first.append(ORG, b"torn-2", kind="span_batch", consent=consent(clock))
    # Simulate a crash mid-append: a partial record at the end of the open segment.
    open_files = list((tmp_path / "segments").glob("*.xseg"))
    torn = max(open_files, key=lambda p: p.stat().st_mtime_ns)
    with torn.open("ab") as handle:
        handle.write(b"R\x00\x00\x00\x00\x00\x00\x10\x00partial")
    # The process dies: the OS closes its files, which releases each open
    # segment's lock (a live writer's segment is never recovered).
    crash(first)
    second = writer(tmp_path, clock, uploader)
    assert second.counts().recovered == 3
    second.tick()
    headers = [h for data in uploader.objects.values() for h in read_back(data)]
    assert len(headers) == 3


def test_close_counts_unsent_segments(tmp_path: Path) -> None:
    """Close counts unsent segments."""
    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = writer(tmp_path, clock, uploader, losses=losses)
    w.append(ORG, b"x", kind="span_batch", consent=consent(clock))
    uploader.fail = True
    w.close(drain_seconds=0)
    assert losses == [("segment_shutdown:lost", False)]


def test_index_rejects_a_truncated_segment(tmp_path: Path) -> None:
    """Index rejects a truncated segment."""
    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader)
    w.append(ORG, b"x", kind="span_batch", consent=consent(clock))
    clock.advance(3)
    w.tick()
    [data] = uploader.objects.values()
    with pytest.raises(SegmentFormatError):
        read_segment_index(FileRange(io.BytesIO(data[:-3])))
    with pytest.raises(SegmentFormatError):
        read_segment_index(FileRange(io.BytesIO(data[:3] + b"Z" + data[4:])))


def test_metadata_only_header_shape_is_enforced() -> None:
    """Metadata only header shape is enforced."""
    clock = Clock()
    with pytest.raises(ValueError, match="does not match kind"):
        SegmentRecordHeader(
            kind=RecordKind.METADATA_ONLY,
            org_id=ORG,
            consent=consent(clock),
            loss=None,
            payload_bytes=0,
            payload_sha256="0" * 64,
        )
    header = SegmentRecordHeader(
        kind=RecordKind.METADATA_ONLY,
        org_id=ORG,
        consent=consent(clock),
        loss=LossFacts(
            reason="segment_budget", original_kind="capture", record_bytes=1, record_sha256="a" * 64
        ),
        payload_bytes=0,
        payload_sha256="0" * 64,
    )
    assert header.loss is not None


def test_segment_key_is_hour_partitioned() -> None:
    """Segment key is hour partitioned."""
    from exp.runtime.capture.segments.framing import SegmentIndex

    index = SegmentIndex(
        format=DEFAULT_SEGMENT_FORMAT.index_format,
        segment_id="a" * 32,
        source="control",
        created_at=NOW,
        records=(),
    )
    assert segment_key(index) == f"{SEGMENT_PREFIX}control/2026/11/16/12/{'a' * 32}.xseg"


def test_memory_stays_bounded_for_a_large_spilled_body(tmp_path: Path) -> None:
    """A 64 MiB payload streams to disk through the copy buffer, never held whole."""
    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader, max_bytes=1024 * 1024 * 1024)
    chunk = b"y" * (1024 * 1024)

    def payload(write: Callable[[bytes], object]) -> None:
        """Write 64 MiB in 1 MiB pieces, like write_raw_capture."""
        for _ in range(64):
            write(chunk)

    def header(size: int, digest: str) -> SegmentRecordHeader:
        """Header."""
        return SegmentRecordHeader(
            kind=RecordKind.CAPTURE,
            org_id=ORG,
            request_id="request-big",
            complete=True,
            consent=consent(clock),
            payload_bytes=size,
            payload_sha256=digest,
        )

    tracemalloc.start()
    w.write_record(
        org_id=ORG,
        request_id="request-big",
        complete=True,
        consent=consent(clock),
        estimate=65 * 1024 * 1024,
        header_for=header,
        write_payload=payload,
        loss=LossFacts(
            reason="segment_budget", original_kind="capture", record_bytes=1, record_sha256="a" * 64
        ),
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 8 * 1024 * 1024
    assert w.counts().stored == 1


def test_lanes_frame_concurrently(tmp_path: Path) -> None:
    """Lanes frame concurrently."""
    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader)
    threads = [
        threading.Thread(
            target=lambda n=n: w.append(
                uuid4(), f"r{n}".encode(), kind="span_batch", consent=consent(clock)
            )
        )
        for n in range(40)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    w.flush()
    w.tick()
    headers = [h for data in uploader.objects.values() for h in read_back(data)]
    assert len(headers) == 40
    assert w.health().pending_bytes == 0


def test_drop_signals_emit_deltas_per_tier(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """capture.dropped carries per-tier deltas: contract, content, metadata."""
    import os

    clock, uploader = Clock(), MemoryUploader()
    drops: list[tuple[str, int]] = []
    w = writer(
        tmp_path, clock, uploader, drops=drops, max_bytes=METADATA_RESERVE_BYTES + 4 * 1024 * 1024
    )
    big = os.urandom(5 * 1024 * 1024)
    w.append(ORG, big, kind="span_batch", consent=consent(clock))
    w.append(ORG, big, kind="span_batch", consent=consent(clock))
    w.append(ORG, big, kind="span_batch", consent=consent(clock, retained=True))
    assert w.emit_drop_signals() == {"contract": 1, "content": 2}
    assert sorted(drops) == [("content", 2), ("contract", 1)]
    assert w.emit_drop_signals() == {}
    w.flush()
    uploader.fail = True
    w.close(drain_seconds=0)
    # The metadata-only records are now lost too; a contract capture always pages as contract.
    assert w.emit_drop_signals() == {"contract": 1, "metadata": 2}


def test_a_backlog_that_will_not_drain_in_time_refuses_contract_traffic(tmp_path: Path) -> None:
    """A pending contract segment past half its deadline means the next one would expire too."""
    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader)
    w.append(ORG, b"contract", kind="span_batch", consent=consent(clock, minutes=60, retained=True))
    w.flush()  # sealed and queued, not yet uploaded (no tick)
    assert w.accepting_retained(1024)
    clock.advance(31 * 60)
    assert not w.accepting_retained(1024)
    w.tick()
    assert w.accepting_retained(1024), "the backlog uploaded, contract traffic is admitted again"


def test_an_unclean_exit_is_recovered_and_a_torn_record_is_counted_lost(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """No clean-shutdown marker: whole records upload, the record cut mid-write is counted."""
    import logging

    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    first = writer(tmp_path, clock, uploader)
    first.append(ORG, b"whole", kind="span_batch", consent=consent(clock))
    [open_segment] = list((tmp_path / "segments").glob("*.xseg"))
    with open_segment.open("ab") as handle:  # the process dies inside the next append
        handle.write(b"R\x00\x00\x00\x00\x00\x00\x00\x40partial")
    # The process dies: the OS closes its files, which releases the open
    # segment's lock (a live writer's segment is never recovered).
    crash(first)
    with caplog.at_level(logging.WARNING):
        second = writer(tmp_path, clock, uploader, losses=losses)
    assert second.counts().recovered == 1
    assert second.counts().lost == 1
    assert losses == [("segment_torn:lost", False)]
    assert any("unclean exit" in r.getMessage() for r in caplog.records)
    second.tick()
    assert len(uploader.objects) == 1


def test_an_orderly_close_leaves_the_clean_marker(tmp_path: Path) -> None:
    """The next container can tell an orderly exit from a crash."""
    from exp.runtime.capture.segments.writer_types import CLEAN_SHUTDOWN_MARKER

    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader)
    w.close(drain_seconds=0)
    assert (tmp_path / "segments" / CLEAN_SHUTDOWN_MARKER).exists()
    writer(tmp_path, clock, uploader)
    assert not (tmp_path / "segments" / CLEAN_SHUTDOWN_MARKER).exists()


def test_two_live_writers_sharing_a_directory_never_take_each_others_segments(
    tmp_path: Path,
) -> None:
    """A second writer must not reseal and delete a live writer's open files.

    Two processes on one host may share one segment directory. A start must
    never treat the other's open segments as a predecessor's torn leftovers;
    and a segment that cannot be sealed (deleted under its writer) is counted
    lost without stopping the sealer, which would end all capture for that process.
    """
    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    first = writer(tmp_path, clock, uploader, losses=losses)
    first.append(ORG, b"live", kind="span_batch", consent=consent(clock))
    second = writer(tmp_path, clock, uploader)
    assert second.counts().recovered == 0
    clock.advance(3)
    first.tick()
    assert [h for data in uploader.objects.values() for h in read_back(data)]
    # A segment deleted under the writer is a counted loss, and sealing goes on.
    first.append(ORG, b"doomed", kind="span_batch", consent=consent(clock))
    for path in (tmp_path / "segments").glob("*.xseg"):
        path.unlink()
    clock.advance(3)
    first.tick()
    assert losses == [("seal_failed:lost", False)]
    first.append(ORG, b"after", kind="span_batch", consent=consent(clock))
    clock.advance(3)
    first.tick()
    assert len(uploader.objects) == 2


def test_close_with_running_threads_releases_the_lock(tmp_path: Path) -> None:
    """Closing a started writer leaves its lock free, so counts() and health() return.

    The sealer used to call emit_drop_signals (which takes the writer's plain
    Lock) while holding the same lock through its Condition. It deadlocked on
    its own stop, and the next counts() blocked forever.
    """
    settings = SegmentWriterSettings(
        directory=tmp_path / "segments", source="gateway", max_bytes=256 * 1024 * 1024
    )
    w = SegmentWriter(settings, MemoryUploader(), codec=DEFAULT_HEADER_CODEC, start=True)
    results: list[object] = []

    def close_then_read() -> None:
        """Read final counters immediately after the writer closes."""
        w.close(drain_seconds=1.0)
        results.append(w.counts())
        results.append(w.health())

    worker = threading.Thread(target=close_then_read, daemon=True)
    worker.start()
    worker.join(timeout=10.0)
    assert not worker.is_alive(), "close() left the writer's lock held"
    assert len(results) == 2
    assert all(not thread.is_alive() for thread in w._threads)  # noqa: SLF001 - the stop is the contract


# -- perf round 4: the writer announces its own segments ---------------------------------


class MemoryAnnouncer:
    """Records announcements and whether the segment's local file still existed then."""

    def __init__(self, directory: Path) -> None:
        """Set up the fake."""
        self.directory = directory
        self.announced: list[tuple[str, int, int]] = []
        self.fail = False

    def announce(self, key: str, size: int) -> None:
        """Announce."""
        if self.fail:
            msg = "queue down"
            raise ConnectionError(msg)
        self.announced.append((key, size, len(list(self.directory.glob("*.xseg")))))

    def close(self) -> None:
        """Close."""


def _announcing_writer(
    tmp_path: Path, clock: Clock, uploader: MemoryUploader, announcer: MemoryAnnouncer
) -> SegmentWriter:
    """Wire the writer to controlled time, upload and announcement services."""
    return SegmentWriter(
        SegmentWriterSettings(directory=tmp_path / "segments", source="gateway"),
        uploader,
        codec=DEFAULT_HEADER_CODEC,
        announcer=announcer,
        wall=lambda: clock.wall,
        monotonic=lambda: clock.mono,
        start=False,
    )


def test_an_uploaded_segment_is_announced_before_its_file_is_removed(tmp_path: Path) -> None:
    """One announcement per uploaded segment, under its key, while the file is still on disk."""
    clock, uploader = Clock(), MemoryUploader()
    announcer = MemoryAnnouncer(tmp_path / "segments")
    w = _announcing_writer(tmp_path, clock, uploader, announcer)
    w.append(ORG, b'{"spans":[1]}', kind="span_batch", consent=consent(clock))
    w.flush()
    w.tick()
    [(key, data)] = uploader.objects.items()
    assert announcer.announced == [(key, len(data), 1)]
    assert not list((tmp_path / "segments").glob("*.xseg"))
    assert w.counts().announced == 1


def test_a_failed_announcement_is_counted_and_the_segment_is_not_uploaded_again(
    tmp_path: Path,
) -> None:
    """The store's own notification announces it: the PUT is never repeated for an announcement."""
    clock, uploader = Clock(), MemoryUploader()
    announcer = MemoryAnnouncer(tmp_path / "segments")
    announcer.fail = True
    w = _announcing_writer(tmp_path, clock, uploader, announcer)
    w.append(ORG, b"x", kind="span_batch", consent=consent(clock))
    w.flush()
    w.tick()
    clock.advance(120)
    w.tick()
    assert uploader.attempts == 1
    assert w.counts().announce_failures == 1
    assert w.counts().announced == 0
    assert w.counts().segments_uploaded == 1
    assert not list((tmp_path / "segments").glob("*.xseg"))


def test_a_crash_between_upload_and_announcement_announces_on_restart(tmp_path: Path) -> None:
    """The file outlives the PUT until the announcement: the next process re-puts and announces."""

    class Crash(BaseException):
        """The process dies."""

    class CrashingAnnouncer(MemoryAnnouncer):
        """Simulate a crash between upload and announcement."""

        def announce(self, key: str, size: int) -> None:
            """Crash the writer during the announcement callback."""
            raise Crash

    clock, uploader = Clock(), MemoryUploader()
    first = _announcing_writer(tmp_path, clock, uploader, CrashingAnnouncer(tmp_path / "segments"))
    first.append(ORG, b"x", kind="span_batch", consent=consent(clock))
    first.flush()
    with pytest.raises(Crash):
        first.tick()
    crash(first)
    assert len(uploader.objects) == 1
    announcer = MemoryAnnouncer(tmp_path / "segments")
    second = _announcing_writer(tmp_path, clock, uploader, announcer)
    second.tick()
    [key] = uploader.objects
    assert [announced[0] for announced in announcer.announced] == [key]
    assert uploader.attempts == 2


def test_a_segment_that_cannot_be_opened_never_strands_a_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full disk at segment creation returns the lane and its reservation.

    Both the content write and its metadata-only fallback fail to open a
    segment; with two lanes, stranding each would leave every later write
    waiting forever.
    """
    from exp.runtime.capture.segments import writer as writer_module

    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = writer(tmp_path, clock, uploader, losses=losses)
    real = writer_module.SegmentFile

    def full_disk(*_args: object, **_kwargs: object) -> object:
        """Fail the disk operation with a no-space error."""
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(writer_module, "SegmentFile", full_disk)
    result = w.append(ORG, b"x", kind="span_batch", consent=consent(clock))
    assert result is AppendResult.METADATA_ONLY
    assert losses == [("segment_disk:lost", False)]
    assert w.health().pending_bytes == 0
    monkeypatch.setattr(writer_module, "SegmentFile", real)
    outcome: list[AppendResult] = []
    thread = threading.Thread(
        target=lambda: outcome.append(
            w.append(ORG, b"after", kind="span_batch", consent=consent(clock))
        ),
        daemon=True,
    )
    thread.start()
    thread.join(timeout=5)
    assert outcome == [AppendResult.STORED], "a lane stayed busy after the failed open"


def test_retention_required_metadata_never_releases_the_retained_reserve(tmp_path: Path) -> None:
    """Only retention-required content is charged to the retained reserve, so only it is released.

    A retention-required capture kept metadata-only (or a discard marker under
    such consent) uploading must leave other pending retained content charged.
    """
    from exp.runtime.capture.segments.writer_types import pool_bytes

    class FailFirst(MemoryUploader):
        """Reject just the first attempted upload."""

        def put_segment(self, key: str, file: Path, size: int) -> None:
            """Fail once and then resume the ordinary in-memory upload path."""
            self.fail = self.attempts == 0
            super().put_segment(key, file, size)

    clock, uploader = Clock(), FailFirst()
    w = writer(tmp_path, clock, uploader)
    retained = consent(clock, retained=True)
    w.append(ORG, b"contract" * 1000, kind="span_batch", consent=retained)
    w.flush()
    [pending] = w._queue  # noqa: SLF001 - the segment whose upload fails
    loss = LossFacts(
        reason="storage_plan", original_kind="capture", record_bytes=1, record_sha256="a" * 64
    )
    w.write_metadata_only(ORG, "request-1", True, retained, loss)
    w.discard(ORG, "request-1", retained)
    w.flush()
    assert w.tick() == 1  # the content segment failed, the metadata segment uploaded
    assert w._retained_held == pool_bytes(pending.index, pending.headers).retained  # noqa: SLF001
    assert w._retained_held > 0  # noqa: SLF001
    clock.advance(5)
    assert w.tick() == 1
    assert w.health().pending_bytes == 0
    assert w._retained_held == 0  # noqa: SLF001


def test_an_expiry_rewrite_that_fails_counts_nothing_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No room for the rewritten copy: the original waits, its expired record counted once."""
    from exp.runtime.capture.segments import writer_recovery as writer_module

    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = writer(tmp_path, clock, uploader, losses=losses)
    w.append(ORG, b"short", kind="span_batch", consent=consent(clock, minutes=1))
    w.append(ORG, b"long", kind="span_batch", consent=consent(clock, minutes=30))
    w.flush()
    clock.advance(120)
    real = writer_module.write_sealed_segment

    def full_disk(*_args: object, **_kwargs: object) -> object:
        """Simulate exhaustion of the local spool volume."""
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(writer_module, "write_sealed_segment", full_disk)
    assert w.tick() == 0
    assert w.tick() == 0  # still in backoff
    assert losses == []
    assert len(list((tmp_path / "segments").glob("*.xseg"))) == 1
    monkeypatch.setattr(writer_module, "write_sealed_segment", real)
    clock.advance(5)
    assert w.tick() == 1
    assert losses == [("segment_expired:lost", False)]
    [data] = uploader.objects.values()
    assert [h.consent.expires_at > clock.wall for h in read_back(data)] == [True]
    assert w.health().pending_bytes == 0


def test_a_second_live_writer_never_queues_a_sealed_segment_the_first_still_uploads(
    tmp_path: Path,
) -> None:
    """A sealed segment stays its writer's until uploaded; a successor takes it only after close."""
    clock, uploader = Clock(), MemoryUploader()
    uploader.fail = True
    first = writer(tmp_path, clock, uploader)
    first.append(ORG, b"pending", kind="span_batch", consent=consent(clock))
    first.flush()
    first.tick()  # the upload fails: the sealed file stays queued in the first writer
    second = writer(tmp_path, clock, uploader)
    assert second.counts().recovered == 0
    assert not second._queue  # noqa: SLF001
    first.close(drain_seconds=0)
    third = writer(tmp_path, clock, uploader)
    assert third.counts().recovered == 1
    uploader.fail = False
    assert third.tick() == 1
    assert second.tick() == 0
    assert len(uploader.objects) == 1


def test_a_sealed_segment_is_charged_exactly_its_size(tmp_path: Path) -> None:
    """Records, index entries and fixed bytes add up to the file: nothing is left unbudgeted."""
    from exp.runtime.capture.segments.writer_types import pool_bytes

    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader)
    for index in range(5):
        w.append(ORG, b"x" * (index * 100 + 1), kind="span_batch", consent=consent(clock))
    w.discard(ORG, "request-1", consent(clock))
    w.flush()
    [item] = w._queue  # noqa: SLF001
    assert pool_bytes(item.index, item.headers).total == item.size
    assert w.health().pending_bytes == item.size


class _FailingSeal:
    """Makes SegmentFile.seal raise a disk error a set number of times."""

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, failures: int, *, after_close: bool = False
    ) -> None:
        """Configure a bounded number of failures during segment sealing."""
        from exp.runtime.capture.segments import framing

        self.failures = failures
        real = framing.SegmentFile.seal

        def seal(segment: framing.SegmentFile[SegmentRecordHeader]) -> object:
            """Inject the remaining seal failures before resuming normal writes."""
            if self.failures <= 0:
                return real(segment)
            self.failures -= 1
            if after_close:
                real(segment)  # the footer is durable; only the close reports an error
            else:
                segment.file.write(b"F\x00\x00")  # a partial footer, then the disk fails
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(framing.SegmentFile, "seal", seal)


def _append_from_thread(w: SegmentWriter, clock: Clock) -> list[AppendResult]:
    """Append from another thread; an empty result means every lane stayed busy."""
    outcome: list[AppendResult] = []
    thread = threading.Thread(
        target=lambda: outcome.append(
            w.append(ORG, b"after", kind="span_batch", consent=consent(clock))
        ),
        daemon=True,
    )
    thread.start()
    thread.join(timeout=5)
    return outcome


def test_a_size_triggered_seal_that_fails_returns_the_lane_and_releases_the_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The record's own segment failed to seal: never reported stored, its loss counted once."""
    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = writer(tmp_path, clock, uploader, losses=losses, seal_bytes=64 * 1024)
    failing = _FailingSeal(monkeypatch, failures=2)
    for _ in range(2):
        noise = os.urandom(70_000)  # incompressible: each record alone crosses seal_bytes
        lost = w.append(ORG, noise, kind="span_batch", consent=consent(clock))
        assert lost is AppendResult.METADATA_ONLY
    assert failing.failures == 0
    assert losses == [("seal_failed:lost", False)] * 2
    counts = w.counts()
    assert (counts.stored, counts.lost, counts.metadata_only) == (0, 2, 0)
    assert not list((tmp_path / "segments").glob("*.xseg"))
    assert w.health().pending_bytes == 0
    assert _append_from_thread(w, clock) == [AppendResult.STORED], "a lane stayed busy"
    w.flush()
    assert w.tick() == 1
    assert w.counts().stored == 1


def test_a_seal_that_fails_after_its_footer_is_durable_leaves_nothing_unbudgeted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The close fails after the fsync: the file is removed with its budget, never orphaned."""
    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = writer(tmp_path, clock, uploader, losses=losses)
    _FailingSeal(monkeypatch, failures=1, after_close=True)
    w.append(ORG, b"x", kind="span_batch", consent=consent(clock))
    clock.advance(3)
    assert w.tick() == 0
    assert losses == [("seal_failed:lost", False)]
    assert not list((tmp_path / "segments").glob("*.xseg"))
    assert w.health().pending_bytes == 0


def test_a_failed_seal_whose_file_cannot_be_removed_stays_charged_and_is_recovered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Removal fails too: nothing raises, the lane comes back, the bytes stay in the budget.

    The file keeps its owner-tagged name, so the next start recovers its whole
    records and uploads them.
    """
    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = writer(tmp_path, clock, uploader, losses=losses, seal_bytes=64 * 1024)
    _FailingSeal(monkeypatch, failures=1)
    real_unlink = Path.unlink

    def refuse(path: Path, missing_ok: bool = False) -> None:
        """Leave sealed segments on disk by denying their removal."""
        if path.suffix == ".xseg":
            raise PermissionError(13, "Permission denied")
        real_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse)
    noise = os.urandom(70_000)
    result = w.append(ORG, noise, kind="span_batch", consent=consent(clock))
    assert result is AppendResult.METADATA_ONLY
    assert losses == [("seal_failed:lost", False)]
    [left] = list((tmp_path / "segments").glob("*.xseg"))
    # Charged as if sealed (its record, index entry and footer): never less than the file.
    assert w.health().pending_bytes >= left.stat().st_size > 70_000
    monkeypatch.setattr(Path, "unlink", real_unlink)
    assert _append_from_thread(w, clock) == [AppendResult.STORED], "a lane stayed busy"
    crash(w)
    successor = writer(tmp_path, clock, uploader)
    assert successor.counts().recovered == 2
    successor.flush()
    assert successor.tick() == 2
    headers = [h for data in uploader.objects.values() for h in read_back(data)]
    assert sorted(h.payload_bytes > 60_000 for h in headers) == [False, True]


def test_close_waits_for_an_append_in_flight_and_seals_its_segment(tmp_path: Path) -> None:
    """A record framing while close starts is sealed with the rest, not left open and locked."""
    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader)
    started, release = threading.Event(), threading.Event()

    def slow_payload(write: Callable[[bytes], object]) -> None:
        """Pause an in-progress payload while the test initiates shutdown."""
        started.set()
        release.wait(5)
        write(b"late")

    def header(size: int, digest: str) -> SegmentRecordHeader:
        """Bind the batch header to the size and digest measured during writing."""
        return SegmentRecordHeader(
            kind=RecordKind.SPAN_BATCH,
            org_id=ORG,
            consent=consent(clock),
            payload_bytes=size,
            payload_sha256=digest,
        )

    loss = LossFacts(
        reason="segment_budget", original_kind="span_batch", record_bytes=4, record_sha256="a" * 64
    )
    appending = threading.Thread(
        target=lambda: w.write_record(
            org_id=ORG,
            request_id=None,
            complete=None,
            consent=consent(clock),
            estimate=1024,
            header_for=header,
            write_payload=slow_payload,
            loss=loss,
        ),
        daemon=True,
    )
    appending.start()
    assert started.wait(5)
    threading.Timer(0.2, release.set).start()
    w.close(drain_seconds=5)
    appending.join(5)
    peer = writer(tmp_path, clock, uploader)
    assert peer.counts().recovered == 1  # sealed at close, then handed over
    assert peer.counts().lost == 0


def test_close_counts_a_lane_still_busy_at_its_bound_once_when_it_comes_back(
    tmp_path: Path,
) -> None:
    """A lane that outlasts the drain bound is counted when it is handed back."""
    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = writer(tmp_path, clock, uploader, losses=losses)
    w.append(ORG, b"framed", kind="span_batch", consent=consent(clock, retained=True))
    [lane] = [lane for lane in w._lanes if lane.segment is not None]  # noqa: SLF001
    lane.busy = True  # another thread is stuck mid-append
    w.close(drain_seconds=0.05)
    assert losses == []
    w._return_lane(lane, lane.segment)  # noqa: SLF001 - the stuck append finishes
    assert losses == [("segment_shutdown:lost", True)]
    assert w.append(ORG, b"late", kind="span_batch", consent=consent(clock)) is AppendResult.REFUSED
    assert losses == [("segment_shutdown:lost", True)]


def test_a_lane_freed_between_the_drain_bound_and_the_flush_is_counted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stuck append finishes just after the bound: its records are lost once, not twice."""
    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = writer(tmp_path, clock, uploader, losses=losses)
    w.append(ORG, b"framed", kind="span_batch", consent=consent(clock))
    [lane] = [lane for lane in w._lanes if lane.segment is not None]  # noqa: SLF001
    lane.busy = True
    real_flush = w.flush

    def finish_then_flush() -> None:
        """Complete the pending append before flushing the writer."""
        w._return_lane(lane, lane.segment)  # noqa: SLF001 - the append finishes in the gap
        real_flush()

    monkeypatch.setattr(w, "flush", finish_then_flush)
    w.close(drain_seconds=0.05)
    assert losses == [("segment_shutdown:lost", False)]


def test_close_releases_ownership_even_when_a_client_fails_to_close(tmp_path: Path) -> None:
    """One failing release (the uploader) never skips the owner lock; close stays idempotent."""

    class BrokenClose(MemoryUploader):
        """Simulate a storage client whose shutdown fails."""

        def close(self) -> None:
            """Raise the configured shutdown error."""
            raise OSError(5, "Input/output error")

    clock = Clock()
    w = writer(tmp_path, clock, BrokenClose())
    w.close(drain_seconds=0)
    w.close(drain_seconds=0)
    assert not list((tmp_path / "segments").glob(".owner-*.lock"))


def test_close_never_hands_a_segment_still_being_appended_to_a_peer(tmp_path: Path) -> None:
    """A thread still framing into an open segment when its writer closes keeps that segment."""
    clock, uploader = Clock(), MemoryUploader()
    first = writer(tmp_path, clock, uploader)
    first.append(ORG, b"in flight", kind="span_batch", consent=consent(clock))
    [lane] = [lane for lane in first._lanes if lane.segment is not None]  # noqa: SLF001
    lane.busy = True  # another thread is mid-append: close cannot seal this lane
    first.close(drain_seconds=0)
    [open_segment] = list((tmp_path / "segments").glob("*.xseg"))
    peer = writer(tmp_path, clock, uploader)
    assert peer.counts().recovered == 0
    assert open_segment.exists()
    assert lane.segment is not None
    assert lane.segment.on_disk()


def test_a_writer_whose_recovery_fails_releases_its_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer that never started must not keep peers away from the directory's segments."""
    from exp.runtime.capture.segments import writer as writer_module

    def broken(*_args: object, **_kwargs: object) -> object:
        """Fail the storage operation with an I/O error."""
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(writer_module, "recover_directory", broken)
    with pytest.raises(OSError, match="Input/output"):
        writer(tmp_path, Clock(), MemoryUploader())
    assert not list((tmp_path / "segments").glob(".owner-*.lock"))


def test_a_seal_puts_the_footer_right_after_the_last_whole_record(tmp_path: Path) -> None:
    """Bytes an append left behind are cut before the footer, so the charge equals the file."""
    from exp.runtime.capture.segments.writer_types import pool_bytes

    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader)
    w.append(ORG, b"whole", kind="span_batch", consent=consent(clock))
    [lane] = [lane for lane in w._lanes if lane.segment is not None]  # noqa: SLF001
    assert lane.segment is not None
    lane.segment.file.write(b"R\x00\x00\x00\x00\x00\x00\x00\x40stale")  # an append that died
    w.flush()
    [item] = w._queue  # noqa: SLF001
    assert pool_bytes(item.index, item.headers).total == item.size == item.path.stat().st_size
    assert w.tick() == 1
    assert len(read_back(next(iter(uploader.objects.values())))) == 1


def test_an_uploaded_segment_that_cannot_be_removed_stays_charged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bytes still on disk stay in the budget; the next start re-puts the file (create-only)."""
    clock, uploader = Clock(), MemoryUploader()
    w = writer(tmp_path, clock, uploader)
    w.append(ORG, b"x", kind="span_batch", consent=consent(clock))
    w.flush()
    real_unlink = Path.unlink

    def refuse(path: Path, missing_ok: bool = False) -> None:
        """Keep the sealed segment in place after the upload completes."""
        if path.suffix == ".xseg":
            raise PermissionError(13, "Permission denied")
        real_unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refuse)
    assert w.tick() == 1
    [left] = list((tmp_path / "segments").glob("*.xseg"))
    assert w.health().pending_bytes == left.stat().st_size


def test_shutdown_waits_for_a_segment_the_sealer_is_still_sealing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A segment detached for sealing when close starts is uploaded before the uploaders stop."""
    from exp.runtime.capture.segments import framing

    uploader = MemoryUploader()
    sealing, release = threading.Event(), threading.Event()
    real_seal = framing.SegmentFile.seal

    def slow_seal(segment: framing.SegmentFile[SegmentRecordHeader]) -> object:
        """Hold the seal in progress until the coordinating thread releases it."""
        sealing.set()
        release.wait(5)
        return real_seal(segment)

    monkeypatch.setattr(framing.SegmentFile, "seal", slow_seal)
    w = SegmentWriter(
        SegmentWriterSettings(
            directory=tmp_path / "segments", source="gateway", flush_seconds=0.05
        ),
        uploader,
        codec=DEFAULT_HEADER_CODEC,
    )
    w.append(
        ORG,
        b"x",
        kind="span_batch",
        consent=SegmentConsent(
            generation=1,
            expires_at=datetime.now(UTC) + timedelta(hours=1),
            captured_at=datetime.now(UTC),
        ),
    )
    assert sealing.wait(5)  # the background sealer holds the detached segment
    threading.Timer(0.3, release.set).start()
    w.close(drain_seconds=5)
    assert len(uploader.objects) == 1
    assert w.counts().lost == 0


def test_the_copy_that_drops_expired_records_is_budgeted(tmp_path: Path) -> None:
    """No room for the copy beside the original: the rewrite waits, uncounted, inside the budget."""
    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = writer(
        tmp_path, clock, uploader, losses=losses, max_bytes=METADATA_RESERVE_BYTES + 4 * 1024 * 1024
    )
    w.append(ORG, b"short", kind="span_batch", consent=consent(clock, minutes=1, retained=True))
    live = os.urandom(3 * 1024 * 1024)
    stored = w.append(ORG, live, kind="span_batch", consent=consent(clock, retained=True))
    assert stored is AppendResult.STORED
    w.flush()
    clock.advance(120)
    assert w.tick() == 0
    assert uploader.attempts == 0
    assert losses == []
    assert len(list((tmp_path / "segments").glob("*.xseg"))) == 1
    w._settings = w._settings.model_copy(  # noqa: SLF001 - room appears (other uploads finish)
        update={"max_bytes": METADATA_RESERVE_BYTES + 16 * 1024 * 1024}
    )
    clock.advance(5)
    assert w.tick() == 1
    assert losses == [("segment_expired:lost", True)]
    assert w.health().pending_bytes == 0


def _slow_write(
    w: SegmentWriter, clock: Clock, started: threading.Event, release: threading.Event
) -> tuple[threading.Thread, list[AppendResult]]:
    """Frame one record whose payload waits for ``release``, on another thread."""
    results: list[AppendResult] = []

    def payload(write: Callable[[bytes], object]) -> None:
        """Keep the append active until the test releases the payload."""
        started.set()
        release.wait(5)
        write(b"slow")

    def header(size: int, digest: str) -> SegmentRecordHeader:
        """Create a batch header for the measured payload."""
        return SegmentRecordHeader(
            kind=RecordKind.SPAN_BATCH,
            org_id=ORG,
            consent=consent(clock),
            payload_bytes=size,
            payload_sha256=digest,
        )

    loss = LossFacts(
        reason="segment_budget", original_kind="span_batch", record_bytes=4, record_sha256="a" * 64
    )
    thread = threading.Thread(
        target=lambda: results.append(
            w.write_record(
                org_id=ORG,
                request_id=None,
                complete=None,
                consent=consent(clock),
                estimate=1024,
                header_for=header,
                write_payload=payload,
                loss=loss,
            )
        ),
        daemon=True,
    )
    thread.start()
    assert started.wait(5)
    return thread, results


@pytest.mark.parametrize(
    "state", ["idle", "busy_within_bound", "busy_past_bound", "waiting_for_lane", "sealing"]
)
def test_close_counts_every_record_left_on_disk_exactly_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """Whatever a lane is doing when close() runs, each record left behind is counted once."""
    from exp.runtime.capture.segments import framing

    clock, uploader = Clock(), MemoryUploader()
    losses: list[tuple[str, bool]] = []
    w = SegmentWriter(
        SegmentWriterSettings(
            directory=tmp_path / "segments",
            source="gateway",
            lanes=1 if state == "waiting_for_lane" else 2,
            seal_bytes=64 * 1024,
        ),
        uploader,
        codec=DEFAULT_HEADER_CODEC,
        on_loss=lambda cause, retained: losses.append((cause, retained)),
        wall=lambda: clock.wall,
        monotonic=lambda: clock.mono,
        start=False,
    )
    started, release = threading.Event(), threading.Event()
    threads: list[threading.Thread] = []
    results: list[AppendResult] = []
    expected, drain = 2, 0.05
    if state != "sealing":
        w.append(ORG, b"framed", kind="span_batch", consent=consent(clock))
    match state:
        case "idle":
            w.append(ORG, b"second", kind="span_batch", consent=consent(clock))
        case "busy_within_bound":
            thread, results = _slow_write(w, clock, started, release)
            threads.append(thread)
            threading.Timer(0.1, release.set).start()
            drain = 5
        case "busy_past_bound":
            thread, results = _slow_write(w, clock, started, release)
            threads.append(thread)
        case "waiting_for_lane":
            thread, results = _slow_write(w, clock, started, release)
            waiter: list[AppendResult] = []
            waiting = threading.Thread(
                target=lambda: waiter.append(
                    w.append(ORG, b"waits", kind="span_batch", consent=consent(clock))
                ),
                daemon=True,
            )
            waiting.start()
            threading.Event().wait(0.05)  # let it park inside _take_lane
            threads += [thread, waiting]
        case "sealing":
            real_seal = framing.SegmentFile.seal

            def slow_seal(segment: framing.SegmentFile[SegmentRecordHeader]) -> object:
                """Delay sealing until the shutdown thread has exercised its deadline."""
                started.set()
                release.wait(5)
                return real_seal(segment)

            monkeypatch.setattr(framing.SegmentFile, "seal", slow_seal)
            noise = os.urandom(70_000)  # fills its segment: the append seals it
            sealing = threading.Thread(
                target=lambda: results.append(
                    w.append(ORG, noise, kind="span_batch", consent=consent(clock))
                ),
                daemon=True,
            )
            sealing.start()
            assert started.wait(5)
            threads.append(sealing)
            expected = 1
    w.close(drain_seconds=drain)
    release.set()
    for thread in threads:
        thread.join(5)
    assert losses == [("segment_shutdown:lost", False)] * expected
    assert w.counts().lost == expected
    if state == "waiting_for_lane":
        assert waiter == [AppendResult.REFUSED]
    if state != "idle":
        assert results == [AppendResult.STORED]
    after = w.append(ORG, b"after", kind="span_batch", consent=consent(clock))
    assert after is AppendResult.REFUSED
    late = LossFacts(
        reason="storage_plan", original_kind="capture", record_bytes=1, record_sha256="a" * 64
    )
    refused = w.write_metadata_only(ORG, "request-9", True, consent(clock), late)
    assert refused is AppendResult.REFUSED  # a closed writer is never a disk loss
    w.discard(ORG, "request-9", consent(clock))
    w.close(drain_seconds=0)
    assert len(losses) == expected
