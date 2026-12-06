"""Settings, ports, counters and bookkeeping of the segment writer."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final, Protocol
from uuid import UUID

import zstandard
from pydantic import BaseModel, ConfigDict, Field

from exp.runtime.capture.segments.framing import (
    HeaderFields,
    LossFacts,
    RecordKind,
    SegmentConsent,
    SegmentFile,
    SegmentHeader,
    SegmentHeaderCodec,
    SegmentIndex,
    SegmentIndexEntry,
    framed_bytes,
    index_entry_bytes,
    segment_fixed_bytes,
)

logger = logging.getLogger("exp.runtime.capture.segments.writer")

# Flush every 2 s or at 16 MiB, whichever comes first.
DEFAULT_FLUSH_SECONDS: Final = 2.0
# Gateway captures seal every second: the seal wait is the largest stage of
# capture-to-visible latency.
GATEWAY_FLUSH_SECONDS: Final = 1.0
DEFAULT_SEAL_BYTES: Final = 16 * 1024 * 1024
# Retention-required traffic is refused after uploads fail continuously this long.
RETAINED_REFUSE_FAILING_SECONDS: Final = 60.0
# Written by an orderly close; its absence at start means the last exit was unclean.
CLEAN_SHUTDOWN_MARKER: Final = ".clean-shutdown"
# The local disk budget per process.
DEFAULT_MAX_BYTES: Final = 2 * 1024**3
# Share of the budget only retention-required records may use.
RETAINED_RESERVE_FRACTION: Final = 0.25
# Metadata-only records come from their own reserve so a full budget still records them.
METADATA_RESERVE_BYTES: Final = 64 * 1024 * 1024
# A span batch or other appended record (the collector bounds a capture record at 16 MiB).
APPEND_MAX_BYTES: Final = 8 * 1024 * 1024
# Reserved with every record for its footer index entry (offsets, sizes, organization).
INDEX_ENTRY_BOUND: Final = 192
# Reserved with every record in case it opens a segment: magic, footer frame, index skeleton.
SEGMENT_OVERHEAD_BOUND: Final = 512
# A discard marker's frame and header.
DISCARD_RECORD_BOUND: Final = 1024
RETRY_INITIAL_SECONDS: Final = 1.0
RETRY_MAX_SECONDS: Final = 60.0

type LossCallback = Callable[[str, bool], None]
"""``(cause, retention_required)``: one capture not stored with content."""

type DropCallback = Callable[[str, int], None]
"""``(scope, count)``: captures dropped in one tier since the last report."""


class SegmentAnnouncer(Protocol):
    """Tells a consumer's queue that a segment was uploaded."""

    def announce(self, key: str, size: int) -> None:
        """Send one announcement; raise on failure (the consumer must also sweep the bucket)."""
        ...

    def close(self) -> None:
        """Release connections."""
        ...


class SegmentUploader(Protocol):
    """Puts one sealed segment file into object storage."""

    def put_segment(self, key: str, file: Path, size: int) -> None:
        """Upload ``file`` to ``key``; raise on any failure (the writer retries)."""
        ...

    def close(self) -> None:
        """Release connections."""
        ...


class SegmentCounts(BaseModel):
    """Cumulative, content-free per-tier outcomes of one writer.

    Attributes:
        stored: Records stored with content.
        stored_retained: Of those, retention-required records.
        metadata_only: Captures reduced to metadata under pressure.
        metadata_only_retained: Of those, retention-required records.
        lost: Captures lost entirely.
        lost_retained: Of those, retention-required records.
        refused: Records refused before framing (no consent, expired).
        segments_uploaded: Sealed segments uploaded.
        upload_failures: Failed upload attempts.
        recovered: Records recovered from a previous process's segments.
        announced: Uploaded segments this writer announced.
        announce_failures: Announcements that failed.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    stored: int = Field(default=0, ge=0)
    stored_retained: int = Field(default=0, ge=0)
    metadata_only: int = Field(default=0, ge=0)
    metadata_only_retained: int = Field(default=0, ge=0)
    lost: int = Field(default=0, ge=0)
    lost_retained: int = Field(default=0, ge=0)
    refused: int = Field(default=0, ge=0)
    segments_uploaded: int = Field(default=0, ge=0)
    upload_failures: int = Field(default=0, ge=0)
    recovered: int = Field(default=0, ge=0)
    announced: int = Field(default=0, ge=0)
    announce_failures: int = Field(default=0, ge=0)


class SegmentHealth(BaseModel):
    """Gauges of the local buffer.

    Attributes:
        pending_segments: Sealed segments waiting for or in upload.
        pending_bytes: Bytes held on disk, reservations included.
        max_bytes: The disk budget.
        oldest_pending_seconds: Age of the oldest sealed, unsent segment.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    pending_segments: int = Field(ge=0)
    pending_bytes: int = Field(ge=0)
    max_bytes: int = Field(ge=0)
    oldest_pending_seconds: float = Field(ge=0)


class SegmentWriterSettings(BaseModel):
    """Where and how a process buffers segments.

    Attributes:
        directory: The local segment directory; it should survive a process restart.
        source: The writer's name, the leading part of every segment key.
        max_bytes: The disk budget, metadata reserve included.
        flush_seconds: Seal an open segment this long after it opened.
        seal_bytes: Seal an open segment once it holds this many bytes.
        lanes: Open segments that frame records at once.
        upload_workers: Upload threads.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    directory: Path
    source: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    max_bytes: int = Field(default=DEFAULT_MAX_BYTES, gt=METADATA_RESERVE_BYTES)
    flush_seconds: float = Field(default=DEFAULT_FLUSH_SECONDS, gt=0, le=60)
    seal_bytes: int = Field(default=DEFAULT_SEAL_BYTES, ge=64 * 1024)
    lanes: int = Field(default=2, ge=1, le=16)
    upload_workers: int = Field(default=2, ge=1, le=16)


@dataclass(frozen=True)
class DropTiers:
    """Cumulative drops per reporting scope.

    Attributes:
        contract: Retention-required captures reduced to metadata or lost.
        content: Ordinary captures reduced to metadata.
        metadata: Ordinary captures lost entirely.
    """

    contract: int = 0
    content: int = 0
    metadata: int = 0

    @classmethod
    def of(cls, counts: SegmentCounts) -> DropTiers:
        """Fold the per-tier counts into the three scopes."""
        return cls(
            contract=counts.metadata_only_retained + counts.lost_retained,
            content=counts.metadata_only - counts.metadata_only_retained,
            metadata=counts.lost - counts.lost_retained,
        )

    def minus(self, earlier: DropTiers) -> DropTiers:
        """Counts since ``earlier``."""
        return DropTiers(
            max(0, self.contract - earlier.contract),
            max(0, self.content - earlier.content),
            max(0, self.metadata - earlier.metadata),
        )

    def scopes(self) -> dict[str, int]:
        """The counts by scope name."""
        return {"contract": self.contract, "content": self.content, "metadata": self.metadata}


@dataclass
class DropSignals:
    """Per-tier drop deltas, reported to ``on_drops`` about once a minute.

    Attributes:
        on_drops: Receives ``(scope, count)`` for each non-zero delta.
        signaled: The cumulative tiers last reported.
        signaled_at: When they were last reported (the writer's monotonic clock).
    """

    on_drops: DropCallback | None
    signaled: DropTiers = field(default_factory=DropTiers)
    signaled_at: float = 0.0

    def take(self, counts: SegmentCounts, now: float) -> dict[str, int]:
        """The non-zero deltas since the last report; the caller holds the writer's lock."""
        current = DropTiers.of(counts)
        delta = current.minus(self.signaled)
        self.signaled, self.signaled_at = current, now
        return {scope: value for scope, value in delta.scopes().items() if value > 0}

    def report(self, emitted: dict[str, int]) -> None:
        """Hand each delta to ``on_drops``; a failing callback never stops the sealer."""
        if self.on_drops is None:
            return
        for scope, value in emitted.items():
            try:
                self.on_drops(scope, value)
            except Exception:  # noqa: BLE001 - a report must never stop the sealer
                logger.warning("capture drop report could not be emitted", exc_info=True)


@dataclass
class Lane[H: SegmentHeader]:
    """One open segment slot; a framing thread borrows it exclusively.

    Attributes:
        segment: The open segment, or None until a record needs one.
        busy: A framing thread holds the lane.
    """

    segment: SegmentFile[H] | None = None
    busy: bool = False


@dataclass(order=True)
class Sealed[H: SegmentHeader]:
    """A sealed segment waiting for its upload.

    Attributes:
        not_before: Monotonic time before which it is not retried.
        sequence: Tie breaker in the upload queue.
        path: The sealed file.
        index: Its footer.
        headers: Its record headers, in order.
        size: Its size.
        sealed_at: Monotonic time it was sealed.
        backoff: The next retry delay.
    """

    not_before: float
    sequence: int
    path: Path = field(compare=False)
    index: SegmentIndex = field(compare=False)
    headers: list[H] = field(compare=False)
    size: int = field(compare=False)
    sealed_at: float = field(compare=False)
    backoff: float = field(default=RETRY_INITIAL_SECONDS, compare=False)


def with_overhead(size: int) -> int:
    """A record's reservation: its bytes plus its index entry and a segment it may open."""
    return size + INDEX_ENTRY_BOUND + SEGMENT_OVERHEAD_BOUND


def loss_facts(loss: LossFacts | Callable[[], LossFacts]) -> LossFacts:
    """The loss facts, built now when the caller passed a factory."""
    return loss if isinstance(loss, LossFacts) else loss()


@dataclass(frozen=True, slots=True)
class SpanBatchRecord[H: SegmentHeader]:
    """The framing callbacks of one appended span batch.

    Attributes:
        codec: The record header schema's codec.
        org_id: The organization.
        record_bytes: The uncompressed batch.
        consent: The batch's frozen consent.
        request_id: The request, when the batch has one.
    """

    codec: SegmentHeaderCodec[H]
    org_id: UUID
    record_bytes: bytes
    consent: SegmentConsent
    request_id: str | None

    def payload(self, write: Callable[[bytes], object]) -> None:
        """Compress the batch into the segment."""
        stream = zstandard.ZstdCompressor(level=3).compressobj(size=len(self.record_bytes))
        write(stream.compress(self.record_bytes))
        write(stream.flush())

    def header(self, size: int, digest: str) -> H:
        """The batch's header."""
        return self.codec.build(
            HeaderFields(
                kind=RecordKind.SPAN_BATCH,
                org_id=self.org_id,
                request_id=self.request_id,
                complete=None,
                consent=self.consent,
                payload_bytes=size,
                payload_sha256=digest,
            )
        )

    def loss(self) -> LossFacts:
        """The metadata kept when the budget is full."""
        return LossFacts(
            reason="segment_budget",
            original_kind="span_batch",
            record_bytes=len(self.record_bytes),
            record_sha256=hashlib.sha256(self.record_bytes).hexdigest(),
        )


@dataclass(slots=True)
class ThrottledCount:
    """Counts events and reports the count at most once per ``interval`` seconds.

    Attributes:
        interval: Seconds between reports.
        pending: Events since the last report.
        reported_at: When the last report was made (the caller's clock).
    """

    interval: float
    pending: int = 0
    reported_at: float | None = None

    def count(self, now: float) -> int | None:
        """Count one event; return the events to report now, or None while throttled."""
        self.pending += 1
        if self.reported_at is not None and now - self.reported_at < self.interval:
            return None
        self.reported_at = now
        reported, self.pending = self.pending, 0
        return reported


def payloadless_header[H: SegmentHeader](
    codec: SegmentHeaderCodec[H],
    kind: RecordKind,
    org_id: UUID,
    request_id: str | None,
    complete: bool | None,
    consent: SegmentConsent,
    loss: LossFacts | None = None,
) -> H:
    """The header of a record without payload bytes (metadata-only, discard)."""
    return codec.build(
        HeaderFields(
            kind=kind,
            org_id=org_id,
            request_id=request_id,
            complete=complete,
            consent=consent,
            payload_bytes=0,
            payload_sha256=hashlib.sha256(b"").hexdigest(),
            loss=loss,
        )
    )


def no_payload(_write: Callable[[bytes], object]) -> None:
    """A record without payload bytes (metadata-only, discard)."""


def record_charge(entry: SegmentIndexEntry, *, fixed: int = 0) -> int:
    """Disk bytes of one record: frame, index entry, and ``fixed`` if it opened the file."""
    return framed_bytes(entry) + index_entry_bytes(entry) + fixed


def is_metadata_kind(kind: RecordKind) -> bool:
    """Whether a record is charged to the metadata reserve (metadata-only, discard)."""
    return kind in (RecordKind.METADATA_ONLY, RecordKind.DISCARD)


@dataclass(frozen=True, slots=True)
class PoolBytes:
    """How a sealed segment's bytes split across the budget's pools.

    Every record is charged its frame and its index entry; the segment's fixed
    bytes go to the pool of its first record, the record that opened it. The
    writer charges the same amounts while appending, so releasing a segment
    returns exactly what was charged for it.

    Attributes:
        total: All of the segment's bytes (its file size).
        metadata: The metadata reserve's share (metadata-only and discard records).
        retained: The retained reserve's share (retention-required content records).
    """

    total: int
    metadata: int
    retained: int

    @property
    def content(self) -> int:
        """Everything outside the metadata reserve."""
        return self.total - self.metadata


def pool_bytes[H: SegmentHeader](index: SegmentIndex, headers: list[H]) -> PoolBytes:
    """Split a sealed segment's bytes across the budget's pools."""
    total = metadata = retained = 0
    fixed = segment_fixed_bytes(index) if index.records else 0
    for position, (entry, header) in enumerate(zip(index.records, headers, strict=True)):
        charge = record_charge(entry, fixed=fixed if position == 0 else 0)
        total += charge
        if is_metadata_kind(header.kind):
            metadata += charge
        elif header.consent.retention_required:
            retained += charge
    return PoolBytes(total=total, metadata=metadata, retained=retained)


def retained_backlog_overdue[H: SegmentHeader](item: Sealed[H], now: datetime) -> bool:
    """Whether a pending segment has used half the time its earliest retained deadline allows."""
    deadlines = [h.consent.expires_at for h in item.headers if h.consent.retention_required]
    if not deadlines:
        return False
    created = item.index.created_at
    return now - created >= (min(deadlines) - created) / 2


def split_expired[H: SegmentHeader](
    item: Sealed[H], now: datetime
) -> tuple[list[H], list[tuple[H, SegmentIndexEntry]]]:
    """A segment's records past their deadline, and the others with their index entries."""
    expired = [header for header in item.headers if header.consent.expires_at <= now]
    keep = [
        (header, entry)
        for header, entry in zip(item.headers, item.index.records, strict=True)
        if header.consent.expires_at > now
    ]
    return expired, keep


def wall_deadline(monotonic_deadline: float, *, monotonic: float, wall: datetime) -> datetime:
    """Convert a monotonic permit deadline into the wall-clock deadline a segment carries."""
    return wall + timedelta(seconds=monotonic_deadline - monotonic)
