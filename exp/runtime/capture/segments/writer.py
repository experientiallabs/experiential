"""The segment writer: frame records on local disk, upload sealed segments in the background.

A process appends every record to an open segment file on its local disk
(:mod:`exp.runtime.capture.segments.framing`). A segment is sealed every
``flush_seconds`` or once it holds ``seal_bytes``, then uploaded whole by a
:class:`~exp.runtime.capture.segments.writer_types.SegmentUploader` and,
optionally, announced on a consumer's queue.

Why the buffer is a disk file, not memory: caller bodies can be very large.
Every byte goes from the collector's record (or its spilled parts on disk) to
the segment file through one bounded copy buffer, and the upload streams the
file, so the writer's memory does not grow with body size or with how far
object storage falls behind. Only the byte budget on disk (``max_bytes``) can
fill.

When the budget is full the request is still served: the record becomes a
metadata-only record (sizes, hashes, protocol, model, reason) written from a
small reserve and counted per tier. A record whose consent requires retention
draws on a reserved slice of the budget first; admission can refuse such
requests when even that slice is full (:meth:`SegmentWriter.accepting_retained`),
so retention-required traffic is never stored metadata-only without being counted.

Every record carries its own consent, including a wall-clock deadline: an
upload is never retried past the authority that admitted its records. A retry
first drops (and counts) every record whose deadline has passed; a segment with
none left is deleted. Because consent travels inside the segment, a restarted
process uploads the sealed and open segments its predecessor left on the same
disk, recovering every whole record of a torn segment.
"""

from __future__ import annotations

import contextlib
import errno
import heapq
import itertools
import logging
import secrets
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Literal
from uuid import UUID

from exp.runtime.capture.segments.framing import (
    DEFAULT_SEGMENT_FORMAT,
    U32,
    U64,
    AppendResult,
    LossFacts,
    LossTier,
    RecordKind,
    SegmentConsent,
    SegmentFile,
    SegmentFormat,
    SegmentFormatError,
    SegmentHeader,
    SegmentHeaderCodec,
    framed_bytes,
    segment_key,
)
from exp.runtime.capture.segments.ownership import SegmentOwner
from exp.runtime.capture.segments.writer_recovery import (
    recover_directory,
    rewrite_without_expired,
)
from exp.runtime.capture.segments.writer_types import (
    APPEND_MAX_BYTES,
    CLEAN_SHUTDOWN_MARKER,
    DISCARD_RECORD_BOUND,
    METADATA_RESERVE_BYTES,
    RETAINED_REFUSE_FAILING_SECONDS,
    RETAINED_RESERVE_FRACTION,
    RETRY_MAX_SECONDS,
    DropCallback,
    DropTiers,
    Lane,
    LossCallback,
    Sealed,
    SegmentAnnouncer,
    SegmentCounts,
    SegmentHealth,
    SegmentUploader,
    SegmentWriterSettings,
    SpanBatchRecord,
    ThrottledCount,
    loss_facts,
    no_payload,
    payloadless_header,
    pool_bytes,
    record_charge,
    retained_backlog_overdue,
    with_overhead,
)

logger = logging.getLogger(__name__)

# Drop reports are one delta per process per minute.
_SIGNAL_INTERVAL_SECONDS = 60.0


class SegmentWriter[H: SegmentHeader]:
    """Append records to local segment files and upload sealed segments in the background.

    Thread safe. :meth:`append` and :meth:`write_record` touch only local disk
    and never wait for object storage. ``lanes`` open segments let that many
    records frame at once (a very large split record must not stall every other
    capture behind it). ``H`` is the record header schema; ``codec`` encodes,
    decodes and builds it.
    """

    def __init__(
        self,
        settings: SegmentWriterSettings,
        uploader: SegmentUploader,
        *,
        codec: SegmentHeaderCodec[H],
        segment_format: SegmentFormat = DEFAULT_SEGMENT_FORMAT,
        announcer: SegmentAnnouncer | None = None,
        on_loss: LossCallback | None = None,
        on_drops: DropCallback | None = None,
        wall: Callable[[], datetime] = lambda: datetime.now(UTC),
        monotonic: Callable[[], float] = time.monotonic,
        start: bool = True,
    ) -> None:
        """Recover what a previous process left, then start the sealer and uploaders.

        Args:
            settings: Directory, budget and timing.
            uploader: Puts sealed segments into object storage.
            codec: The record header schema's codec.
            segment_format: The names segments carry.
            announcer: Announces each uploaded segment on a consumer's queue (None:
                the consumer finds segments some other way).
            on_loss: Counts each capture stored metadata-only or lost.
            on_drops: Receives per-scope drop deltas about once a minute
                (:meth:`emit_drop_signals`).
            wall: Wall clock (deadlines survive restarts, so they are wall-clock).
            monotonic: Timing clock for flushes and backoff.
            start: Start the background threads (tests drive :meth:`tick` instead).
        """
        self._settings = settings
        self._uploader = uploader
        self._codec = codec
        self._format = segment_format
        self._announcer = announcer
        self._on_loss = on_loss
        self._on_drops = on_drops
        self._wall = wall
        self._monotonic = monotonic
        self._directory = settings.directory
        self._directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._ready = threading.Condition(self._lock)
        self._sequence = itertools.count()
        self._counts = SegmentCounts()
        self._held = 0  # bytes on disk: open and sealed segments, plus reservations
        self._metadata_held = 0
        self._retained_held = 0
        self._lanes: list[Lane[H]] = [Lane() for _ in range(settings.lanes)]
        self._queue: list[Sealed[H]] = []
        self._inflight = 0
        self._sealing = 0  # segments detached from their lane, not yet queued or lost
        self._drained = False  # close() is done: nothing more is framed or queued
        self._stopping = False
        self._closed = False
        self._retry_log = ThrottledCount(10.0)
        self._failing_since: float | None = None
        self._signaled = DropTiers()
        self._signaled_at = monotonic()
        # Segments this writer creates carry its owner tag; another live
        # writer sharing the directory never takes them (ownership module).
        self._owner = SegmentOwner(self._directory)
        try:
            self._recover()
        except BaseException:
            self._owner.release()  # a writer that never started owns nothing
            raise
        self._threads: list[threading.Thread] = []
        if start:
            self._threads.append(
                threading.Thread(target=self._seal_loop, name="capture-segment-sealer", daemon=True)
            )
            self._threads.extend(
                threading.Thread(
                    target=self._upload_loop, name=f"capture-segment-upload-{n}", daemon=True
                )
                for n in range(settings.upload_workers)
            )
            for thread in self._threads:
                thread.start()

    # ------------------------------------------------------------ public API

    def accepting_retained(self, size_hint: int = 0) -> bool:
        """Whether a retention-required capture of about ``size_hint`` bytes would keep its content.

        Admission should refuse retention-required traffic when this is False:
        that traffic must never be served with its copy reduced to metadata or
        expired unsent. Three facts can say no:

        - the disk budget has no room for it;
        - uploads have failed continuously for :data:`RETAINED_REFUSE_FAILING_SECONDS`;
        - a pending segment holding retention-required records has used half
          of the time its earliest such deadline allows (a backlog that will
          not drain in time).

        Each recovers on its own: one successful upload clears the failure
        streak, and the backlog clause clears when those segments upload.
        """
        now_mono = self._monotonic()
        now = self._wall()
        with self._lock:
            if not self._content_room(with_overhead(size_hint), retained=True):
                return False
            if (
                self._failing_since is not None
                and now_mono - self._failing_since >= RETAINED_REFUSE_FAILING_SECONDS
            ):
                return False
            pending = list(self._queue)
        return not any(retained_backlog_overdue(item, now) for item in pending)

    def append(
        self,
        org_id: UUID,
        record_bytes: bytes,
        *,
        kind: Literal["span_batch"],
        consent: SegmentConsent,
        request_id: str | None = None,
    ) -> AppendResult:
        """Append one normalized record (a span batch) to the open segment.

        The bytes are compressed into the segment; nothing waits for object storage.

        Raises:
            ValueError: The record exceeds :data:`APPEND_MAX_BYTES`.
        """
        if len(record_bytes) > APPEND_MAX_BYTES:
            msg = f"a {kind} record is limited to {APPEND_MAX_BYTES} bytes"
            raise ValueError(msg)
        if consent.zdr_routed or consent.expires_at <= self._wall():
            self._bump(refused=1)
            return AppendResult.REFUSED
        record = SpanBatchRecord(self._codec, org_id, record_bytes, consent, request_id)
        return self.write_record(
            org_id=org_id,
            request_id=request_id,
            complete=None,
            consent=consent,
            estimate=len(record_bytes) + 1024,
            header_for=record.header,
            write_payload=record.payload,
            loss=record.loss,
        )

    def write_record(
        self,
        *,
        org_id: UUID,
        request_id: str | None,
        complete: bool | None,
        consent: SegmentConsent,
        estimate: int,
        header_for: Callable[[int, str], H],
        write_payload: Callable[[Callable[[bytes], object]], None],
        loss: LossFacts | Callable[[], LossFacts],
    ) -> AppendResult:
        """Frame one content record, or its metadata-only stand-in when the budget is full.

        ``estimate`` reserves budget before framing (the uncompressed size is an
        upper bound for zstd output plus a little framing). A disk error while
        framing also falls back to metadata-only. ``loss`` may be a factory, called
        only when the record is kept metadata-only: its digest of the whole record
        then costs nothing on the stored path.

        Args:
            org_id: The organization.
            request_id: The request, when the record has one.
            complete: Whether a capture carried a response.
            consent: The record's frozen consent.
            estimate: Budget to reserve before framing.
            header_for: Builds the header from the payload's size and digest.
            write_payload: Writes the payload through the callable it is given.
            loss: What a metadata-only stand-in keeps, or a factory for it.
        """
        if self._drained:
            self._bump(refused=1)
            return AppendResult.REFUSED
        retained = consent.retention_required
        reserve = with_overhead(estimate)
        with self._lock:
            fits = self._content_room(reserve, retained=retained)
            if fits:
                self._reserve(reserve, retained=retained)
        if fits:
            try:
                kept = self._append(header_for, write_payload, reserve, retained=retained)
            except (OSError, SegmentFormatError) as error:
                logger.warning(
                    "capture segment write failed; keeping metadata only",
                    extra={"operation": "capture_segment_write", "error": type(error).__name__},
                )
                return self._metadata_only(
                    org_id,
                    request_id,
                    complete,
                    consent,
                    loss_facts(loss).model_copy(update={"reason": "segment_disk"}),
                )
            if not kept:
                # Its segment failed to seal and was dropped; that loss is counted.
                return AppendResult.METADATA_ONLY
            self._bump(stored=1, stored_retained=int(retained))
            return AppendResult.STORED
        return self._metadata_only(org_id, request_id, complete, consent, loss_facts(loss))

    def write_metadata_only(
        self,
        org_id: UUID,
        request_id: str | None,
        complete: bool | None,
        consent: SegmentConsent,
        loss: LossFacts,
    ) -> AppendResult:
        """Keep only metadata by POLICY (a storage plan); never counted as a loss."""
        return self._metadata_only(org_id, request_id, complete, consent, loss, counted=False)

    def discard(self, org_id: UUID, request_id: str, consent: SegmentConsent) -> None:
        """Record that a request settled away after its prompt was framed (best effort)."""
        marker = payloadless_header(
            self._codec, RecordKind.DISCARD, org_id, request_id, None, consent
        )
        reserve = with_overhead(DISCARD_RECORD_BOUND)
        with self._lock:
            room = self._metadata_held + reserve <= METADATA_RESERVE_BYTES
            if room:
                self._metadata_held += reserve
        if not room:
            # A reader then keeps the prompt this request settled away; say so.
            logger.warning(
                "capture discard marker not written: the metadata reserve is full",
                extra={"operation": "capture_segment_discard"},
            )
            return
        try:
            self._append(
                lambda _size, _digest: marker, no_payload, 0, retained=False, metadata=reserve
            )
        except (OSError, SegmentFormatError):
            logger.warning("capture discard marker could not be written", exc_info=True)

    def counts(self) -> SegmentCounts:
        """Cumulative outcomes."""
        with self._lock:
            return self._counts

    def health(self) -> SegmentHealth:
        """Buffer gauges."""
        now = self._monotonic()
        with self._lock:
            oldest = min((item.sealed_at for item in self._queue), default=now)
            return SegmentHealth(
                pending_segments=len(self._queue) + self._inflight,
                pending_bytes=self._held + self._metadata_held,
                max_bytes=self._settings.max_bytes,
                oldest_pending_seconds=max(0.0, now - oldest),
            )

    def flush(self) -> None:
        """Seal every non-empty open segment now (tests and shutdown)."""
        self._seal_due(force=True)

    def tick(self) -> int:
        """Seal what is due and upload what is ready, on the calling thread (tests).

        Returns:
            Segments uploaded.
        """
        self._seal_due(force=False)
        uploaded = 0
        while True:
            with self._lock:
                if not self._queue or self._queue[0].not_before > self._monotonic():
                    return uploaded
                item = self._pop_locked()
            uploaded += int(self._send(item))
            with self._lock:
                self._inflight -= 1

    def close(self, drain_seconds: float = 30.0) -> None:
        """Seal, drain uploads within ``drain_seconds``, then count what is left as lost.

        Sealed segments still on disk after the bound stay there: a restart on
        the same disk uploads them (their consent travels with them). Only when
        the disk goes with the process are they lost, and the replacement cannot
        count them; this process counts them as ``segment_shutdown`` now so the
        loss is always counted and reported. Idempotent.
        """
        if self._closed:
            return
        self._closed = True
        try:
            self._drain(drain_seconds)
        finally:
            # Every release runs whatever failed before it; the owner lock goes
            # last, since from then on a successor may claim what is left on disk.
            for release in (self._uploader.close, getattr(self._announcer, "close", None)):
                try:
                    if release is not None:
                        release()
                except Exception:  # noqa: BLE001 - one failed release must not skip the rest
                    logger.warning("capture segment client could not be closed", exc_info=True)
            self._owner.release()

    def _drain(self, drain_seconds: float) -> None:
        """Seal, upload within ``drain_seconds``, stop the threads, count what is left.

        Lanes still framing a record, and segments being sealed, are waited for
        (bounded by ``drain_seconds``) so they are sealed and uploaded with the
        rest. Each record left on disk is counted ``segment_shutdown`` exactly
        once: here, or, for a lane still busy or a seal still running when the
        drain ends, when that lane or segment is handed back.
        """
        with self._ready:
            self._ready.wait_for(
                lambda: not any(lane.busy for lane in self._lanes), timeout=drain_seconds
            )
        self.flush()
        deadline = self._monotonic() + drain_seconds
        with self._ready:
            while (self._queue or self._inflight or self._sealing) and self._threads:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    break
                self._ready.wait(min(remaining, 0.5))
            self._stopping = True
            self._ready.notify_all()
        for thread in self._threads:
            thread.join(timeout=max(drain_seconds, 1.0))
        with self._lock:
            self._drained = True
            left = [item.headers for item in self._queue]
            left.extend(
                lane.segment.headers for lane in self._lanes if not lane.busy and lane.segment
            )
        self._count_shutdown(left)
        # Segments left behind stay on the volume: a restarted process
        # uploads them. The marker tells it this exit was orderly.
        try:
            (self._directory / CLEAN_SHUTDOWN_MARKER).touch()
        except OSError:
            logger.warning("capture clean-shutdown marker could not be written", exc_info=True)
        if left:
            logger.warning(
                "Capture segments left on disk at shutdown",
                extra={"operation": "capture_segment_close", "left": len(left)},
            )

    def _count_shutdown(self, left: list[list[H]]) -> None:
        """Count records a closed writer leaves on disk (a successor recovers them)."""
        for headers in left:
            for header in headers:
                self._loss(header, "segment_shutdown", LossTier.LOST)

    # ------------------------------------------------------------ budget

    def _content_room(self, size: int, *, retained: bool) -> bool:
        """Caller holds the lock. Ordinary content may not use the retained reserve."""
        limit = self._settings.max_bytes - METADATA_RESERVE_BYTES
        if self._held + size > limit:
            return False
        if retained:
            return True
        ordinary = int(limit * (1 - RETAINED_RESERVE_FRACTION))
        return self._held - self._retained_held + size <= ordinary

    def _reserve(self, size: int, *, retained: bool) -> None:
        """Caller holds the lock."""
        self._held += size
        if retained:
            self._retained_held += size

    def _release(self, size: int, *, retained: int = 0, metadata: int = 0) -> None:
        """Return bytes to the budget and its reserves."""
        with self._lock:
            self._held = max(0, self._held - size)
            self._retained_held = max(0, self._retained_held - retained)
            self._metadata_held = max(0, self._metadata_held - metadata)

    # ------------------------------------------------------------ framing

    def _take_lane(self) -> tuple[Lane[H], SegmentFile[H]]:
        """Borrow an idle lane, opening a fresh segment when it holds none.

        A segment that cannot be opened (a full or failing disk) gives the lane
        back before the error propagates, so a failure never strands a lane.
        """
        with self._ready:
            while (lane := next((lane for lane in self._lanes if not lane.busy), None)) is None:
                self._ready.wait()
            lane.busy = True
            segment = lane.segment
        if segment is None:
            try:
                segment = SegmentFile(
                    self._owner.segment_path(secrets.token_hex(16)),
                    self._settings.source,
                    self._wall(),
                    self._codec,
                    self._format,
                    self._monotonic(),
                )
            except BaseException:
                self._return_lane(lane, None)
                raise
        return lane, segment

    def _return_lane(self, lane: Lane[H], segment: SegmentFile[H] | None) -> None:
        """Give a lane back, with its open segment or none."""
        with self._ready:
            lane.segment = segment
            lane.busy = False
            self._ready.notify_all()
            late = self._drained and segment is not None
        if late and segment is not None:
            self._count_shutdown([segment.headers])  # the drain left this lane to its framer

    def _append(
        self,
        header_for: Callable[[int, str], H],
        write_payload: Callable[[Callable[[bytes], object]], None],
        reserved: int,
        *,
        retained: bool,
        metadata: int = 0,
    ) -> bool:
        """Append into a lane, then true the reservation up to the record's charge.

        Returns False when the record is framed but its segment then fails to
        seal: the record is gone with the segment, and counted lost there.

        The charge is the record's frame, its footer index entry and, for the
        record that opened the segment, the segment's fixed bytes
        (:func:`~exp.runtime.capture.segments.writer_types.pool_bytes`), so
        the footer written at seal time is already inside the budget.
        """
        try:
            if self._drained:
                raise OSError("the segment writer is closed")
            lane, segment = self._take_lane()
        except BaseException:
            self._release(reserved, retained=reserved if retained else 0, metadata=metadata)
            raise
        try:
            segment.append(header_for, write_payload)
        except BaseException:
            keep = segment if segment.entries else None
            try:
                self._release(reserved, retained=reserved if retained else 0, metadata=metadata)
                if keep is None:
                    segment.discard()
            finally:
                self._return_lane(lane, keep)
            raise
        first = len(segment.entries) == 1
        charge = record_charge(segment.entries[-1], fixed=segment.fixed_bytes() if first else 0)
        with self._lock:
            if metadata:
                # Metadata stays charged to its own reserve until the segment
                # uploads or expires, never moved into content.
                self._metadata_held += charge - metadata
            else:
                # Swap the reservation for the real charge; retained bytes stay accounted as such.
                self._held += charge - reserved
                if retained:
                    self._retained_held += charge - reserved
        sealed = None
        full, kept = segment.size >= self._settings.seal_bytes, segment
        try:
            if full:
                kept = None
                with self._lock:
                    self._sealing += 1  # counted before the lane goes back: the drain sees it
                sealed = self._seal_or_lose(segment)
        finally:
            self._return_lane(lane, kept)
        if full:
            self._hand_off(sealed)
        return not full or sealed is not None

    def _metadata_only(
        self,
        org_id: UUID,
        request_id: str | None,
        complete: bool | None,
        consent: SegmentConsent,
        loss: LossFacts,
        *,
        counted: bool = True,
    ) -> AppendResult:
        """Keep sizes, hashes and the reason from the metadata reserve, then count the loss."""
        header = payloadless_header(
            self._codec, RecordKind.METADATA_ONLY, org_id, request_id, complete, consent, loss
        )
        size = with_overhead(1 + U64.size + U32.size + len(self._codec.encode(header)))
        with self._lock:
            room = self._metadata_held + size <= METADATA_RESERVE_BYTES
            if room:
                self._metadata_held += size
        tier = LossTier.METADATA_ONLY
        if room:
            try:
                kept = self._append(
                    lambda _size, _digest: header, no_payload, 0, retained=False, metadata=size
                )
            except (OSError, SegmentFormatError):
                tier = LossTier.LOST
            else:
                if not kept:
                    return AppendResult.METADATA_ONLY  # its failed seal counted the loss
        else:
            tier = LossTier.LOST
        if counted or tier is LossTier.LOST:
            self._loss(header, loss.reason, tier)
        return AppendResult.METADATA_ONLY

    # ------------------------------------------------------------ sealing and upload

    def _seal(self, segment: SegmentFile[H]) -> Sealed[H]:
        """Seal one segment; its footer was charged with its records."""
        index = segment.seal()
        # Zero unless the charge formula and the written footer disagree.
        drift = segment.size - pool_bytes(index, segment.headers).total
        if drift:
            with self._lock:
                self._held += drift
        return Sealed(
            not_before=0.0,
            sequence=next(self._sequence),
            path=segment.path,
            index=index,
            headers=list(segment.headers),
            size=segment.size,
            sealed_at=self._monotonic(),
        )

    def _seal_due(self, *, force: bool) -> None:
        """Seal each idle lane whose segment is older than the flush interval.

        Due segments are detached from their lanes under the lock and sealed
        outside it (sealing fsyncs, and the budget update takes the lock).
        """
        now = self._monotonic()
        due: list[SegmentFile[H]] = []
        with self._ready:
            for lane in self._lanes:
                segment = lane.segment
                if lane.busy or segment is None or not segment.entries:
                    continue
                if force or now - segment.opened >= self._settings.flush_seconds:
                    lane.segment = None
                    due.append(segment)
            self._sealing += len(due)
        for segment in due:
            self._hand_off(self._seal_or_lose(segment))

    def _seal_or_lose(self, segment: SegmentFile[H]) -> Sealed[H] | None:
        """Seal a segment, or count its records lost, delete it and release its budget.

        Never raises an ``Exception``: a seal failure must neither stop the
        sealer (which would end all capture for the process) nor strand the
        lane that sealed it. The budget is released once the file is gone; a
        file that cannot be removed stays charged, so the disk never holds
        more than the budget.
        """
        try:
            return self._seal(segment)
        except Exception:  # noqa: BLE001 - any seal failure loses the segment, never the writer
            logger.warning(
                "capture segment could not be sealed; its records are lost",
                exc_info=True,
                extra={"operation": "capture_segment_seal", "row_count": len(segment.headers)},
            )
        removed = False
        try:
            for header in segment.headers:
                self._loss(header, "seal_failed", LossTier.LOST)
            with contextlib.suppress(OSError):
                segment.file.close()
            segment.path.unlink(missing_ok=True)
            removed = True
        except OSError:
            # Still on disk, so still charged; the next start recovers its whole records.
            logger.warning("unsealable capture segment left on disk", exc_info=True)
        finally:
            if removed:
                pools = pool_bytes(segment.index_so_far(), segment.headers)
                self._release(pools.content, retained=pools.retained, metadata=pools.metadata)
        return None

    def _hand_off(self, item: Sealed[H] | None) -> None:
        """Queue a segment the sealer finished (None: it was lost) and end its sealing."""
        with self._ready:
            self._sealing -= 1
            late = self._drained
            if item is not None and not late:
                heapq.heappush(self._queue, item)
            self._ready.notify_all()
        if item is not None and late:
            self._count_shutdown([item.headers])  # sealed after the drain ended

    def _pop_locked(self) -> Sealed[H]:
        """Caller holds the lock: take the next segment to upload."""
        item = heapq.heappop(self._queue)
        self._inflight += 1
        return item

    def _seal_loop(self) -> None:
        """Seal due segments and report drops until the writer stops."""
        interval = min(0.5, self._settings.flush_seconds / 4)
        while True:
            with self._ready:
                stopping = self._stopping
            # Outside the lock: emit_drop_signals takes self._lock, a plain Lock,
            # so calling it under self._ready (the same lock) would deadlock the
            # sealer on its own stop and leave the lock held forever.
            if stopping:
                self.emit_drop_signals()
                return
            self._seal_due(force=False)
            if self._monotonic() - self._signaled_at >= _SIGNAL_INTERVAL_SECONDS:
                self.emit_drop_signals()
            time.sleep(interval)

    def emit_drop_signals(self) -> dict[str, int]:
        """Report drop deltas per loss tier since the last report to ``on_drops``.

        Scopes: ``contract`` for retention-required captures reduced to
        metadata or lost, ``content`` for ordinary captures reduced to
        metadata, ``metadata`` when even the metadata-only record was lost.
        Nothing is reported for a zero delta.

        Returns:
            The deltas reported, by scope.
        """
        with self._lock:
            counts = self._counts
            current = DropTiers.of(counts)
            delta = current.minus(self._signaled)
            self._signaled = current
            self._signaled_at = self._monotonic()
        emitted = {scope: value for scope, value in delta.scopes().items() if value > 0}
        if self._on_drops is None:
            return emitted
        for scope, value in emitted.items():
            try:
                self._on_drops(scope, value)
            except Exception:  # noqa: BLE001 - a report must never stop the sealer
                logger.warning("capture drop report could not be emitted", exc_info=True)
        return emitted

    def _upload_loop(self) -> None:
        """Upload ready segments until the writer stops."""
        while True:
            with self._ready:
                while True:
                    if self._stopping:
                        return
                    if self._queue:
                        wait = self._queue[0].not_before - self._monotonic()
                        if wait <= 0:
                            item = self._pop_locked()
                            break
                        self._ready.wait(wait)
                    else:
                        self._ready.wait(1.0)
            try:
                self._send(item)
            except Exception:
                logger.exception("capture segment upload failed unexpectedly")
                self._retry(item)
            finally:
                with self._ready:
                    self._inflight -= 1
                    self._ready.notify_all()

    def _send(self, item: Sealed[H]) -> bool:
        """Upload one sealed segment, after dropping records past their deadline."""
        try:
            live = self._drop_expired(item)
        except (OSError, SegmentFormatError) as error:
            # The rewrite needs a second copy on disk; uploads of other segments
            # free room, so the original waits for its next attempt uncounted.
            self._log_retry(error)
            self._retry(item)
            return False
        if live is None:
            return False
        item = live
        try:
            self._uploader.put_segment(segment_key(item.index), item.path, item.size)
        except Exception as error:  # noqa: BLE001 - every failure is retried until the deadlines pass
            self._log_retry(error)
            with self._lock:
                self._counts = self._counts.model_copy(
                    update={"upload_failures": self._counts.upload_failures + 1}
                )
                if self._failing_since is None:
                    self._failing_since = self._monotonic()
            self._retry(item)
            return False
        # Announced before the local file goes: a crash between the two re-uploads
        # (create-only, so an existing key is success) and announces again on
        # restart, never neither.
        self._announce(item)
        self._finish(item)
        with self._lock:
            self._failing_since = None
            self._counts = self._counts.model_copy(
                update={"segments_uploaded": self._counts.segments_uploaded + 1}
            )
        return True

    def _announce(self, item: Sealed[H]) -> None:
        """Announce an uploaded segment; a failure is counted, never retried."""
        if self._announcer is None:
            return
        try:
            self._announcer.announce(segment_key(item.index), item.size)
        except Exception:  # noqa: BLE001 - the consumer's sweep is the backstop; never retry the PUT
            logger.warning(
                "capture segment announcement failed; the consumer's sweep will find it",
                exc_info=True,
                extra={"operation": "capture_segment_announce"},
            )
            self._bump(announce_failures=1)
            return
        self._bump(announced=1)

    def _finish(self, item: Sealed[H]) -> None:
        """Remove an uploaded segment and return its bytes to the budget."""
        try:
            item.path.unlink(missing_ok=True)
        except OSError:
            # Still on disk, so still charged; the next start re-puts it (create-only).
            logger.warning("uploaded capture segment could not be removed", exc_info=True)
            return
        pools = pool_bytes(item.index, item.headers)
        self._release(item.size - pools.metadata, retained=pools.retained, metadata=pools.metadata)

    def _drop_expired(self, item: Sealed[H]) -> Sealed[H] | None:
        """Rewrite the segment without records whose authority deadline has passed.

        The expired records are counted lost only once they are gone from disk:
        a rewrite that fails (no room for the copy) raises with nothing counted
        and the original untouched, so the next attempt can still keep the
        records inside their deadline.

        Returns:
            The segment to upload, or None when nothing in it may still be uploaded.

        Raises:
            OSError: The rewritten copy could not be written.
            SegmentFormatError: A payload no longer matches its header.
        """
        now = self._wall()
        expired = [header for header in item.headers if header.consent.expires_at <= now]
        if not expired:
            return item
        keep = [
            (header, entry)
            for header, entry in zip(item.headers, item.index.records, strict=True)
            if header.consent.expires_at > now
        ]
        old = pool_bytes(item.index, item.headers)
        if not keep:
            item.path.unlink(missing_ok=True)
            self._release(item.size - old.metadata, retained=old.retained, metadata=old.metadata)
            for header in expired:
                self._loss(header, "segment_expired", LossTier.LOST)
            return None
        # The copy exists beside the original until the original is removed:
        # reserve it, so the disk never holds more than the budget.
        copy = sum(with_overhead(framed_bytes(entry)) for _, entry in keep)
        with self._lock:
            room = self._content_room(copy, retained=True)
            if room:
                self._reserve(copy, retained=False)
        if not room:
            raise OSError(errno.ENOSPC, "no budget for the copy without expired records")
        try:
            target = self._owner.segment_path(secrets.token_hex(16))
            index = rewrite_without_expired(
                item.path, target, item.index, keep, codec=self._codec, segment_format=self._format
            )
        finally:
            self._release(copy)
        for header in expired:
            self._loss(header, "segment_expired", LossTier.LOST)
        headers = [header for header, _ in keep]
        new = pool_bytes(index, headers)
        size = new.total
        self._release(
            (item.size - old.metadata) - (size - new.metadata),
            retained=old.retained - new.retained,
            metadata=old.metadata - new.metadata,
        )
        return Sealed(
            not_before=0.0,
            sequence=item.sequence,
            path=target,
            index=index,
            headers=headers,
            size=size,
            sealed_at=item.sealed_at,
            backoff=item.backoff,
        )

    def _retry(self, item: Sealed[H]) -> None:
        """Queue a failed upload again after its backoff."""
        with self._ready:
            item.not_before = self._monotonic() + item.backoff
            item.backoff = min(item.backoff * 2, RETRY_MAX_SECONDS)
            heapq.heappush(self._queue, item)
            self._ready.notify_all()

    # ------------------------------------------------------------ recovery and counting

    def _recover(self) -> None:
        """Take over what a dead writer left (:func:`recover_directory`) and charge its budget."""
        recovery = recover_directory(
            self._owner,
            source=self._settings.source,
            wall=self._wall,
            codec=self._codec,
            segment_format=self._format,
        )
        recovered = 0
        for segment in recovery.segments:
            pools = pool_bytes(segment.index, segment.headers)
            self._held += segment.size - pools.metadata
            self._metadata_held += pools.metadata
            self._retained_held += pools.retained
            sealed = (segment.path, segment.index, segment.headers, segment.size)
            self._queue.append(Sealed(0.0, next(self._sequence), *sealed, self._monotonic()))
            recovered += len(segment.headers)
        heapq.heapify(self._queue)
        # A record cut mid-write was acknowledged to the collector, so it is a
        # lost capture (its consent, and so its tier, is unreadable: ordinary).
        self._bump(lost=recovery.cut_records, recovered=recovered)
        for _ in range(recovery.cut_records):
            self._report_loss("segment_torn:lost", retained=False)

    def _bump(self, **deltas: int) -> None:
        """Add to the named counters."""
        with self._lock:
            current = self._counts.model_dump()
            for name, value in deltas.items():
                current[name] += value
            self._counts = SegmentCounts(**current)

    def _loss(self, header: H, cause: str, tier: LossTier) -> None:
        """Count one capture not stored with content, per tier, and report it."""
        if header.kind == RecordKind.DISCARD:
            return
        retained = header.consent.retention_required
        match tier:
            case LossTier.METADATA_ONLY:
                self._bump(metadata_only=1, metadata_only_retained=int(retained))
            case LossTier.LOST:
                self._bump(lost=1, lost_retained=int(retained))
        self._report_loss(f"{cause}:{tier.value}", retained=retained)

    def _report_loss(self, cause: str, *, retained: bool) -> None:
        """Hand one loss to ``on_loss``; a failing callback never affects delivery."""
        if self._on_loss is not None:
            try:
                self._on_loss(cause, retained)
            except Exception:  # noqa: BLE001 - counting must not affect delivery
                logger.warning("capture loss could not be counted", exc_info=True)

    def _log_retry(self, error: BaseException) -> None:
        """Log a failed upload at most once per interval, with the count since."""
        with self._lock:
            failures = self._retry_log.count(self._monotonic())
        if failures is None:
            return
        logger.warning(
            "capture segment upload failed; retrying",
            exc_info=error,
            extra={"operation": "capture_segment_retry", "failures_since_last_log": failures},
        )
