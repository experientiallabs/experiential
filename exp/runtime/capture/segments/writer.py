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
import hashlib
import heapq
import itertools
import logging
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import BinaryIO, Literal
from uuid import UUID

from exp.runtime.capture.segments.framing import (
    DEFAULT_SEGMENT_FORMAT,
    U32,
    U64,
    AppendResult,
    HeaderFields,
    LossFacts,
    LossTier,
    RecordKind,
    SegmentConsent,
    SegmentFile,
    SegmentFormat,
    SegmentFormatError,
    SegmentHeader,
    SegmentHeaderCodec,
    segment_key,
    write_sealed_segment,
)
from exp.runtime.capture.segments.ownership import SegmentOwner
from exp.runtime.capture.segments.writer_recovery import recover_directory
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
    pool_bytes,
    record_charge,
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
        # Segments whose seal failed while their file stayed on disk; the sealer retries them.
        self._unsealed: list[SegmentFile[H]] = []
        self._inflight = 0
        self._stopping = False
        self._closed = False
        self._retry_log = ThrottledCount(10.0)
        self._failing_since: float | None = None
        self._signaled = DropTiers()
        self._signaled_at = monotonic()
        # Segments this writer creates carry its owner tag; another live
        # writer sharing the directory never takes them (ownership module).
        self._owner = SegmentOwner(self._directory)
        self._recover()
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
        for item in pending:
            deadlines = [h.consent.expires_at for h in item.headers if h.consent.retention_required]
            if not deadlines:
                continue
            created = item.index.created_at
            if now - created >= (min(deadlines) - created) / 2:
                return False
        return True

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
        retained = consent.retention_required
        reserve = with_overhead(estimate)
        with self._lock:
            fits = self._content_room(reserve, retained=retained)
            if fits:
                self._reserve(reserve, retained=retained)
        if fits:
            try:
                self._append(header_for, write_payload, reserve, retained=retained)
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

        def header(size: int, digest: str) -> H:
            """The discard marker's header."""
            return self._codec.build(
                HeaderFields(
                    kind=RecordKind.DISCARD,
                    org_id=org_id,
                    request_id=request_id,
                    complete=None,
                    consent=consent,
                    payload_bytes=size,
                    payload_sha256=digest,
                )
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
            self._append(header, no_payload, 0, retained=False, metadata=reserve)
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
                pending_segments=len(self._queue) + self._inflight + len(self._unsealed),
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
        self.flush()
        deadline = self._monotonic() + drain_seconds
        with self._ready:
            while (self._queue or self._inflight) and self._threads:
                remaining = deadline - self._monotonic()
                if remaining <= 0:
                    break
                self._ready.wait(min(remaining, 0.5))
            self._stopping = True
            self._ready.notify_all()
            left = list(self._queue)
            unsealed, self._unsealed = self._unsealed, []
        for thread in self._threads:
            thread.join(timeout=max(drain_seconds, 1.0))
        # An unsealed segment stays on disk too: a successor reseals its whole records.
        for headers in [*(item.headers for item in left), *(s.headers for s in unsealed)]:
            for header in headers:
                self._loss(header, "segment_shutdown", LossTier.LOST)
        for segment in unsealed:
            segment.file.close()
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
        self._uploader.close()
        if self._announcer is not None:
            self._announcer.close()
        # Last: from here a successor may claim the segments left on disk.
        self._owner.release()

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

    def _append(
        self,
        header_for: Callable[[int, str], H],
        write_payload: Callable[[Callable[[bytes], object]], None],
        reserved: int,
        *,
        retained: bool,
        metadata: int = 0,
    ) -> H:
        """Append into a lane, then true the reservation up to the record's charge.

        The charge is the record's frame, its footer index entry and, for the
        record that opened the segment, the segment's fixed bytes
        (:func:`~exp.runtime.capture.segments.writer_types.pool_bytes`), so
        the footer written at seal time is already inside the budget.
        """
        try:
            lane, segment = self._take_lane()
        except BaseException:
            self._release(reserved, retained=reserved if retained else 0, metadata=metadata)
            raise
        try:
            header = segment.append(header_for, write_payload)
        except BaseException:
            self._release(reserved, retained=reserved if retained else 0, metadata=metadata)
            if not segment.entries:
                segment.discard()
                self._return_lane(lane, None)
            else:
                self._return_lane(lane, segment)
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
        if segment.size >= self._settings.seal_bytes:
            # The record is already framed: a seal failure is the sealer's to retry,
            # and the lane goes back either way.
            sealed = self._seal_or_hold(segment)
            segment = None
        self._return_lane(lane, segment)
        if sealed is not None:
            self._enqueue(sealed)
        return header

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
        empty = hashlib.sha256(b"").hexdigest()
        header = self._codec.build(
            HeaderFields(
                kind=RecordKind.METADATA_ONLY,
                org_id=org_id,
                request_id=request_id,
                complete=complete,
                consent=consent,
                payload_bytes=0,
                payload_sha256=empty,
                loss=loss,
            )
        )
        size = with_overhead(1 + U64.size + U32.size + len(self._codec.encode(header)))
        with self._lock:
            room = self._metadata_held + size <= METADATA_RESERVE_BYTES
            if room:
                self._metadata_held += size
        tier = LossTier.METADATA_ONLY
        if room:
            try:
                self._append(
                    lambda _size, _digest: header, no_payload, 0, retained=False, metadata=size
                )
            except (OSError, SegmentFormatError):
                tier = LossTier.LOST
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
        with self._lock:
            retry, self._unsealed = self._unsealed, []
        wall = self._wall()
        for segment in retry:
            if all(header.consent.expires_at <= wall for header in segment.headers):
                self._lose_unsealed(segment, "segment_expired")
            elif (sealed := self._seal_or_hold(segment)) is not None:
                self._enqueue(sealed)
        for segment in due:
            if (sealed := self._seal_or_hold(segment)) is not None:
                self._enqueue(sealed)

    def _seal_or_hold(self, segment: SegmentFile[H]) -> Sealed[H] | None:
        """Seal a segment; one whose seal fails is held for a retry, or lost if it is gone.

        Never raises: a seal failure must not stop the sealer (which would end
        all capture for the process) nor strand the lane that sealed it.
        """
        try:
            return self._seal(segment)
        except (OSError, ValueError):
            if not segment.on_disk():
                self._lose_unsealed(segment, "seal_failed")
                return None
            logger.warning(
                "capture segment could not be sealed; retrying",
                exc_info=True,
                extra={"operation": "capture_segment_seal", "row_count": len(segment.headers)},
            )
            with self._lock:
                self._unsealed.append(segment)
            return None

    def _lose_unsealed(self, segment: SegmentFile[H], cause: str) -> None:
        """Count an unsealable segment's records lost, remove it and release its budget."""
        logger.warning(
            "capture segment could not be sealed; its records are lost",
            extra={"operation": "capture_segment_seal", "row_count": len(segment.headers)},
        )
        for header in segment.headers:
            self._loss(header, cause, LossTier.LOST)
        if segment.on_disk():
            segment.path.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            segment.file.close()
        pools = pool_bytes(segment.index_so_far(), segment.headers)
        self._release(pools.content, retained=pools.retained, metadata=pools.metadata)

    def _enqueue(self, item: Sealed[H]) -> None:
        """Queue a sealed segment for upload."""
        with self._ready:
            heapq.heappush(self._queue, item)
            self._ready.notify_all()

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
        item.path.unlink(missing_ok=True)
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
        target = self._owner.segment_path(secrets.token_hex(16))
        with item.path.open("rb") as source:

            def payloads() -> Iterator[tuple[H, BinaryIO | None]]:
                """Each kept record's header and its positioned payload."""
                for header, entry in keep:
                    source.seek(entry.offset + 1 + U64.size)
                    yield header, source

            # write_sealed_segment removes its partial target on failure.
            index = write_sealed_segment(
                target,
                item.index.source,
                item.index.created_at,
                payloads(),
                codec=self._codec,
                segment_format=self._format,
            )
        item.path.unlink(missing_ok=True)
        for header in expired:
            self._loss(header, "segment_expired", LossTier.LOST)
        size = target.stat().st_size
        headers = [header for header, _ in keep]
        new = pool_bytes(index, headers)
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
        """Re-queue sealed segments a previous process left; reseal torn ones.

        The segment directory should survive a process restart (a kill, an
        out-of-memory exit, a liveness restart). An orderly
        close leaves :data:`CLEAN_SHUTDOWN_MARKER`; its absence with segments
        present means the last exit was unclean, which is logged with what was
        recovered and what was torn (a record cut mid-write is lost and counted).
        """
        marker = self._directory / CLEAN_SHUTDOWN_MARKER
        clean = marker.exists()
        marker.unlink(missing_ok=True)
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
        torn = recovery.cut_records
        # A record cut mid-write was acknowledged to the collector, so it is a
        # lost capture (its consent, and so its tier, is unreadable: ordinary).
        self._bump(lost=torn)
        for _ in range(torn):
            self._report_loss("segment_torn:lost", retained=False)
        if recovered:
            self._counts = self._counts.model_copy(update={"recovered": recovered})
        if recovered or torn:
            logger.warning(
                "Capture segments from a previous process will be uploaded"
                if clean
                else "Capture segments recovered after an unclean exit",
                extra={
                    "operation": "capture_segment_recover",
                    "row_count": recovered,
                    "torn_records_lost": torn,
                    "unclean_exit": not clean,
                },
            )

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
