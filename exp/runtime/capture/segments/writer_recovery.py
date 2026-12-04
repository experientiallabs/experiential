"""Recovery of capture segments a previous process left on disk."""

from __future__ import annotations

import contextlib
import logging
import secrets
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

from exp.runtime.capture.segments.framing import (
    SEGMENT_MAGIC,
    SEGMENT_SUFFIX,
    U32,
    U64,
    FileRange,
    SegmentFormat,
    SegmentFormatError,
    SegmentHeader,
    SegmentHeaderCodec,
    SegmentIndex,
    SegmentIndexEntry,
    encode_header,
    read_record_header,
    read_segment_index,
    recover_torn_segment,
    write_sealed_segment,
)
from exp.runtime.capture.segments.ownership import SegmentOwner
from exp.runtime.capture.segments.writer_types import CLEAN_SHUTDOWN_MARKER

logger = logging.getLogger(__name__)


def reseal_torn_segment[H: SegmentHeader](
    path: Path,
    *,
    target: Path,
    source: str,
    wall: Callable[[], datetime],
    codec: SegmentHeaderCodec[H],
    segment_format: SegmentFormat,
) -> tuple[Path | None, bool]:
    """Write a sealed copy of a torn segment's whole records and delete the torn file.

    Args:
        path: The torn segment.
        target: Where the sealed copy goes.
        source: The writer's source name.
        wall: Wall clock (the copy's creation time).
        codec: The record header schema's codec.
        segment_format: The names segments carry.

    Returns:
        The sealed copy's path (None when nothing whole survived or the file
        was unreadable) and whether a record was cut mid-write, which the
        caller counts as a lost capture.
    """
    try:
        whole = list(recover_torn_segment(path, codec=codec))
    except OSError:
        logger.warning("torn capture segment could not be read; removed", exc_info=True)
        path.unlink(missing_ok=True)
        return None, False
    whole_bytes = len(SEGMENT_MAGIC) + sum(
        1 + U64.size + header.payload_bytes + U32.size + len(encode_header(codec, header))
        for header, _ in whole
    )
    cut = _cut_record_follows(path, whole_bytes)
    if not whole:
        path.unlink(missing_ok=True)
        return None, cut
    with path.open("rb") as handle:

        def payloads() -> Iterator[tuple[H, BinaryIO | None]]:
            """Each whole record's header and its positioned payload."""
            for header, offset in whole:
                handle.seek(offset)
                yield header, handle

        write_sealed_segment(
            target, source, wall(), payloads(), codec=codec, segment_format=segment_format
        )
    path.unlink(missing_ok=True)
    return target, cut


def _cut_record_follows(path: Path, whole_bytes: int) -> bool:
    """Whether bytes after the whole records are a record cut mid-write.

    A process that died while writing the footer leaves a partial ``F``
    frame after records that are all whole: nothing was lost.
    """
    with path.open("rb") as handle:
        handle.seek(whole_bytes)
        trailing = handle.read(1)
    return trailing not in (b"", b"F")


def rewrite_without_expired[H: SegmentHeader](
    path: Path,
    target: Path,
    index: SegmentIndex,
    keep: list[tuple[H, SegmentIndexEntry]],
    *,
    codec: SegmentHeaderCodec[H],
    segment_format: SegmentFormat,
) -> SegmentIndex:
    """Write a sealed copy of ``path`` holding only ``keep`` at ``target``, then remove ``path``.

    Raises:
        OSError: The copy could not be written or the original removed (the
            original then stays the one copy and the copy is removed).
        SegmentFormatError: A payload no longer matches its header.
    """
    with path.open("rb") as source:

        def payloads() -> Iterator[tuple[H, BinaryIO | None]]:
            """Each kept record's header and its positioned payload."""
            for header, entry in keep:
                source.seek(entry.offset + 1 + U64.size)
                yield header, source

        # write_sealed_segment removes its partial target on failure.
        rewritten = write_sealed_segment(
            target,
            index.source,
            index.created_at,
            payloads(),
            codec=codec,
            segment_format=segment_format,
        )
    try:
        path.unlink(missing_ok=True)
    except OSError:
        with contextlib.suppress(OSError):
            target.unlink(missing_ok=True)
        raise
    return rewritten


@dataclass(frozen=True, slots=True)
class RecoveredSegment[H: SegmentHeader]:
    """A sealed segment a start found and now owns.

    Attributes:
        path: The sealed file, named for the new owner.
        index: Its footer.
        headers: Its record headers, in order.
        size: Its size.
    """

    path: Path
    index: SegmentIndex
    headers: list[H]
    size: int


@dataclass(slots=True)
class Recovery[H: SegmentHeader]:
    """What a start recovered from its segment directory.

    Attributes:
        segments: Sealed segments to upload, in file-name order.
        cut_records: Torn segments whose last record was cut mid-write.
        clean: Whether the last exit left the clean-shutdown marker.
    """

    segments: list[RecoveredSegment[H]] = field(default_factory=list)
    cut_records: int = 0
    clean: bool = True


def read_sealed[H: SegmentHeader](
    file: BinaryIO, *, codec: SegmentHeaderCodec[H], segment_format: SegmentFormat
) -> tuple[SegmentIndex, list[H]]:
    """A sealed segment's index and headers.

    Raises:
        SegmentFormatError: The file is not a whole sealed segment.
    """
    index = read_segment_index(FileRange(file), segment_format=segment_format)
    headers = [
        read_record_header(FileRange(file), entry, codec=codec).header for entry in index.records
    ]
    return index, headers


def recover_directory[H: SegmentHeader](
    owner: SegmentOwner,
    *,
    source: str,
    wall: Callable[[], datetime],
    codec: SegmentHeaderCodec[H],
    segment_format: SegmentFormat,
) -> Recovery[H]:
    """Claim every segment a dead writer left in ``owner``'s directory; reseal torn ones.

    A file another live writer owns is never touched (:class:`SegmentOwner`).
    The directory should survive a process restart (a kill, an out-of-memory
    exit, a liveness restart). An orderly close leaves
    :data:`~exp.runtime.capture.segments.writer_types.CLEAN_SHUTDOWN_MARKER`;
    its absence with segments present means the last exit was unclean, which
    is logged with what was recovered and what was torn.
    """
    marker = owner.directory / CLEAN_SHUTDOWN_MARKER
    recovery: Recovery[H] = Recovery(clean=marker.exists())
    marker.unlink(missing_ok=True)
    for path in sorted(owner.directory.glob(f"*{SEGMENT_SUFFIX}")):
        claimed = owner.claim(path)
        if claimed is None:
            continue
        try:
            with claimed.open("rb") as file:
                index, headers = read_sealed(file, codec=codec, segment_format=segment_format)
        except (OSError, SegmentFormatError):
            resealed, cut = reseal_torn_segment(
                claimed,
                target=owner.segment_path(secrets.token_hex(16)),
                source=source,
                wall=wall,
                codec=codec,
                segment_format=segment_format,
            )
            recovery.cut_records += int(cut)
            if resealed is None:
                continue
            claimed = resealed
            with claimed.open("rb") as file:
                index, headers = read_sealed(file, codec=codec, segment_format=segment_format)
        if not index.records:
            claimed.unlink(missing_ok=True)
            continue
        recovery.segments.append(RecoveredSegment(claimed, index, headers, claimed.stat().st_size))
    owner.remove_dead_owner_files()
    recovered = sum(len(segment.headers) for segment in recovery.segments)
    if recovered or recovery.cut_records:
        logger.warning(
            "Capture segments from a previous process will be uploaded"
            if recovery.clean
            else "Capture segments recovered after an unclean exit",
            extra={
                "operation": "capture_segment_recover",
                "row_count": recovered,
                "torn_records_lost": recovery.cut_records,
                "unclean_exit": not recovery.clean,
            },
        )
    return recovery
