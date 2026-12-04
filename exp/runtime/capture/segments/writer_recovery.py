"""Recovery of capture segments a previous process left on disk."""

from __future__ import annotations

import logging
import secrets
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

from exp.runtime.capture.segments.framing import (
    SEGMENT_MAGIC,
    SEGMENT_SUFFIX,
    U32,
    U64,
    SegmentFormat,
    SegmentHeader,
    SegmentHeaderCodec,
    encode_header,
    recover_torn_segment,
    write_sealed_segment,
)

logger = logging.getLogger(__name__)


def reseal_torn_segment[H: SegmentHeader](
    path: Path,
    *,
    directory: Path,
    source: str,
    wall: Callable[[], datetime],
    codec: SegmentHeaderCodec[H],
    segment_format: SegmentFormat,
) -> tuple[Path | None, bool]:
    """Write a sealed copy of a torn segment's whole records and delete the torn file.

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
    cut = path.stat().st_size > whole_bytes
    if not whole:
        path.unlink(missing_ok=True)
        return None, cut
    target = directory / f"{secrets.token_hex(16)}{SEGMENT_SUFFIX}"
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
