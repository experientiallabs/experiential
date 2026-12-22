"""Split capture records: the collector's form for a capture too large to hold in memory.

A collector with ``CaptureSpillConfiguration`` hands a destination
``("split", skeleton, marker, parts)`` for such a capture: ``skeleton`` is the
record JSON with each large value replaced by ``{marker: index}``, and
``parts[index]`` is ``(kind, path, bytes)`` naming a file the collector keeps
until the record is acknowledged. ``kind`` is ``"json"`` (the value's exact JSON
text) or ``"frames"`` (a stream's frames, one compact JSON value per line). The
marker carries a per-record nonce, so caller content cannot forge a reference.

This module parses that tuple and answers the questions a destination asks of
it without reading part contents into memory.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import JsonValue

SPLIT_TAG: Final = "split"
_MARKER = re.compile(r"^\$experiential_capture_part_[0-9a-f]{16,64}$")
# Room kept free on the spill disk beyond what one document needs.
_DISK_HEADROOM_BYTES: Final = 512 * 1024 * 1024

type PartKind = Literal["json", "frames"]


class SplitRecordError(ValueError):
    """A split record does not match the collector's split record contract."""


class SplitDiskFullError(RuntimeError):
    """The spill disk cannot hold a document built from this record now; retry it later."""


@dataclass(frozen=True, slots=True)
class SplitPart:
    """One file the collector wrote for a split record.

    Attributes:
        kind: ``"json"`` for one value's JSON text, ``"frames"`` for stream frames.
        path: The file, removed by the collector once the record is acknowledged.
        size: The file's exact size in bytes.
    """

    kind: PartKind
    path: Path
    size: int


@dataclass(frozen=True, slots=True)
class SplitParts:
    """The marker and parts that complete one split record's skeleton.

    Attributes:
        marker: The per-record reference key.
        parts: The part files, indexed by the skeleton's references.
    """

    marker: str
    parts: tuple[SplitPart, ...]

    def reference(self, value: object) -> SplitPart | None:
        """Return the part ``value`` refers to, or ``None`` when it is content.

        Raises:
            SplitRecordError: The reference names a part the record does not carry.
        """
        if not isinstance(value, Mapping) or len(value) != 1:
            return None
        index = value.get(self.marker)
        if not isinstance(index, int) or isinstance(index, bool):
            return None
        if not 0 <= index < len(self.parts):
            msg = "split record refers to a part it does not carry"
            raise SplitRecordError(msg)
        return self.parts[index]

    @property
    def total_bytes(self) -> int:
        """Bytes of every part, the most a document built from them can add on disk."""
        return sum(part.size for part in self.parts)


def parse_split_record(raw: object) -> tuple[bytes, SplitParts] | None:
    """Return a split record's skeleton and parts, or ``None`` for a whole record.

    Raises:
        SplitRecordError: ``raw`` is a tuple but not a split record that matches the contract.
    """
    if not isinstance(raw, tuple):
        return None
    if len(raw) != 4 or raw[0] != SPLIT_TAG:
        msg = "capture record is not a split record"
        raise SplitRecordError(msg)
    _, skeleton, marker, parts = raw
    if not isinstance(skeleton, bytes) or not isinstance(marker, str) or not _MARKER.match(marker):
        msg = "split record has no valid skeleton or marker"
        raise SplitRecordError(msg)
    if not isinstance(parts, list):
        msg = "split record parts are not a list"
        raise SplitRecordError(msg)
    parsed: list[SplitPart] = []
    for part in parts:
        if (
            not isinstance(part, tuple)
            or len(part) != 3
            or part[0] not in ("json", "frames")
            or not isinstance(part[1], str)
            or not isinstance(part[2], int)
            or part[2] < 0
        ):
            msg = "split record part does not match the part contract"
            raise SplitRecordError(msg)
        kind: PartKind = "json" if part[0] == "json" else "frames"
        parsed.append(SplitPart(kind=kind, path=Path(part[1]), size=part[2]))
    return skeleton, SplitParts(marker=marker, parts=tuple(parsed))


def ensure_disk_room(directory: Path, split: SplitParts) -> None:
    """Refuse to build a document the spill disk cannot hold right now.

    A document and its compressed copy both live on disk while it uploads.

    Raises:
        SplitDiskFullError: Less free space than twice the parts plus headroom.
    """
    free = shutil.disk_usage(directory).free
    if free < 2 * split.total_bytes + _DISK_HEADROOM_BYTES:
        msg = "capture spill disk is full; the record stays queued"
        raise SplitDiskFullError(msg)


def iter_frames(path: Path) -> Iterator[JsonValue]:
    """Yield a frames part's frames one at a time.

    Raises:
        SplitRecordError: A line is not JSON.
    """
    with path.open("rb") as source:
        for line in source:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                yield json.loads(stripped)
            except ValueError as error:
                msg = "split record frames part holds a line that is not JSON"
                raise SplitRecordError(msg) from error


def response_frames_part(response: object, split: SplitParts) -> SplitPart | None:
    """Return the frames part a skeleton's streamed response refers to, if any."""
    if not isinstance(response, Mapping) or response.get("kind") != "sse":
        return None
    part = split.reference(response.get("frames"))
    return part if part is not None and part.kind == "frames" else None


def require_messages(messages: object, split: SplitParts | None) -> None:
    """Accept a message list, or a split record's reference to one.

    Raises:
        SplitRecordError: Neither a list nor a reference to a JSON part.
    """
    if isinstance(messages, list):
        return
    part = None if split is None else split.reference(messages)
    if part is None or part.kind != "json":
        msg = "capture record messages are not a list"
        raise SplitRecordError(msg)


def unlink_quietly(paths: Sequence[Path]) -> None:
    """Remove a destination's own temporary files; the collector removes its parts."""
    for path in paths:
        path.unlink(missing_ok=True)
