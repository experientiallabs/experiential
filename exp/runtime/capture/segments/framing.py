r"""The capture segment format: many records per object, framed and read back.

A segment is one immutable file holding many records. It is written by
appending to a local file and sealed with a footer that indexes every record,
so a reader finds each record's place from the tail without scanning.

Format (version 1), all integers big-endian::

    b"XSEG\x01\n"
    per record:  b"R" u64 payload_len payload u32 header_len header_json
    footer:      b"F" u32 index_len index_json u32 index_len b"XSEGEND\n"

The header follows its payload because a capture payload is a zstd frame whose
length and digest are known only once written. The record header's JSON schema
is pluggable (:class:`SegmentHeaderCodec`); :class:`SegmentRecordHeader` is the
default. Every record carries its own consent (:class:`SegmentConsent`), so a
sealed segment is self-describing after a restart.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import os
import struct
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO, Final, Literal, Protocol
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

SEGMENT_MAGIC: Final = b"XSEG\x01\n"
SEGMENT_END: Final = b"XSEGEND\n"
SEGMENT_SUFFIX: Final = ".xseg"
SEGMENT_FORMAT_VERSION: Final = 1
# Segments live under this prefix of their bucket.
SEGMENT_PREFIX: Final = "segments/"
HEADER_MAX_BYTES: Final = 64 * 1024
_INDEX_MAX_BYTES: Final = 64 * 1024 * 1024
_COPY_BYTES: Final = 1024 * 1024
U32: Final = struct.Struct(">I")
U64: Final = struct.Struct(">Q")


@dataclass(frozen=True, slots=True)
class SegmentFormat:
    """The names a deployment's segments and their notifications carry.

    The byte layout never changes with these; they label it. A deployment that
    already stores segments under other names passes those names so its
    readers keep reading what it writes.

    Attributes:
        index_format: The footer index's ``format`` value.
        raw_capture_format: The ``format`` of each capture payload's raw capture header.
        content_type: The ``Content-Type`` of an uploaded segment object.
        announcement_source: The ``eventSource`` of a writer's own announcement.
    """

    index_format: str = "exp.capture_segment"
    raw_capture_format: str = "exp.raw_capture"
    content_type: str = "application/vnd.exp.capture-segment"
    announcement_source: str = "exp:capture_segments.upload"


DEFAULT_SEGMENT_FORMAT: Final = SegmentFormat()


class SegmentFormatError(ValueError):
    """A segment, or a record written into one, breaks the format; retrying cannot help."""


class RecordKind(StrEnum):
    """What a segment record carries."""

    # One collector capture record, as a raw capture zstd frame.
    CAPTURE = "capture"
    # A normalized span batch (zstd-compressed JSON).
    SPAN_BATCH = "span_batch"
    # No content: the budget was full, or a policy kept only metadata.
    METADATA_ONLY = "metadata_only"
    # The request was settled away after its prompt was framed: drop its content.
    DISCARD = "discard"


class AppendResult(StrEnum):
    """What happened to one record handed to the writer.

    ``METADATA_ONLY`` means the content was not kept: a metadata-only stand-in
    was written, or the record was lost entirely. The writer's loss counters
    and ``on_loss`` callback say which, once per record.
    """

    STORED = "stored"
    METADATA_ONLY = "metadata_only"
    REFUSED = "refused"


class LossTier(StrEnum):
    """How much of a capture survived, for the per-tier loss counters."""

    METADATA_ONLY = "metadata_only"
    LOST = "lost"


class SegmentConsent(BaseModel):
    """Consent frozen when the request was admitted, carried by every record.

    Attributes:
        generation: The organization's erasure generation when consent was
            given; a reader drops records of an erased generation.
        zdr_routed: Always False in a segment: zero-data-retention content is never written.
        retention_required: The record must keep its content; the writer
            reserves budget for it and admission can refuse when that budget is full.
        expires_at: The upload and storage deadline; a record is never uploaded after it.
        captured_at: When the capture happened.
        store_request: The storage plan keeps the request part.
        store_response: The storage plan keeps the response part.
        api_key_id: The presenting API key, for per-key retention.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    generation: int = Field(ge=0)
    zdr_routed: bool = False
    retention_required: bool = False
    expires_at: AwareDatetime
    captured_at: AwareDatetime
    store_request: bool = True
    store_response: bool = True
    api_key_id: str | None = Field(default=None, max_length=256)


class LossFacts(BaseModel):
    """What a metadata-only record keeps about the content it could not keep.

    Attributes:
        reason: Why the content was not kept.
        original_kind: The kind of record the content would have been.
        complete: Whether the capture carried a response.
        protocol: The request's protocol, when known.
        model: The request's model, when known.
        record_bytes: Bytes of the record JSON (a split record's skeleton).
        parts_bytes: Bytes of a split record's disk parts.
        record_sha256: SHA-256 of the record JSON (never of spilled parts,
            which would mean reading them from disk under pressure).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    reason: str = Field(min_length=1, max_length=64)
    original_kind: Literal["capture", "span_batch"]
    complete: bool | None = None
    protocol: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, max_length=256)
    record_bytes: int = Field(ge=0)
    parts_bytes: int = Field(default=0, ge=0)
    record_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class OmittedPart(BaseModel):
    """Sizes and digest of a part a storage plan forbade storing, never its content.

    Attributes:
        part: Which part was left out.
        bytes: Its size.
        sha256: Its digest.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    part: Literal["request", "response"]
    bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def header_shape_error(
    kind: RecordKind,
    consent: SegmentConsent,
    *,
    request_id: str | None,
    complete: bool | None,
    loss: LossFacts | None,
    payload_bytes: int,
) -> str | None:
    """Why a record header's facts do not fit its kind, or None when they do.

    Each kind carries exactly the facts it needs; zero-data-retention content
    is never written. Every header schema applies this one rule.
    """
    if consent.zdr_routed:
        return "a zero-data-retention record is never written to a segment"
    match kind:
        case RecordKind.CAPTURE:
            ok = request_id is not None and complete is not None
            ok = ok and loss is None and payload_bytes > 0
        case RecordKind.SPAN_BATCH:
            ok = loss is None and payload_bytes > 0
        case RecordKind.METADATA_ONLY:
            ok = loss is not None and payload_bytes == 0
        case RecordKind.DISCARD:
            ok = request_id is not None and loss is None and payload_bytes == 0
    return None if ok else f"segment record header does not match kind {kind}"


class SegmentHeader(Protocol):
    """What the writer and readers need of any record header schema."""

    @property
    def kind(self) -> RecordKind:
        """What the record carries."""
        ...

    @property
    def org_id(self) -> UUID:
        """The organization the record belongs to."""
        ...

    @property
    def consent(self) -> SegmentConsent:
        """The record's frozen consent."""
        ...

    @property
    def payload_bytes(self) -> int:
        """Bytes of the record's payload."""
        ...

    @property
    def payload_sha256(self) -> str:
        """SHA-256 of the record's payload, hex."""
        ...


@dataclass(frozen=True, slots=True)
class HeaderFields:
    """The facts the writer itself decides for a record it builds.

    Attributes:
        kind: What the record carries.
        org_id: The organization.
        request_id: The request, when the record has one.
        complete: Whether a capture carried a response.
        consent: The record's frozen consent.
        payload_bytes: Bytes of the payload.
        payload_sha256: SHA-256 of the payload, hex.
        loss: What a metadata-only record keeps.
    """

    kind: RecordKind
    org_id: UUID
    request_id: str | None
    complete: bool | None
    consent: SegmentConsent
    payload_bytes: int
    payload_sha256: str
    loss: LossFacts | None = None


class SegmentHeaderCodec[H: SegmentHeader](Protocol):
    """Encodes, decodes and builds one header schema's records."""

    def encode(self, header: H) -> bytes:
        """The header's JSON bytes as written after its payload."""
        ...

    def decode(self, data: bytes) -> H:
        """Validate header JSON; raise ``ValueError`` when it does not match."""
        ...

    def build(self, fields: HeaderFields) -> H:
        """A header for a record the writer builds itself (span batch, metadata only, discard)."""
        ...


class SegmentRecordHeader(BaseModel):
    """The default record header written after every record's payload.

    Attributes:
        kind: What the record carries.
        org_id: The organization.
        request_id: The request, when the record has one.
        complete: Whether a capture carried a response.
        consent: The record's frozen consent.
        loss: What a metadata-only record keeps.
        omitted: Parts the storage plan left out, dropped before this record was
            written: the segment never holds their content.
        payload_bytes: Bytes of the payload.
        payload_sha256: SHA-256 of the payload, hex.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    kind: RecordKind
    org_id: UUID
    request_id: str | None = Field(default=None, min_length=1, max_length=256)
    complete: bool | None = None
    consent: SegmentConsent
    loss: LossFacts | None = None
    omitted: tuple[OmittedPart, ...] = ()
    payload_bytes: int = Field(ge=0)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _shape(self) -> SegmentRecordHeader:
        """Apply :func:`header_shape_error`."""
        error = header_shape_error(
            self.kind,
            self.consent,
            request_id=self.request_id,
            complete=self.complete,
            loss=self.loss,
            payload_bytes=self.payload_bytes,
        )
        if error is not None:
            raise ValueError(error)
        return self


class DefaultHeaderCodec:
    """The :class:`SegmentHeaderCodec` of :class:`SegmentRecordHeader`."""

    def encode(self, header: SegmentRecordHeader) -> bytes:
        """Compact JSON without unset optional facts."""
        return header.model_dump_json(exclude_none=True).encode()

    def decode(self, data: bytes) -> SegmentRecordHeader:
        """Validate header JSON."""
        return SegmentRecordHeader.model_validate_json(data)

    def build(self, fields: HeaderFields) -> SegmentRecordHeader:
        """A header from the writer's facts."""
        return SegmentRecordHeader(
            kind=fields.kind,
            org_id=fields.org_id,
            request_id=fields.request_id,
            complete=fields.complete,
            consent=fields.consent,
            loss=fields.loss,
            payload_bytes=fields.payload_bytes,
            payload_sha256=fields.payload_sha256,
        )


DEFAULT_HEADER_CODEC: Final = DefaultHeaderCodec()


class SegmentIndexEntry(BaseModel):
    """One record's place in its segment.

    Attributes:
        offset: Absolute offset of the record's ``R`` marker.
        payload_bytes: Bytes of its payload.
        header_bytes: Bytes of its header JSON.
        org_id: Its organization (erasure reads this without the headers).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    offset: int = Field(ge=len(SEGMENT_MAGIC))
    payload_bytes: int = Field(ge=0)
    header_bytes: int = Field(gt=0, le=HEADER_MAX_BYTES)
    org_id: UUID


class SegmentIndex(BaseModel):
    """The footer: the segment's identity and every record's place.

    Attributes:
        format: The format name (:attr:`SegmentFormat.index_format`).
        version: Always 1.
        segment_id: The segment's random identity, also its file name.
        source: The writer that produced it, the leading part of its key.
        created_at: When its file was opened.
        records: Every record's place, in order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    format: str = Field(pattern=r"^[a-z][a-z0-9_.:-]{0,63}$")
    version: Literal[1] = 1
    segment_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    source: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,62}$")
    created_at: AwareDatetime
    records: tuple[SegmentIndexEntry, ...]


@dataclass(frozen=True, slots=True)
class SegmentRecord[H: SegmentHeader]:
    """One record read back: its header and where its payload lies.

    Attributes:
        header: The validated header.
        entry: Its index entry.
    """

    header: H
    entry: SegmentIndexEntry

    @property
    def payload_offset(self) -> int:
        """Absolute offset of the payload's first byte."""
        return self.entry.offset + 1 + U64.size


def segment_key(index: SegmentIndex) -> str:
    """The object key of a sealed segment: per source, hour-partitioned, unique.

    The source leads so a bucket policy can grant each writer its own prefix.
    """
    at = index.created_at.astimezone(UTC)
    return f"{SEGMENT_PREFIX}{index.source}/{at:%Y/%m/%d/%H}/{index.segment_id}{SEGMENT_SUFFIX}"


def framed_bytes(entry: SegmentIndexEntry) -> int:
    """On-disk bytes of one record, framing included."""
    return 1 + U64.size + entry.payload_bytes + U32.size + entry.header_bytes


def encode_header[H: SegmentHeader](codec: SegmentHeaderCodec[H], header: H) -> bytes:
    """The header's JSON bytes, refused above 64 KiB.

    Raises:
        SegmentFormatError: The header is larger than 64 KiB.
    """
    line = codec.encode(header)
    if len(line) > HEADER_MAX_BYTES:
        msg = "segment record header exceeds 64 KiB"
        raise SegmentFormatError(msg)
    return line


# ---------------------------------------------------------------- writing


class SegmentFile[H: SegmentHeader]:
    """One segment file being appended to; the caller serializes access.

    Attributes:
        path: The file; its stem is the segment id.
        segment_id: The segment's identity.
        source: The writer's source name.
        created_at: When the file was opened (wall clock).
        opened: When the file was opened (the writer's monotonic clock).
        entries: Index entries of the records written so far.
        headers: Headers of the records written so far.
        file: The open file.
        size: Bytes written so far.
    """

    def __init__(
        self,
        path: Path,
        source: str,
        created_at: datetime,
        codec: SegmentHeaderCodec[H],
        segment_format: SegmentFormat,
        opened: float = 0.0,
    ) -> None:
        """Create the file, lock it and write the magic.

        Raises:
            OSError: The file exists or cannot be created or locked.
        """
        self.path = path
        self.segment_id = segment_id_of(path)
        self.source = source
        self.created_at = created_at
        self.opened = opened
        self._codec = codec
        self._format = segment_format
        self.entries: list[SegmentIndexEntry] = []
        self.headers: list[H] = []
        self.file: BinaryIO = path.open("xb")
        # Held until the file is sealed and closed: another process recovering
        # "a predecessor's leftovers" in the same directory skips a locked file
        # instead of resealing and deleting a segment still being written.
        try:
            fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not self.on_disk():
                # Claimed between create and lock: the path names another file now.
                msg = f"segment {self.segment_id} was taken before it was locked"
                raise FileNotFoundError(msg)
        except BaseException:
            self.file.close()
            raise
        self.file.write(SEGMENT_MAGIC)
        self.size = len(SEGMENT_MAGIC)

    def append(
        self,
        header_for: Callable[[int, str], H],
        write_payload: Callable[[Callable[[bytes], object]], None],
    ) -> H:
        """Write one record; on any failure truncate back so the file stays whole.

        Args:
            header_for: Builds the header from the payload's size and digest.
            write_payload: Writes the payload through the callable it is given.
        """
        start = self.size
        digest = hashlib.sha256()
        written = 0

        def write(data: bytes) -> None:
            """Write and hash one piece of payload."""
            nonlocal written
            if data:
                self.file.write(data)
                digest.update(data)
                written += len(data)

        try:
            self.file.write(b"R" + U64.pack(0))
            write_payload(write)
            header = header_for(written, digest.hexdigest())
            line = encode_header(self._codec, header)
            self.file.write(U32.pack(len(line)) + line)
            end = self.file.tell()
            self.file.seek(start + 1)
            self.file.write(U64.pack(written))
            self.file.seek(end)
        except BaseException:
            self.file.seek(start)
            self.file.truncate(start)
            raise
        self.size = end
        self.entries.append(
            SegmentIndexEntry(
                offset=start, payload_bytes=written, header_bytes=len(line), org_id=header.org_id
            )
        )
        self.headers.append(header)
        return header

    def fixed_bytes(self) -> int:
        """This segment's bytes that belong to no record (:func:`segment_fixed_bytes`)."""
        return segment_fixed_bytes(self.index_so_far())

    def index_so_far(self) -> SegmentIndex:
        """The footer this segment would carry if sealed now."""
        return SegmentIndex(
            format=self._format.index_format,
            segment_id=self.segment_id,
            source=self.source,
            created_at=self.created_at,
            records=tuple(self.entries),
        )

    def on_disk(self) -> bool:
        """Whether the file is still open and its path still names it. Never raises."""
        try:
            if self.file.closed:
                return False
            named = os.stat(self.path)
            opened = os.fstat(self.file.fileno())
        except (OSError, ValueError):
            return False
        return (named.st_dev, named.st_ino) == (opened.st_dev, opened.st_ino)

    def seal(self) -> SegmentIndex:
        """Write the footer, fsync and close; the file is then immutable.

        Raises:
            OSError: The footer could not be written, or the file is no longer at its path.
        """
        if not self.on_disk():
            msg = f"segment {self.segment_id} is no longer on disk"
            raise FileNotFoundError(msg)
        index = self.index_so_far()
        body = index.model_dump_json().encode()
        # The footer follows the last whole record, even if a failed append
        # could not cut its partial bytes back.
        self.file.seek(self.size)
        self.file.truncate(self.size)
        self.file.write(b"F" + U32.pack(len(body)) + body + U32.pack(len(body)) + SEGMENT_END)
        self.file.flush()
        os.fsync(self.file.fileno())
        end = self.file.tell()
        self.file.close()
        self.size = end
        return index

    def discard(self) -> None:
        """Close and delete an empty segment (best effort; never raises ``OSError``)."""
        with contextlib.suppress(OSError):
            self.file.close()
        with contextlib.suppress(OSError):
            self.path.unlink(missing_ok=True)


def segment_id_of(path: Path) -> str:
    """The segment id a segment file's name carries (the part before its first dot).

    A writer may add its own tag between the id and the suffix
    (``<id>.<tag>.xseg``); the id alone names the segment.
    """
    return path.name.split(".", 1)[0]


def index_entry_bytes(entry: SegmentIndexEntry) -> int:
    """Footer bytes one record's index entry adds, its separating comma included."""
    return len(entry.model_dump_json()) + 1


def segment_fixed_bytes(index: SegmentIndex) -> int:
    """A sealed segment's bytes that belong to no record: magic, footer frame, index skeleton.

    A sealed segment of at least one record is exactly this plus, per record,
    :func:`framed_bytes` and :func:`index_entry_bytes`.
    """
    skeleton = len(index.model_copy(update={"records": ()}).model_dump_json())
    # The skeleton's "[]" holds the entries; n entries add n - 1 commas, one
    # fewer than index_entry_bytes counts.
    return len(SEGMENT_MAGIC) + 1 + 2 * U32.size + len(SEGMENT_END) + skeleton - 1


def write_sealed_segment[H: SegmentHeader](
    path: Path,
    source: str,
    created_at: datetime,
    records: Iterator[tuple[H, BinaryIO | None]],
    *,
    codec: SegmentHeaderCodec[H],
    segment_format: SegmentFormat = DEFAULT_SEGMENT_FORMAT,
) -> SegmentIndex:
    """Write a new sealed segment from existing headers and payload streams.

    Used to compact a segment (drop expired records) and to rewrite a segment
    without one organization's records. Payload bytes are copied as they are;
    each header's digest is checked against the copy.

    Raises:
        SegmentFormatError: A payload does not match its header.
    """
    target = SegmentFile(path, source, created_at, codec, segment_format)
    try:
        for header, payload in records:
            target.append(_SameHeader(header), _PayloadCopy(header.payload_bytes, payload))
        return target.seal()
    except BaseException:
        target.discard()
        raise


def _short_payload() -> SegmentFormatError:
    """The error for a payload stream that ended before its declared size."""
    return SegmentFormatError("segment payload ended early")


@dataclass(frozen=True, slots=True)
class _PayloadCopy:
    """Copy exactly ``size`` payload bytes from an already positioned stream.

    Attributes:
        size: Bytes to copy.
        source: The positioned stream; None for a record without payload.
    """

    size: int
    source: BinaryIO | None

    def __call__(self, write: Callable[[bytes], object]) -> None:
        """Copy the payload in bounded chunks."""
        left = self.size
        while left and self.source is not None:
            chunk = self.source.read(min(_COPY_BYTES, left))
            if not chunk:
                raise _short_payload()
            write(chunk)
            left -= len(chunk)
        if left:
            raise _short_payload()


@dataclass(frozen=True, slots=True)
class _SameHeader[H: SegmentHeader]:
    """Reuse a header after checking the copied payload against it.

    Attributes:
        header: The header to reuse.
    """

    header: H

    def __call__(self, size: int, digest: str) -> H:
        """Return the header when the copy matches it."""
        if size != self.header.payload_bytes or digest != self.header.payload_sha256:
            msg = "segment payload does not match its header"
            raise SegmentFormatError(msg)
        return self.header


# ---------------------------------------------------------------- reading


class RangeSource(Protocol):
    """Random access to a segment's bytes (a local file or an object store range)."""

    def size(self) -> int:
        """Total bytes."""
        ...

    def read(self, offset: int, length: int) -> bytes:
        """Exactly ``length`` bytes from ``offset``."""
        ...


class FileRange:
    """A local segment file as a :class:`RangeSource`."""

    def __init__(self, file: BinaryIO) -> None:
        """Wrap an open binary file."""
        self._file = file

    def size(self) -> int:
        """Total bytes."""
        self._file.seek(0, io.SEEK_END)
        return self._file.tell()

    def read(self, offset: int, length: int) -> bytes:
        """Exactly ``length`` bytes from ``offset``.

        Raises:
            SegmentFormatError: The file is shorter than that.
        """
        self._file.seek(offset)
        data = self._file.read(length)
        if len(data) != length:
            msg = "segment is shorter than its index declares"
            raise SegmentFormatError(msg)
        return data


def read_segment_index(
    source: RangeSource, *, segment_format: SegmentFormat = DEFAULT_SEGMENT_FORMAT
) -> SegmentIndex:
    """Read and validate a sealed segment's footer from its tail.

    Raises:
        SegmentFormatError: The object is not a whole, sealed version 1 segment
            of this format.
    """
    size = source.size()
    tail = U32.size + len(SEGMENT_END)
    if size < len(SEGMENT_MAGIC) + 1 + 2 * U32.size + len(SEGMENT_END):
        msg = "segment is too short to be sealed"
        raise SegmentFormatError(msg)
    if source.read(0, len(SEGMENT_MAGIC)) != SEGMENT_MAGIC:
        msg = "segment does not open with the version 1 magic"
        raise SegmentFormatError(msg)
    end = source.read(size - tail, tail)
    if end[U32.size :] != SEGMENT_END:
        msg = "segment is not sealed"
        raise SegmentFormatError(msg)
    (length,) = U32.unpack(end[: U32.size])
    if length > _INDEX_MAX_BYTES or length + 1 + U32.size + tail > size:
        msg = "segment index length is out of bounds"
        raise SegmentFormatError(msg)
    start = size - tail - length - U32.size - 1
    head = source.read(start, 1 + U32.size)
    if head[:1] != b"F" or U32.unpack(head[1:])[0] != length:
        msg = "segment footer is malformed"
        raise SegmentFormatError(msg)
    try:
        index = SegmentIndex.model_validate_json(source.read(start + 1 + U32.size, length))
    except ValueError as error:
        msg = "segment index does not match version 1"
        raise SegmentFormatError(msg) from error
    if index.format != segment_format.index_format:
        msg = "segment index does not match version 1"
        raise SegmentFormatError(msg)
    previous = len(SEGMENT_MAGIC)
    for entry in index.records:
        if entry.offset != previous:
            msg = "segment index entries are not contiguous"
            raise SegmentFormatError(msg)
        previous = entry.offset + framed_bytes(entry)
    if previous != start:
        msg = "segment index does not cover the segment"
        raise SegmentFormatError(msg)
    return index


def read_record_header[H: SegmentHeader](
    source: RangeSource, entry: SegmentIndexEntry, *, codec: SegmentHeaderCodec[H]
) -> SegmentRecord[H]:
    """Read one record's header through its index entry.

    Raises:
        SegmentFormatError: The record does not match its index entry.
    """
    marker = source.read(entry.offset, 1 + U64.size)
    if marker[:1] != b"R" or U64.unpack(marker[1:])[0] != entry.payload_bytes:
        msg = "segment record does not match its index entry"
        raise SegmentFormatError(msg)
    after = entry.offset + 1 + U64.size + entry.payload_bytes
    raw = source.read(after, U32.size + entry.header_bytes)
    if U32.unpack(raw[: U32.size])[0] != entry.header_bytes:
        msg = "segment record header length does not match its index entry"
        raise SegmentFormatError(msg)
    try:
        header = codec.decode(raw[U32.size :])
    except ValueError as error:
        msg = "segment record header does not match version 1"
        raise SegmentFormatError(msg) from error
    if header.org_id != entry.org_id or header.payload_bytes != entry.payload_bytes:
        msg = "segment record header disagrees with its index entry"
        raise SegmentFormatError(msg)
    return SegmentRecord(header, entry)


def iter_segment_records[H: SegmentHeader](
    source: RangeSource,
    *,
    codec: SegmentHeaderCodec[H],
    segment_format: SegmentFormat = DEFAULT_SEGMENT_FORMAT,
) -> Iterator[SegmentRecord[H]]:
    """Every record of a sealed segment, in order, headers validated.

    Raises:
        SegmentFormatError: The segment or one of its records is malformed.
    """
    index = read_segment_index(source, segment_format=segment_format)
    for entry in index.records:
        yield read_record_header(source, entry, codec=codec)


def recover_torn_segment[H: SegmentHeader](
    path: Path, *, codec: SegmentHeaderCodec[H]
) -> Iterator[tuple[H, int]]:
    """Scan an unsealed segment and yield each whole record's header and payload offset.

    A process that died mid-append leaves a partial last record; the scan stops
    at the first record that does not parse, which is always the torn tail.
    """
    with path.open("rb") as file:
        if file.read(len(SEGMENT_MAGIC)) != SEGMENT_MAGIC:
            return
        offset = len(SEGMENT_MAGIC)
        size = path.stat().st_size
        while offset + 1 + U64.size <= size:
            file.seek(offset)
            marker = file.read(1 + U64.size)
            if marker[:1] != b"R":
                return
            (payload,) = U64.unpack(marker[1:])
            header_at = offset + 1 + U64.size + payload
            if header_at + U32.size > size:
                return
            file.seek(header_at)
            (length,) = U32.unpack(file.read(U32.size))
            if length > HEADER_MAX_BYTES or header_at + U32.size + length > size:
                return
            try:
                header = codec.decode(file.read(length))
            except ValueError:
                return
            if header.payload_bytes != payload:
                return
            yield header, offset + 1 + U64.size
            offset = header_at + U32.size + length


def segment_announcement(
    key: str, size: int, at: datetime, *, source: str = DEFAULT_SEGMENT_FORMAT.announcement_source
) -> str:
    """An S3-shaped object-created notification for one uploaded segment.

    A consumer reads a store's own notifications and a writer's announcements
    through one parser; ``source`` tells them apart.
    """
    return json.dumps(
        {
            "Records": [
                {
                    "eventSource": source,
                    "eventTime": at.astimezone(UTC).isoformat().replace("+00:00", "Z"),
                    "s3": {"object": {"key": key, "size": size}},
                }
            ]
        }
    )
