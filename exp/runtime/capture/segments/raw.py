"""Raw capture frames: one collector capture record carried byte for byte.

Body: one zstd frame (level 3, 4 MiB window, checksum, no declared size) of a
header line (compact JSON and a newline, at most 64 KiB), ``record_bytes`` of
record JSON or split skeleton, then each split part's exact bytes. The reader
checks every declared size against what arrives, the window bounds codec memory,
and the checksum proves the frame arrived whole; parts stream through bounded
buffers both ways, so an object's size costs disk, never memory.
"""

from __future__ import annotations

import json
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Final, Literal, Self
from uuid import UUID

import zstandard
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from exp.runtime.capture.segments.records import (
    RECORD_MAX_BYTES,
    CaptureRecord,
    CaptureRecordError,
    OrganizationResolver,
    RawCaptureRecord,
    organization_uuid,
    parse_capture_record,
)
from exp.runtime.capture.segments.split_records import SplitParts, unlink_quietly

RAW_CAPTURE_VERSION: Final = 1
# The header's format name. A deployment that already stores frames under
# another name passes it to the writer and the readers.
RAW_CAPTURE_FORMAT: Final = "exp.raw_capture"

# The header line, newline included: far above a real header, small enough to
# hold whole before it is parsed.
_HEADER_MAX_BYTES: Final = 64 * 1024
_WINDOW_LOG: Final = 22
_COPY_BYTES: Final = 1024 * 1024
# The reader pulls compressed input 64 KiB at a time but feeds the decompressor
# 256 bytes per call: zstd's densest block (RLE) turns 4 bytes into 128 KiB, so
# one call yields at most about 8 MiB.
_SOURCE_READ_BYTES: Final = 64 * 1024
_FEED_BYTES: Final = 256


class RawCaptureError(ValueError):
    """A raw capture, or a record written as one, breaks the format; retrying cannot help."""


class RawCapturePart(BaseModel):
    """One split part's kind and exact size, as the header declares it.

    Attributes:
        kind: ``"json"`` or ``"frames"``, as the split record names it.
        bytes: The part's exact size.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    kind: Literal["json", "frames"]
    bytes: int = Field(ge=0)


class RawCaptureHeader(BaseModel):
    """The header line that opens every raw capture.

    Attributes:
        format: The frame format's name (:data:`RAW_CAPTURE_FORMAT` unless the
            writer was given another).
        version: Always 1.
        request_id: The captured request.
        org_id: The organization the record was captured under.
        complete: Whether the record carries the response.
        payload: ``"record"`` for whole record JSON, ``"split"`` for a skeleton and parts.
        record_bytes: Bytes of the record JSON or skeleton that follow the header.
        marker: A split record's reference key; None for a whole record.
        parts: A split record's parts in order; None for a whole record.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    format: str = Field(pattern=r"^[a-z][a-z0-9_.:-]{0,63}$")
    version: Literal[1]
    request_id: str = Field(min_length=1)
    org_id: UUID
    complete: bool
    payload: Literal["record", "split"]
    record_bytes: int = Field(ge=0, le=RECORD_MAX_BYTES)
    marker: str | None = Field(default=None, min_length=1)
    parts: tuple[RawCapturePart, ...] | None = None

    @model_validator(mode="after")
    def _payload_shape(self) -> Self:
        """A split payload names its marker and parts; a whole record names neither."""
        split = self.payload == "split"
        if split != (self.marker is not None) or split != (self.parts is not None):
            msg = "raw capture header payload does not match its marker and parts"
            raise ValueError(msg)
        return self


@dataclass(frozen=True, slots=True)
class RawCaptureSource:
    """One collector record, without its decoded JSON: the frame carries the collector's bytes.

    Attributes:
        request_id: The captured request.
        org_id: The organization the record was captured under.
        complete: Whether the record carries the response.
        record: The record JSON, or a split record's skeleton, exactly as delivered.
        split: A split record's parts; None for a whole record.
        protocol: Content-free fact a metadata-only stand-in keeps.
        model: Content-free fact a metadata-only stand-in keeps.
        captured_at: The record's own capture time when it states one as text.
    """

    request_id: str
    org_id: UUID
    complete: bool
    record: bytes
    split: SplitParts | None
    protocol: str | None = None
    model: str | None = None
    captured_at: str | None = None

    @classmethod
    def parse(
        cls, raw: RawCaptureRecord, *, organization: OrganizationResolver = organization_uuid
    ) -> RawCaptureSource:
        """Parse one collector record.

        Raises:
            CaptureRecordError: The record breaks the record contract.
        """
        return cls.from_capture(raw, parse_capture_record(raw, organization=organization))

    @classmethod
    def from_capture(cls, raw: RawCaptureRecord, capture: CaptureRecord) -> RawCaptureSource:
        """The source of a record the caller already parsed (``parse_capture_record``).

        Parsing a record is a ``json.loads`` of up to 1 MiB that holds the GIL;
        a caller that needs the parsed record too parses once.

        Raises:
            CaptureRecordError: The delivered record is neither text nor a split record.
        """
        record = raw[1] if isinstance(raw, tuple) else raw
        if isinstance(record, str):
            record = record.encode("utf-8")
        if not isinstance(record, bytes):
            msg = "capture record is not JSON"
            raise CaptureRecordError(msg)
        request = capture.record.get("request")
        model = request.get("model_id") if isinstance(request, dict) else None
        captured_at = capture.record.get("captured_at")
        return cls(
            capture.request_id,
            capture.org_id,
            capture.complete,
            record,
            capture.split,
            protocol=capture.protocol,
            model=model if isinstance(model, str) else None,
            captured_at=captured_at if isinstance(captured_at, str) else None,
        )


@dataclass(frozen=True, slots=True)
class RawCapture:
    """One raw capture read back.

    Attributes:
        header: The validated header line.
        record: The record JSON, or a split record naming part files the caller removes.
    """

    header: RawCaptureHeader
    record: RawCaptureRecord


def write_raw_capture(
    write: Callable[[bytes], object],
    source: RawCaptureSource,
    *,
    format_name: str = RAW_CAPTURE_FORMAT,
) -> None:
    """Stream ``source`` through ``write`` as one raw capture frame.

    ``write`` gets at most about one 1 MiB copy buffer of compressed bytes per
    call, so a destination that uploads as it goes holds only its own buffer.

    Raises:
        RawCaptureError: The header would exceed 64 KiB, or a split part is
            missing or does not hold the bytes its record declares.
    """
    split = source.split
    parts = None if split is None else split.parts
    try:
        header = RawCaptureHeader(
            format=format_name,
            version=1,
            request_id=source.request_id,
            org_id=source.org_id,
            complete=source.complete,
            payload="record" if split is None else "split",
            record_bytes=len(source.record),
            marker=None if split is None else split.marker,
            parts=None
            if parts is None
            else tuple(RawCapturePart(kind=p.kind, bytes=p.size) for p in parts),
        )
    except ValidationError as error:
        msg = "capture record cannot be described by a raw capture header"
        raise RawCaptureError(msg) from error
    line = header.model_dump_json(exclude_none=True).encode("utf-8") + b"\n"
    if len(line) > _HEADER_MAX_BYTES:
        msg = "raw capture header exceeds 64 KiB"
        raise RawCaptureError(msg)
    size = len(line) + len(source.record) + (0 if split is None else split.total_bytes)
    parameters = zstandard.ZstdCompressionParameters.from_level(
        3, window_log=_WINDOW_LOG, write_content_size=0, write_checksum=1
    )
    # Sized to the frame, the compressor shrinks its window (and memory) for a
    # small record; the frame still declares no size.
    stream = zstandard.ZstdCompressor(compression_params=parameters).compressobj(size=size)
    for data in (line, source.record):
        write(stream.compress(data))
    for part in parts or ():
        try:
            file = part.path.open("rb")
        except FileNotFoundError as error:
            msg = "split capture part is missing on disk"
            raise RawCaptureError(msg) from error
        copied = 0
        with file:
            while chunk := file.read(_COPY_BYTES):
                copied += len(chunk)
                if copied > part.size:
                    break
                write(stream.compress(chunk))
        if copied != part.size:
            msg = "split capture part does not hold the bytes its record declares"
            raise RawCaptureError(msg)
    write(stream.flush())


def read_raw_capture(
    source: BinaryIO, workdir: Path, *, format_name: str = RAW_CAPTURE_FORMAT
) -> RawCapture:
    """Read one raw capture back into the record the collector handed the destination.

    The header is checked before anything it declares is allocated or written;
    a split record's parts are written back under ``workdir`` (and removed on
    failure), so the record is one :func:`exp.runtime.capture.segments.records.parse_capture_record`
    accepts: the record JSON, or the split record tuple naming those files.

    Raises:
        RawCaptureError: The object is truncated, corrupt or followed by other
            bytes, its header is too large, malformed or of another version,
            or the bytes do not match the sizes the header declares.
    """
    frame = _FrameReader(source)
    header = _parse_header(frame.read_header_line(), format_name)
    buffer = bytearray()
    frame.copy(header.record_bytes, buffer.extend)
    record = bytes(buffer)
    marker, parts = header.marker, header.parts
    if marker is None or parts is None:
        frame.finish()
        return RawCapture(header, record)
    token = secrets.token_hex(8)
    paths = [workdir / f"raw-capture-{token}-{index}" for index in range(len(parts))]
    try:
        for path, part in zip(paths, parts, strict=True):
            with path.open("xb") as out:
                frame.copy(part.bytes, out.write)
        frame.finish()
    except BaseException:
        unlink_quietly(paths)
        raise
    named = [(part.kind, str(path), part.bytes) for path, part in zip(paths, parts, strict=True)]
    return RawCapture(header, ("split", record, marker, named))


def read_raw_capture_header(
    source: BinaryIO, *, format_name: str = RAW_CAPTURE_FORMAT
) -> RawCaptureHeader:
    """Read only the header line of a raw capture, checked as :func:`read_raw_capture` checks it.

    Raises:
        RawCaptureError: The object does not open with a valid version 1 header.
    """
    return _parse_header(_FrameReader(source).read_header_line(), format_name)


def _parse_header(line: bytes, format_name: str) -> RawCaptureHeader:
    """Validate a header line, its version first (``Literal[1]`` would admit ``true``).

    Raises:
        RawCaptureError: Not JSON, another version, another format or a malformed header.
    """
    try:
        value = json.loads(line)
    except ValueError as error:
        msg = "raw capture header is not JSON"
        raise RawCaptureError(msg) from error
    version = value.get("version") if isinstance(value, dict) else None
    if type(version) is not int or version != RAW_CAPTURE_VERSION:
        msg = "raw capture version is not supported"
        raise RawCaptureError(msg)
    try:
        header = RawCaptureHeader.model_validate_json(line)
    except ValidationError as error:
        msg = "raw capture header does not match version 1"
        raise RawCaptureError(msg) from error
    if header.format != format_name:
        msg = "raw capture header does not match version 1"
        raise RawCaptureError(msg)
    return header


class _FrameReader:
    """One zstd frame's decompressed bytes, a bounded piece at a time; RawCaptureError on damage.

    ``decompressobj`` is the zstandard API that reports where its frame ends;
    the stream readers end quietly on a truncated frame, even one cut inside
    the checksum, which would pass a truncated object as whole.
    """

    def __init__(self, source: BinaryIO) -> None:
        """Read compressed bytes from ``source``."""
        self._source = source
        # A frame asking for more window than the writer uses is refused unallocated.
        decompressor = zstandard.ZstdDecompressor(max_window_size=1 << _WINDOW_LOG)
        self._decompressor = decompressor.decompressobj()
        self._input = b""
        self._offset = 0
        self._output = bytearray()

    def _decompress_more(self) -> bool:
        """Decompress up to ``_FEED_BYTES`` more input; False once the frame has ended."""
        if self._decompressor.eof:
            return False
        if self._offset == len(self._input):
            self._input, self._offset = self._source.read(_SOURCE_READ_BYTES), 0
            if not self._input:
                msg = "raw capture ends inside its zstd frame"
                raise RawCaptureError(msg)
        piece = self._input[self._offset : self._offset + _FEED_BYTES]
        self._offset += len(piece)
        try:
            self._output += self._decompressor.decompress(piece)
        except zstandard.ZstdError as error:
            msg = "raw capture is not a valid zstd frame"
            raise RawCaptureError(msg) from error
        if self._decompressor.eof and (
            self._decompressor.unused_data or self._offset < len(self._input)
        ):
            msg = "raw capture holds bytes after its zstd frame"
            raise RawCaptureError(msg)
        return True

    def read_header_line(self) -> bytes:
        """Return the bytes before the first newline, which must end the first 64 KiB."""
        while (end := self._output.find(b"\n", 0, _HEADER_MAX_BYTES)) < 0:
            if len(self._output) >= _HEADER_MAX_BYTES:
                msg = "raw capture header exceeds 64 KiB"
                raise RawCaptureError(msg)
            if not self._decompress_more():
                msg = "raw capture ends inside its header"
                raise RawCaptureError(msg)
        line = bytes(self._output[:end])
        del self._output[: end + 1]
        return line

    def copy(self, size: int, write: Callable[[bytearray], object]) -> None:
        """Pass exactly the next ``size`` bytes to ``write``, a bounded piece at a time."""
        while size:
            if not self._output:
                if not self._decompress_more():
                    msg = "raw capture ends before the bytes its header declares"
                    raise RawCaptureError(msg)
                continue
            if size >= len(self._output):
                piece, self._output = self._output, bytearray()
            else:
                piece = self._output[:size]
                del self._output[:size]
            write(piece)
            size -= len(piece)

    def finish(self) -> None:
        """Require the frame, and the source, to end exactly here."""
        while not self._output and self._decompress_more():
            continue
        if self._output:
            msg = "raw capture holds more bytes than its header declares"
            raise RawCaptureError(msg)
        if self._source.read(1):
            msg = "raw capture holds bytes after its zstd frame"
            raise RawCaptureError(msg)
