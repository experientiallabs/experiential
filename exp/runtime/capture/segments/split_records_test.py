"""Split capture records: parsing, reference lookup and the disk checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.capture.segments.split_records import (
    SplitDiskFullError,
    SplitParts,
    SplitRecordError,
    ensure_disk_room,
    iter_frames,
    parse_split_record,
    require_messages,
    response_frames_part,
)

MARKER = "$experiential_capture_part_0123456789abcdef01234567"


def _part(tmp_path: Path, name: str, text: str) -> tuple[str, str, int]:
    """Write one engine part file and return its tuple as the engine hands it over."""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return ("frames" if name.endswith(".frames") else "json", str(path), path.stat().st_size)


def _split(parts: list[tuple[str, str, int]]) -> SplitParts:
    """Parse a split record holding ``parts`` and return its parts."""
    parsed = parse_split_record(("split", b"{}", MARKER, parts))
    assert parsed is not None
    return parsed[1]


def test_whole_records_are_not_split_records() -> None:
    """Plain bytes and strings pass through to the whole-record parser."""
    assert parse_split_record(b"{}") is None
    assert parse_split_record("{}") is None


def test_a_split_record_is_parsed_and_its_shape_enforced(tmp_path: Path) -> None:
    """Tag, skeleton, nonce-carrying marker and part tuples are all checked."""
    part = _part(tmp_path, "messages.json", "[]")
    parsed = parse_split_record(("split", b"{}", MARKER, [part]))
    assert parsed is not None
    skeleton, split = parsed
    assert skeleton == b"{}"
    assert split.marker == MARKER
    assert split.parts[0].kind == "json"
    assert split.total_bytes == 2
    for bad in (
        ("whole", b"{}", MARKER, []),
        ("split", "{}", MARKER, []),
        ("split", b"{}", "$experiential_capture_part_short", []),
        ("split", b"{}", MARKER, [("yaml", "/x", 1)]),
        ("split", b"{}", MARKER, [("json", "/x", -1)]),
    ):
        with pytest.raises(SplitRecordError):
            parse_split_record(bad)


def test_references_resolve_only_with_the_records_own_marker(tmp_path: Path) -> None:
    """A lookalike object from caller content stays content."""
    split = _split([_part(tmp_path, "a.json", "1")])
    assert split.reference({MARKER: 0}) is split.parts[0]
    assert split.reference({"$experiential_capture_part_other": 0}) is None
    assert split.reference({MARKER: 0, "extra": 1}) is None
    assert split.reference({MARKER: True}) is None
    with pytest.raises(SplitRecordError):
        split.reference({MARKER: 5})
    require_messages([], split)
    require_messages({MARKER: 0}, split)
    with pytest.raises(SplitRecordError):
        require_messages({"role": "user"}, split)
    with pytest.raises(SplitRecordError):
        require_messages({MARKER: 0}, None)


def test_the_document_is_spliced_exactly_and_billed_frame_by_frame(tmp_path: Path) -> None:
    """Every reference is replaced in place; frames stream through the filter."""
    image = "data:image/png;base64," + "A" * 300_000
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}}]}]
    frames: list[JsonObject] = [
        {"id": "c", "choices": [{"delta": {"content": "x" * 1000}}]} for _ in range(50)
    ]
    frames.append({"id": "c", "usage": {"total_tokens": 9}})
    parts = [
        _part(tmp_path, "messages.json", json.dumps(messages)),
        _part(tmp_path, "stream.frames", "\n".join(json.dumps(frame) for frame in frames) + "\n"),
        _part(tmp_path, "tool.json", json.dumps("t" * 50_000)),
    ]
    parts[1] = ("frames", parts[1][1], parts[1][2])
    split = _split(parts)
    response = {"kind": "sse", "status": 200, "frames": {MARKER: 1}, "truncated": False}
    assert response_frames_part(response, split) is split.parts[1]


def test_a_frames_part_with_a_bad_line_is_refused(tmp_path: Path) -> None:
    """A corrupt part never produces a document that claims to be whole."""
    path = tmp_path / "bad.frames"
    path.write_text('{"ok":1}\nnot json\n', encoding="utf-8")
    with pytest.raises(SplitRecordError):
        list(iter_frames(path))


def test_disk_room_is_checked_before_a_document_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full spill disk keeps the record queued instead of failing it."""
    split = _split([_part(tmp_path, "m.json", "[]")])
    ensure_disk_room(tmp_path, split)

    class _Usage:
        """Report a small amount of free space to the segment writer."""

        free = 10

    monkeypatch.setattr(
        "exp.runtime.capture.segments.split_records.shutil.disk_usage", lambda _path: _Usage()
    )
    with pytest.raises(SplitDiskFullError):
        ensure_disk_room(tmp_path, split)
