"""Incremental JSON parsing preserves exact record shapes and excludes malformed lines."""

import json
import sqlite3
from pathlib import Path

import pytest
from ijson.backends import python as python_backend

from exp.common.traces.ingest import json_archive
from exp.common.traces.ingest.json_archive import JsonArchive
from exp.common.traces.ingest.vendor_records import VendorTraceFormatError


def _use_python_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Select the pure Python parser, whose functions are generated at import time."""
    monkeypatch.setattr(json_archive.ijson, "basic_parse", vars(python_backend)["basic_parse"])


@pytest.mark.parametrize(
    "document",
    [
        '{"duplicate":1,"duplicate":2,"values":[null,true,false,-0.2,123456789012345678901234567890,"☃"]}',
        '[{"messages":[{"role":"user","content":"hello"}]}]',
        '{"nested":{"array":[1,2,3]}}',
    ],
)
def test_disk_json_matches_standard_decoder(tmp_path: Path, document: str) -> None:
    """Container indexing preserves duplicate keys, Unicode and arbitrary JSON integers."""
    path = tmp_path / "input.json"
    path.write_text(document)
    directory = tmp_path / "scratch"
    directory.mkdir()
    with sqlite3.connect(directory / "archive.db") as connection:
        archive = JsonArchive(path, directory, connection, "chat-json")
        assert [node.value() for node in archive.documents()] == [json.loads(document)]
        assert not archive.issues


def test_partial_bad_line_cannot_leak_nodes_into_next_record(tmp_path: Path) -> None:
    """Malformed JSONL is rolled back completely before parsing the next line."""
    path = tmp_path / "input.jsonl"
    path.write_text('{"good":1}\n{"bad":[1,\n{"good":2}\n')
    directory = tmp_path / "scratch"
    directory.mkdir()
    with sqlite3.connect(directory / "archive.db") as connection:
        archive = JsonArchive(path, directory, connection, "chat-json")
        assert [node.value() for node in archive.documents()] == [{"good": 1}, {"good": 2}]
        assert len(archive.issues) == 1 and archive.issues[0].source_record == "line-2"


@pytest.mark.parametrize("pure_python", [False, True])
def test_disk_json_retains_document_error_if_no_records_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pure_python: bool
) -> None:
    """A failed JSONL fallback preserves one diagnostic, without raw source text."""
    if pure_python:
        _use_python_backend(monkeypatch)
    path = tmp_path / "input.json"
    path.write_text('{\n  "input": malformed-sentinel\n', encoding="utf-8")
    directory = tmp_path / "scratch"
    directory.mkdir()

    with sqlite3.connect(directory / "archive.db") as connection:
        archive = JsonArchive(path, directory, connection, "chat-json")

        assert list(archive.documents()) == []
        assert [issue.source_record for issue in archive.issues] == ["document"]
        message = archive.issues[0].message
        assert message.startswith("invalid JSON document: ")
        assert "line 2 column" in message
        assert "malformed-sentinel" not in message
        assert "\n" not in message


def test_disk_json_never_displays_tokens_from_large_malformed_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Large invalid exports stay bounded even with a parser that quotes invalid tokens."""
    _use_python_backend(monkeypatch)
    path = tmp_path / "input.json"
    path.write_text('{\n  "input": malformed-sentinel\n' + " " * (70 * 1024), encoding="utf-8")
    directory = tmp_path / "scratch"
    directory.mkdir()

    with sqlite3.connect(directory / "archive.db") as connection:
        archive = JsonArchive(path, directory, connection, "chat-json")

        assert [issue.source_record for issue in archive.issues] == ["document"]
        assert archive.issues[0].message == (
            "invalid JSON document: streaming parser rejected the document"
        )


def test_utf8_failure_is_not_silently_replaced(tmp_path: Path) -> None:
    """Unrecoverable transport encoding fails before any normalized evidence is accepted."""
    path = tmp_path / "input.jsonl"
    path.write_bytes(b'{"a": "\xff"}')
    directory = tmp_path / "scratch"
    directory.mkdir()
    with (
        sqlite3.connect(directory / "archive.db") as connection,
        pytest.raises(VendorTraceFormatError, match="UTF-8"),
    ):
        JsonArchive(path, directory, connection, "chat-json")
