"""Tests for invalid router journal transitions and evidence digests."""

from __future__ import annotations

from pathlib import Path

import pytest

from exp.runtime.router.journal import (
    RuntimeJournalError,
)
from exp.runtime.router.journal_test import _FakeRuntime, _request, _service


def test_duplicate_transition_and_digest_drift_fail_closed(tmp_path: Path) -> None:
    """A valid JSON rewrite cannot bypass event IDs, digests, ordinals, or transitions."""
    service = _service(tmp_path / ".exp", _FakeRuntime())
    service.complete(_request(), idempotency_key="corrupt-key")
    path = service.journal.path
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text(f"{lines[0]}\n{lines[0]}\n", encoding="utf-8")
    with pytest.raises(RuntimeJournalError, match="ordinals|event ID|transition"):
        service.journal.read_events()

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    corrupted = lines[1].replace('"response_sha256":"', '"response_sha256":"f')
    path.write_text(f"{lines[0]}\n{corrupted}\n", encoding="utf-8")
    with pytest.raises(RuntimeJournalError, match="invalid interior line"):
        service.journal.read_events()
