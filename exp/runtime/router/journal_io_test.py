"""Tests for filesystem durability and torn writes in router journals."""

from __future__ import annotations

import os
import stat
from datetime import timedelta
from pathlib import Path

import pytest

from exp.common.models import (
    BillingSource,
)
from exp.common.project import ProjectPaths
from exp.runtime.router.economics import (
    RoutedProviderComponent,
    RoutedSpendDisposition,
)
from exp.runtime.router.journal import RuntimeInteractionJournal, RuntimeJournalError
from exp.runtime.router.journal_events import _interaction_identity
from exp.runtime.router.journal_test import _TIME, _FakeRuntime, _operation, _request, _service
from exp.runtime.router.runtime import (
    BillingSourceEconomics,
)


def test_torn_tail_is_ignored_but_interior_corruption_fails_closed(tmp_path: Path) -> None:
    """Only a non-newline-terminated final record may be treated as a crash tear."""
    service = _service(tmp_path / ".exp", _FakeRuntime())
    service.complete(_request(), idempotency_key="tail-key")
    path = service.journal.path
    clean = path.read_bytes()
    path.write_bytes(clean + b'{"event":"accepted"')

    assert len(service.journal.read_events()) == 2
    service.complete(_request(), idempotency_key="after-torn-key")
    assert len(service.journal.read_events()) == 4

    repaired = path.read_bytes()
    path.write_bytes(repaired.splitlines(keepends=True)[0] + b"not-json\n" + repaired)
    with pytest.raises(RuntimeJournalError, match="invalid interior line"):
        service.journal.read_events()


def test_append_flushes_and_fsyncs_before_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every accepted and completed line reaches fsync before the service returns."""
    calls: list[int] = []
    real_fsync = os.fsync

    def record_fsync(descriptor: int) -> None:
        """Observe the sync and forward it to the operating system."""
        calls.append(descriptor)
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", record_fsync)
    service = _service(tmp_path / ".exp", _FakeRuntime())
    service.complete(_request(), idempotency_key="fsync-key")

    assert len(calls) >= 2


@pytest.mark.skipif(os.name == "nt", reason="directory fsync is POSIX-only")
def test_first_append_fsyncs_file_and_new_directory_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first accepted claim persists the file and each newly named parent entry."""
    fsync_calls = 0
    directory_opens: list[Path] = []
    real_fsync = os.fsync
    real_open = os.open

    def record_fsync(descriptor: int) -> None:
        """Observe the sync and forward it to the operating system."""
        nonlocal fsync_calls
        fsync_calls += 1
        real_fsync(descriptor)

    def record_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
    ) -> int:
        """Capture directory opens during publication."""
        if flags & getattr(os, "O_DIRECTORY", 0):
            directory_opens.append(Path(os.fsdecode(path)))
        return real_open(path, flags, mode)

    monkeypatch.setattr(os, "fsync", record_fsync)
    monkeypatch.setattr(os, "open", record_open)
    service = _service(tmp_path / ".exp", _FakeRuntime())
    service.complete(_request(), idempotency_key="directory-fsync-key")

    assert fsync_calls >= 6
    assert {"runtime", "support-agent", "projects", ".exp"}.issubset(
        {path.name for path in directory_opens}
    )


@pytest.mark.skipif(os.name == "nt", reason="directory fsync is POSIX-only")
def test_append_retries_directory_fsync_after_first_creation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later append repairs directory durability after first creation fsync fails."""
    journal = RuntimeInteractionJournal(
        ProjectPaths(root=tmp_path / ".exp", project_id="support-agent")
    )
    request = _request()
    identity = _interaction_identity("support-agent", "fsync-retry-key", request, None)
    embedding = BillingSourceEconomics(
        billing_source=BillingSource.HOST_MANAGED,
        economics=_operation(
            ordinal=1,
            component=RoutedProviderComponent.ROUTER_EMBEDDING,
            source=BillingSource.HOST_MANAGED,
            disposition=RoutedSpendDisposition.LOCALLY_PRICED,
            input_tokens=5,
        ).economics,
    )
    directory_failures = 0
    successful_directory_fsyncs = 0
    real_fsync = os.fsync

    def fail_first_directory_fsync(descriptor: int) -> None:
        """Fail one directory sync and count subsequent successful retries."""
        nonlocal directory_failures, successful_directory_fsyncs
        if stat.S_ISDIR(os.fstat(descriptor).st_mode):
            if directory_failures == 0:
                directory_failures += 1
                raise OSError("simulated directory fsync failure")
            successful_directory_fsyncs += 1
        real_fsync(descriptor)

    monkeypatch.setattr(os, "fsync", fail_first_directory_fsync)
    with pytest.raises(RuntimeJournalError, match="cannot persist runtime journal directory"):
        journal.reserve_selection(
            identity,
            embedding,
            now=_TIME,
            stale_after=timedelta(seconds=1),
        )

    retry = journal.reserve_selection(
        identity,
        embedding,
        now=_TIME + timedelta(seconds=2),
        stale_after=timedelta(seconds=1),
    )

    assert retry.status == "dispatch"
    assert successful_directory_fsyncs >= 8
    assert [event.operation.disposition for event in journal.read_spend_events()] == [
        RoutedSpendDisposition.RESERVED,
        RoutedSpendDisposition.RESERVED_AMBIGUOUS,
        RoutedSpendDisposition.RESERVED,
    ]
