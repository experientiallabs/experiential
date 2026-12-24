"""Tests for atomic project record updates and append-only events."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from exp.common.project import ProjectStore
from exp.common.project.records import ProjectRecordError, ProjectRecords


def test_nested_failed_mutation_cannot_commit_a_partial_record(tmp_path: Path) -> None:
    """An intercepted inner failure rolls back its savepoint while the outer change commits."""
    store = ProjectStore(tmp_path, "project-a")
    with store.records.transaction():
        store.records.write("outer", b"retained")
        with pytest.raises(ProjectRecordError):
            with store.records.transaction():
                store.records.write("partial", b"discard")
                store.records.write("outer", b"conflict", exclusive=True)
    assert store.records.read("outer") == b"retained"
    assert store.records.read("partial") is None


def test_separate_processes_serialize_read_modify_write(tmp_path: Path) -> None:
    """Independent writers cannot lose committed increments on one project record."""
    script = """
import sys
from pathlib import Path
from exp.common.project.records import ProjectRecords
state = ProjectRecords(Path(sys.argv[1]), "project-a", "project")
for _ in range(20):
    with state.transaction():
        state.write("counter", str(int(state.read("counter") or b"0") + 1).encode())
"""
    workers = [
        subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], stderr=subprocess.PIPE)
        for _ in range(2)
    ]
    try:
        for worker in workers:
            _, error = worker.communicate(timeout=30)
            assert worker.returncode == 0, error.decode()
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    assert ProjectStore(tmp_path, "project-a").records.read("counter") == b"40"


def test_concurrent_processes_write_every_record_exactly_once(tmp_path: Path) -> None:
    """Writers in several processes on one store commit every write once, never crashing."""
    script = """
import sys, time
from pathlib import Path
from exp.common.project.records import ProjectRecords
root, worker = Path(sys.argv[1]), sys.argv[2]
events = ProjectRecords(root, "project-a", "events")
state = ProjectRecords(root, "project-a", "state")
for index in range(25):
    with state.transaction():
        events.append(f"{worker}-{index}", f"{worker}-{index}".encode())
        state.write("counter", str(int(state.read("counter") or b"0") + 1).encode())
        time.sleep(0.005)
    assert events.events()
"""
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(tmp_path), str(worker)], stderr=subprocess.PIPE
        )
        for worker in range(8)
    ]
    try:
        for worker in workers:
            _, error = worker.communicate(timeout=120)
            assert worker.returncode == 0, error.decode()
            assert b"database is locked" not in error
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    events = ProjectRecords(tmp_path, "project-a", "events").events()
    expected = {f"{worker}-{index}".encode() for worker in range(8) for index in range(25)}
    assert len(events) == len(expected) and set(events) == expected
    assert ProjectRecords(tmp_path, "project-a", "state").read("counter") == b"200"
