"""Segment ownership in a shared directory: live files are never claimed, dead ones once."""

from __future__ import annotations

import fcntl
from pathlib import Path

import pytest

from exp.runtime.capture.segments.ownership import (
    SegmentOwner,
    lock_existing,
    owner_alive,
    segment_owner_of,
)

SEGMENT = "a" * 32


def test_a_live_owners_files_are_never_claimed_and_a_dead_owners_once(tmp_path: Path) -> None:
    """The owner lock decides; the atomic rename lets exactly one successor win."""
    live = SegmentOwner(tmp_path)
    path = live.segment_path(SEGMENT)
    path.write_bytes(b"sealed")
    successor = SegmentOwner(tmp_path)
    assert owner_alive(tmp_path, live.owner_id)
    assert successor.claim(path) is None
    live.release()
    assert not owner_alive(tmp_path, live.owner_id)
    claimed = successor.claim(path)
    assert claimed is not None
    assert claimed == successor.segment_path(SEGMENT)
    assert segment_owner_of(claimed) == successor.owner_id
    assert claimed.read_bytes() == b"sealed"
    assert SegmentOwner(tmp_path).claim(path) is None  # already taken
    assert successor.claim(claimed) == claimed


def test_an_untagged_file_is_claimed_only_while_its_lock_is_free(tmp_path: Path) -> None:
    """A file from a writer without owner tags: open (locked) or still being created is skipped.

    That writer creates its file before locking it, so an empty file may be a
    segment being opened right now; a locked one is still being appended.
    """
    owner = SegmentOwner(tmp_path)
    empty = tmp_path / f"{'b' * 32}.xseg"
    empty.touch()
    assert owner.claim(empty) is None
    assert empty.exists()
    held = tmp_path / f"{'c' * 32}.xseg"
    held.write_bytes(b"open")
    with held.open("rb") as appending:
        fcntl.flock(appending.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert owner.claim(held) is None
    assert owner.claim(held) == owner.segment_path("c" * 32)
    assert not held.exists()


def test_lock_existing_refuses_a_path_that_no_longer_names_the_locked_file(
    tmp_path: Path,
) -> None:
    """A file replaced or removed between open and lock is not the one the caller asked for."""
    path = tmp_path / "file"
    assert lock_existing(path) is None
    path.write_bytes(b"x")
    file = lock_existing(path)
    assert file is not None
    assert lock_existing(path) is None  # held
    file.close()


def test_dead_owner_files_are_removed_and_the_live_one_kept(tmp_path: Path) -> None:
    """Owner files of writers that died without releasing do not accumulate."""
    dead = SegmentOwner(tmp_path)
    held = dead._file  # noqa: SLF001 - the process died holding it
    assert held is not None
    held.close()
    live = SegmentOwner(tmp_path)
    live.remove_dead_owner_files()
    assert not owner_alive(tmp_path, dead.owner_id)
    assert sorted(p.name for p in tmp_path.iterdir()) == [f".owner-{live.owner_id}.lock"]
    live.release()
    live.release()
    assert not list(tmp_path.iterdir())


def test_an_empty_file_of_a_released_owner_is_left_alone(tmp_path: Path) -> None:
    """A writer creates a file before locking it: an empty one may still be in that gap."""
    released = SegmentOwner(tmp_path)
    opening = released.segment_path(SEGMENT)
    opening.touch()
    released.release()
    assert SegmentOwner(tmp_path).claim(opening) is None
    assert opening.exists()


def test_a_spool_on_a_network_filesystem_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Locks on a network filesystem do not exclude other machines: refuse before any file."""
    from exp.runtime.capture.segments import ownership

    monkeypatch.setattr(ownership, "filesystem_type", lambda _directory: "nfs4")
    with pytest.raises(ownership.SpoolFilesystemError, match="nfs4"):
        SegmentOwner(tmp_path)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(ownership, "filesystem_type", lambda _directory: "ext4")
    SegmentOwner(tmp_path).release()
