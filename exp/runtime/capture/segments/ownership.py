"""Which live writer owns a segment file in a shared segment directory.

The segment directory must be on a disk local to the host (a pod-local or
instance volume). Every decision here rests on kernel ``flock`` locks, which
only exclude processes of one machine; a directory on a known network
filesystem is refused at startup (:class:`SpoolFilesystemError`), and a
directory several machines reach some other way is not supported.

Several writers (one per process) may share one segment directory, and each
start recovers what a dead predecessor left there. A writer must never take a
file another live writer still appends to, uploads or retries.

Each writer holds an exclusive ``flock`` on its own owner file
(``.owner-<id>.lock``) for its lifetime and names every segment it creates
``<segment id>.<owner id>.xseg``. A file whose owner still holds that lock is
live and skipped. A dead owner's file is claimed by renaming it to the
claimant's name: the rename is atomic, so of two writers recovering at once
exactly one wins. A file without an owner tag (written before tags existed) is
claimed only while the claimant holds the file's own lock, which every writer
holds while the file is open; a tagged file is checked the same way, so a
segment still being appended after its writer released ownership is skipped.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import uuid
from pathlib import Path
from typing import BinaryIO, Final

from exp.common.core.host_scope import NETWORK_FILESYSTEMS, filesystem_type
from exp.runtime.capture.segments.framing import SEGMENT_SUFFIX, segment_id_of

OWNER_PREFIX: Final = ".owner-"
OWNER_SUFFIX: Final = ".lock"


class SpoolFilesystemError(ValueError):
    """The segment directory is on a network filesystem, where its locks do not hold."""


def require_local_spool(directory: Path) -> None:
    """Refuse a segment directory on a known network filesystem.

    Detection reads the Linux mount table; elsewhere it finds nothing and the
    host-local requirement is the operator's.

    Raises:
        SpoolFilesystemError: ``directory`` is on a network filesystem.
    """
    kind = filesystem_type(directory)
    if kind in NETWORK_FILESYSTEMS:
        msg = (
            f"capture segment directory {directory} is on a {kind} network filesystem; "
            "segment ownership relies on host-local file locks, so put it on a local disk"
        )
        raise SpoolFilesystemError(msg)


def segment_owner_of(path: Path) -> str | None:
    """The owner id a segment file's name carries, or None for an untagged file."""
    parts = path.name.removesuffix(SEGMENT_SUFFIX).split(".")
    return parts[1] if len(parts) == 2 else None


def _same_file(path: Path, file: BinaryIO) -> bool:
    """Whether ``path`` still names the file ``file`` has open."""
    try:
        named = os.stat(path)
    except FileNotFoundError:
        return False
    opened = os.fstat(file.fileno())
    return (named.st_dev, named.st_ino) == (opened.st_dev, opened.st_ino)


def lock_existing(path: Path) -> BinaryIO | None:
    """Open ``path`` and take its exclusive lock without waiting.

    Returns:
        The open, locked file; None when another holder has the lock, the file
        is gone, or ``path`` no longer names the file that was locked.
    """
    try:
        file = path.open("rb")
    except FileNotFoundError:
        return None
    try:
        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        file.close()
        return None
    if not _same_file(path, file):
        file.close()
        return None
    return file


def owner_alive(directory: Path, owner_id: str) -> bool:
    """Whether the writer ``owner_id`` still holds its owner lock."""
    path = directory / f"{OWNER_PREFIX}{owner_id}{OWNER_SUFFIX}"
    try:
        file = path.open("rb")
    except FileNotFoundError:
        return False
    with file:
        try:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(file.fileno(), fcntl.LOCK_UN)
    return False


class SegmentOwner:
    """One live writer's claim on the segment files it names.

    Attributes:
        directory: The shared segment directory.
        owner_id: This writer's random identity.
    """

    def __init__(self, directory: Path) -> None:
        """Create and lock this writer's owner file.

        Raises:
            SpoolFilesystemError: ``directory`` is on a network filesystem.
            OSError: The owner file cannot be created or locked.
        """
        require_local_spool(directory)
        self.directory = directory
        while True:
            owner_id = uuid.uuid4().hex
            path = directory / f"{OWNER_PREFIX}{owner_id}{OWNER_SUFFIX}"
            file = path.open("xb")
            try:
                fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                # Another writer's cleanup probed the new file first; take a new identity.
                file.close()
                continue
            if _same_file(path, file):
                break
            file.close()
        self.owner_id = owner_id
        self._path = path
        self._file: BinaryIO | None = file

    def segment_path(self, segment_id: str) -> Path:
        """The file name of a segment this writer creates."""
        return self.directory / f"{segment_id}.{self.owner_id}{SEGMENT_SUFFIX}"

    def claim(self, path: Path) -> Path | None:
        """Take a segment file a dead writer left; None when it is live or already taken.

        Returns:
            The file's new path, named for this writer.
        """
        owner = segment_owner_of(path)
        if owner == self.owner_id:
            return path
        target = self.segment_path(segment_id_of(path))
        if owner is not None and owner_alive(self.directory, owner):
            return None
        try:
            if path.stat().st_size == 0:
                # A writer locks a file only after creating it: an empty file
                # may be one being opened right now.
                return None
        except FileNotFoundError:
            return None
        # An open segment holds its own lock until sealed, even past its
        # owner's release: a thread still appending after its writer closed.
        file = lock_existing(path)
        if file is None:
            return None
        with file:
            try:
                path.rename(target)
            except FileNotFoundError:
                return None
        return target

    def remove_dead_owner_files(self) -> None:
        """Delete owner files whose writers are gone."""
        for path in self.directory.glob(f"{OWNER_PREFIX}*{OWNER_SUFFIX}"):
            if path == self._path:
                continue
            file = lock_existing(path)
            if file is None:
                continue
            # Tidying only: a file that cannot be removed is retried at the next start.
            with file, contextlib.suppress(OSError):
                path.unlink(missing_ok=True)

    def release(self) -> None:
        """Give up ownership; the files this writer leaves become claimable. Idempotent."""
        file, self._file = self._file, None
        if file is None:
            return
        try:
            with contextlib.suppress(OSError):
                self._path.unlink(missing_ok=True)
        finally:
            with contextlib.suppress(OSError):
                file.close()
