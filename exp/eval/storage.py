"""Private evaluation directories bound to one immutable operation and its receipts."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from exp.common.core.artifacts import canonical_json_bytes, sha256_bytes
from exp.common.core.files import write_bytes_atomic
from exp.common.core.host_scope import MARKER_NAME
from exp.common.core.locks import file_write_lock
from exp.common.project import ProjectStore
from exp.eval.evidence import MAX_BATCH_BYTES, read_input


def _write(path: Path, data: bytes) -> None:
    """Publish private bytes and refuse collisions with different or linked output."""
    if path.is_symlink():
        raise ValueError("Use an output without symbolic links.")
    if len(data) > MAX_BATCH_BYTES:
        raise ValueError("Split the evaluation into smaller batches before exporting.")
    if path.exists():
        if read_input(path, MAX_BATCH_BYTES) != data:
            raise ValueError(f"Saved {path.name} differs. Use a fresh output directory.")
        return
    write_bytes_atomic(path, data, follow_symlinks=False)
    path.chmod(0o600)


@contextmanager
def workspace(directory: Path, identity: str) -> Iterator[ProjectStore]:
    """Lock one private run, admitting resume only for identical inputs.

    Args:
        directory: Empty or previously initialized private output directory.
        identity: Canonical operation digest covering evidence and execution settings.

    Yields:
        Private storage for the existing request budget and immutable responses.

    Raises:
        ValueError: Unsafe output, mismatched plan or missing resume data.
        OSError: Cannot create or read the evaluation directory.
    """
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if directory.is_symlink() or (os.name == "posix" and directory.stat().st_mode & 0o077):
        raise ValueError("Choose a new output directory or restrict its permissions to the owner.")
    marker = directory / "operation.json"
    state = directory / ".state"
    if (
        marker.is_symlink()
        or state.is_symlink()
        or (directory / "operation.json.lock").is_symlink()
    ):
        raise ValueError("Use an output directory without symbolic links.")
    with file_write_lock(marker, what="evaluation output", timeout_s=1):
        if not marker.exists():
            if any(p.name not in {"operation.json.lock", MARKER_NAME} for p in directory.iterdir()):
                raise ValueError("Choose a new directory to avoid overwriting existing data.")
            state.mkdir(mode=0o700)
        elif not state.is_dir():
            raise ValueError(
                "Missing evaluation state. Restore the original output before retrying."
            )
        _write(marker, canonical_json_bytes({"operation_sha256": identity}))
        yield ProjectStore(state, "evaluation")


def publish(directory: Path, files: dict[str, bytes]) -> None:
    """Write deterministic outputs under the workspace lock, committing their digests last."""
    for name, data in files.items():
        _write(directory / name, data)
    _write(
        directory / "digests.json",
        canonical_json_bytes({k: sha256_bytes(v) for k, v in files.items()}),
    )


def verified_bytes(directory: Path, names: tuple[str, ...]) -> dict[str, bytes]:
    """Read a complete set of evaluation files, rejecting partial or edited results."""
    files = {name: read_input(directory / name, MAX_BATCH_BYTES) for name in names}
    if read_input(directory / "digests.json") != canonical_json_bytes(
        {k: sha256_bytes(v) for k, v in files.items()}
    ):
        raise ValueError("Evaluation output changed. Restore the original verified files.")
    return files
