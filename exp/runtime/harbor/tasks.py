"""Strict, bounded Harbor directory and ZIP snapshots for trial execution."""

from __future__ import annotations

import io
import json
import re
import stat
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from pydantic import Field, JsonValue

from exp.common.core.artifacts import (
    ContractModel,
    JsonObject,
    Sha256,
    assert_secret_free,
    canonical_json_bytes,
    sha256_bytes,
    sha256_json,
)
from exp.common.traces.ingest.json_strict import reject_duplicate_json_keys
from exp.runtime.simulation import driver

_MAX_FILES = 4096
_MAX_BYTES = 128 * 1024 * 1024
_MAX_FILE = 16 * 1024 * 1024
_SLUG = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}")


class TaskIdentity(ContractModel):
    """Public snapshot coordinates with no task contents.

    Attributes:
        slug: Directory name unique in the collection.
        task_id: Published task identity or the external slug.
        revision: Published revision or digest of the unversioned task.
        package_sha256: Digest of the file inventory including executable bits.
        simulator: Private simulator and default grading alias for portable tasks.
        simulator_revision: Required gateway alias revision when pinned.
        turns: Maximum calls to a verifier-driven actor.
        actions: Maximum simulated actions before grading.
    """

    slug: str = Field(pattern=_SLUG.pattern)
    task_id: str = Field(min_length=1, max_length=512)
    revision: Sha256
    package_sha256: Sha256
    simulator: str | None = None
    simulator_revision: str | None = Field(
        default=None, min_length=1, max_length=256, pattern=r"^[A-Za-z0-9_.:-]+$"
    )
    turns: int = Field(default=0, ge=0, le=10000, strict=True)
    actions: int = Field(default=0, ge=0, le=10000, strict=True)


@dataclass(frozen=True)
class TaskSnapshot:
    """Closed task bytes copied into a new sandbox for each execution.

    Attributes:
        identity: Immutable public task metadata.
        files: Validated relative names, bytes and private modes in canonical order.
    """

    identity: TaskIdentity
    files: tuple[tuple[str, bytes, int], ...]

    def definition(self) -> JsonObject:
        """Read a fresh private definition from this verified portable snapshot."""
        if not self.identity.simulator:
            raise ValueError("Supply an Experiential simulation export or a JSON rubric.")
        for name, data, _ in self.files:
            if name == "tests/task.json":
                return _object(data)
        raise ValueError("Missing simulation rubric. Restore the verified task.")

    def materialize(self, root: Path, *, max_turns: int | None = None) -> Path:
        """Create a private trial copy without changing the verified snapshot.

        Args:
            root: Parent directory for the new task folder.
            max_turns: Optional actor limit. Only a lower limit changes the portable
                verifier's copy of the episode settings.
        """
        if not _SLUG.fullmatch(self.identity.slug):
            raise ValueError("Invalid task name. Reload the task snapshot.")
        if max_turns is not None and (type(max_turns) is not int or max_turns < 1):
            raise ValueError("Choose a positive integer for the actor turn limit.")
        folder = root / self.identity.slug
        folder.mkdir(mode=0o700)
        for name, data, mode in self.files:
            _safe_path(name)
            if (
                name == "tests/task.json"
                and self.identity.simulator
                and max_turns is not None
                and max_turns < self.identity.turns
            ):
                binding = _object(data)
                binding["max_turns"] = max_turns
                data = canonical_json_bytes(binding)
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with path.open("xb") as output:
                output.write(data)
            path.chmod(mode)
        return folder


@dataclass(frozen=True)
class Dataset:
    """Verified task collection in manifest or stable directory order.

    Attributes:
        tasks: One or more closed task snapshots.
        revision: Digest covering the ordered tasks and any published manifest.
    """

    tasks: tuple[TaskSnapshot, ...]
    revision: Sha256


type _Files = dict[str, tuple[bytes, int]]


def _safe_path(name: str) -> None:
    """Reject aliases, absolute paths and nonportable archive components."""
    path = PurePosixPath(name)
    if (
        not name
        or name != path.as_posix()
        or path.is_absolute()
        or not path.parts
        or ".." in path.parts
        or "\\" in name
        or ":" in name
        or len(name) > 1024
        or any(not c.isprintable() for c in name)
    ):
        raise ValueError("Use ordinary relative paths without traversal in Harbor tasks.")


def _read_files(source: Path) -> _Files:
    """Read regular files once with a shared count and expansion budget."""
    files: _Files = {}
    seen: set[str] = set()
    remaining = _MAX_BYTES

    def reserve(name: str, size: int) -> None:
        """Account for each unique file before reading or decompressing it."""
        nonlocal remaining
        _safe_path(name)
        remaining -= size
        key = name.casefold()
        if key in seen or len(seen) >= _MAX_FILES or not 0 <= size <= _MAX_FILE or remaining < 0:
            raise ValueError("Duplicate or oversized Harbor path. Split or repair the dataset.")
        seen.add(key)

    if source.is_symlink():
        raise ValueError("Select a real Harbor task, directory or ZIP without links.")
    if source.is_dir():
        for path in source.rglob("*"):
            if path.is_symlink():
                raise ValueError("Remove symbolic links from the dataset.")
            if path.is_dir():
                continue
            info = path.stat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("Only standalone regular files are supported in Harbor datasets.")
            name = path.relative_to(source).as_posix()
            reserve(name, info.st_size)
            with path.open("rb") as handle:
                data = handle.read(info.st_size + 1)
            if len(data) != info.st_size:
                raise ValueError(
                    "Task files changed during planning. Retry with a stable directory."
                )
            files[name] = (data, 0o700 if info.st_mode & 0o111 else 0o600)
    elif source.is_file() and source.stat().st_size <= _MAX_BYTES:
        with source.open("rb") as file:
            raw = file.read(_MAX_BYTES + 1)
        if len(raw) > _MAX_BYTES:
            raise ValueError("Reduce the Harbor archive below 128 MiB.")
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                if len(archive.infolist()) > _MAX_FILES:
                    raise ValueError("Too many ZIP members. Split the dataset.")
                for entry in archive.infolist():
                    mode = entry.external_attr >> 16
                    _safe_path(entry.filename.rstrip("/"))
                    if entry.orig_filename != entry.filename or stat.S_IFMT(mode) not in (
                        0,
                        stat.S_IFREG,
                        stat.S_IFDIR,
                    ):
                        raise ValueError("Remove links and special files from the archive.")
                    if entry.is_dir():
                        continue
                    reserve(entry.filename, entry.file_size)
                    data = archive.read(entry)
                    if len(data) != entry.file_size:
                        raise ValueError("Incomplete ZIP entry. Supply a complete archive.")
                    files[entry.filename] = (data, 0o700 if mode & 0o111 else 0o600)
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError):
            raise ValueError("Supply a readable, unencrypted Harbor ZIP.") from None
    else:
        raise ValueError("Choose a task directory, collection or ZIP of at most 128 MiB.")
    return files


def _object(data: bytes) -> JsonObject:
    """Decode one unambiguous object from a package."""
    value: JsonValue = json.loads(data.decode(), object_pairs_hook=reject_duplicate_json_keys)
    if not isinstance(value, dict):
        raise ValueError("Expected a Harbor JSON object.")
    return value


def _configuration(files: _Files) -> None:
    """Limit execution to single-step Linux tasks with runner-controlled resources."""
    if not {"task.toml", "instruction.md", "environment/Dockerfile", "tests/test.sh"}.issubset(
        files
    ):
        raise ValueError(
            "A task needs task.toml, instruction.md, environment/Dockerfile and tests/test.sh."
        )
    if not files["instruction.md"][0].decode().strip() or not files["tests/test.sh"][0].strip():
        raise ValueError("Provide a nonempty task instruction and verifier.")
    if any(
        PurePosixPath(name).name.lower().startswith(("docker-compose", "compose."))
        for name in files
    ):
        raise ValueError("Use single-container Dockerfile tasks without a Compose override.")
    config = tomllib.loads(files["task.toml"][0].decode())
    forbidden = {
        "env",
        "headers",
        "mcp_servers",
        "artifacts",
        "steps",
        "mounts",
        "skills_dir",
        "import_path",
        "docker_image",
        "collect",
        "docker_compose",
    }

    def check(obj: object) -> None:
        """Do not allow task data to request host environment or filesystem access."""
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in forbidden and value:
                    raise ValueError("Remove task-supplied host settings, mounts or extra steps.")
                check(value)
        elif isinstance(obj, list):
            for item in obj:
                check(item)
        elif isinstance(obj, str) and "${" in obj:
            raise ValueError("Remove host variable references from task settings.")

    check(config)
    for field in ("agent", "verifier", "environment"):
        if not isinstance(config.get(field, {}), dict):
            raise ValueError("Use a Harbor task with valid execution settings.")
    if config.get("environment", {}).get("os", "linux") != "linux":
        raise ValueError("Choose a Linux Harbor task.")


def _snapshot(slug: str, files: _Files, entry: JsonObject | None) -> TaskSnapshot:
    """Check published file and revision bindings before selecting an actor."""
    if not _SLUG.fullmatch(slug):
        raise ValueError("Use a short alphanumeric task name with dots, underscores or hyphens.")
    _configuration(files)
    inventory: list[JsonValue] = [
        {"path": key, "size_bytes": len(data), "mode": mode, "sha256": sha256_bytes(data)}
        for key, (data, mode) in sorted(files.items())
    ]
    digest = sha256_json(inventory)
    if entry is not None and (
        entry.get("files") != inventory or entry.get("package_digest") != digest
    ):
        raise ValueError("Task contents differ from the manifest. Restore the original dataset.")
    identity = TaskIdentity(slug=slug, task_id=slug, revision=digest, package_sha256=digest)
    script = files.get("tests/driver.py")
    if script and "tests/task.json" in files and script[0] == Path(driver.__file__).read_bytes():
        data = _object(files["tests/task.json"][0])
        assert_secret_free(data)
        if entry is not None and entry.get("task_ref") != {
            "task_id": data["task_id"],
            "revision": data["revision"],
        }:
            raise ValueError("The manifest references a different task. Restore the export.")
        identity = TaskIdentity.model_validate(
            {
                "slug": slug,
                "package_sha256": digest,
                "task_id": data["task_id"],
                "revision": data["revision"],
                "simulator": data["simulator_model"],
                "simulator_revision": data["simulator_revision"],
                "turns": data["max_turns"],
                "actions": data["max_actions"],
            }
        )
        if data.get("judge_model", identity.simulator) != identity.simulator or (
            data.get("judge_revision", identity.simulator_revision) != identity.simulator_revision
        ):
            raise ValueError("Choose a separate judge in the evaluation, not the task.")
        if not identity.simulator or identity.turns < 1 or identity.actions < 1:
            raise ValueError("Missing simulator or episode limits. Rebuild the task.")
        if data.get("tools") == []:
            # A tool-free episode can only reject attempted calls locally.
            identity = identity.model_copy(update={"actions": 0})
    elif entry is not None:
        raise ValueError("Unknown packaged driver. Use the SDK version that produced the dataset.")
    return TaskSnapshot(identity, tuple((k, *v) for k, v in sorted(files.items())))


def load_dataset(source: Path) -> Dataset:
    """Validate and snapshot one task, collection or ZIP without running any code.

    Args:
        source: Local task directory, flat collection, exported collection or ZIP.

    Returns:
        Ordered immutable snapshots. File integrity alone grants no execution privileges.

    Raises:
        ValueError: Unsafe input, incomplete task, duplicates or digest mismatch.
        OSError: Source unavailable.
    """
    files = _read_files(source)
    if "task.toml" in files:
        try:
            tasks = (_snapshot("task", files, None),)
        except (KeyError, TypeError, RecursionError):
            raise ValueError("Invalid Harbor task. Restore a complete export.") from None
        manifest_digest = None
    else:
        raw = files.pop("manifest.json", None)
        grouped: dict[str, _Files] = {}
        prefix = "tasks/" if raw and all(k.startswith("tasks/") for k in files) else ""
        for path, item in files.items():
            slug, sep, name = path.removeprefix(prefix).partition("/")
            if not sep:
                raise ValueError("Place each task under its own top-level directory.")
            grouped.setdefault(slug, {})[name] = item
        manifest_digest = None
        index: dict[str, JsonObject] = {}
        if raw:
            manifest = _object(raw[0])
            manifest_digest = sha256_json(manifest)
            packages = manifest.get("packages")
            if manifest.get("schema_version") != 1 or not isinstance(packages, list):
                raise ValueError("Select a supported exported Harbor manifest.")
            for entry in packages:
                if (
                    not isinstance(entry, dict)
                    or not isinstance(slug := entry.get("slug"), str)
                    or slug in index
                ):
                    raise ValueError("Use distinct task slugs in a complete manifest.")
                index[slug] = entry
            if index.keys() != grouped.keys():
                raise ValueError("Harbor task membership differs from the manifest.")
        try:
            tasks = tuple(
                _snapshot(slug, grouped[slug], index.get(slug))
                for slug in (list(index) or sorted(grouped))
            )
        except (KeyError, TypeError, RecursionError):
            raise ValueError("Invalid Harbor task. Restore a complete export.") from None
    if not tasks or len({t.identity.task_id for t in tasks}) != len(tasks):
        raise ValueError("Supply at least one task and distinct task IDs.")
    return Dataset(
        tasks, sha256_json([manifest_digest, [t.identity.model_dump(mode="json") for t in tasks]])
    )
