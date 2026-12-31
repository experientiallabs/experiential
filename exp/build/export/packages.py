"""Create private, byte-stable Harbor packages from resolved interactive tasks."""

from __future__ import annotations

import json
import stat
from collections.abc import Iterator
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from zipfile import ZipFile, ZipInfo

from exp.build.base.publication import write_private_bundle
from exp.build.export.contracts import (
    DatasetRef,
    ExportInput,
    ExportReport,
    FileEntry,
    HarborManifest,
    HarborTaskPackage,
    PackagePath,
)
from exp.build.sample.contracts import ResolvedTask, Suite, TaskRef
from exp.common.core.artifacts import (
    JsonObject,
    assert_secret_free,
    canonical_json_bytes,
    sha256_bytes,
    sha256_json,
    stable_id,
)
from exp.common.core.files import fsync_directory_best_effort
from exp.runtime.simulation import driver

_IMAGE = b"""FROM python:3.11-slim-bookworm
RUN useradd --create-home --shell /bin/bash agent
WORKDIR /app
RUN chown agent:agent /app
"""
_TEST = b"""#!/bin/sh
set -eu
dir=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
exec python3 -I "$dir/driver.py" "$dir/task.json"
"""
_SETTINGS = """
harbor_mode = "simulation"

[agent]
user = "agent"

[environment]
workdir = "/app"

[verifier]
environment_mode = "shared"
user = "root"
"""


def _task_config(task: ResolvedTask) -> bytes:
    """Leave gateway credentials and actor selection to the runner for each trial."""
    title = json.dumps(task.title, ensure_ascii=False).replace("\x7f", "\\u007f")
    return (f'schema_version = "1.4"\n\n[metadata]\ntitle = {title}' + _SETTINGS).encode()


def _instruction(task: ResolvedTask) -> bytes:
    """Preserve visible turns, message roles and tool schemas without private bindings."""
    actor = task.actor
    if actor.tools:
        channel = "Use the interactive actor integration to submit tool calls and a final answer."
    else:
        channel = (
            "Write your final answer to /app/answer.txt as a regular UTF-8 file "
            "of at most 8 MiB. Do not use links."
        )
    visible: JsonObject = {"messages": list(actor.messages), "tools": list(actor.tools)}
    return (
        (
            f"{channel}\n\nThe last user message is your request. The ordered conversation and "
            "available tools follow.\n\n"
        ).encode()
        + canonical_json_bytes(visible)
        + b"\n"
    )


def _binding(task: ResolvedTask) -> bytes:
    """Resolve all task-specific secrets of the scenario into verifier-only data."""
    simulation = task.simulation
    simulator = simulation.environment.simulator
    body: JsonObject = {
        "task_id": task.ref.task_id,
        "revision": task.ref.revision,
        "actor_messages": list(task.actor.messages),
        "tools": list(task.actor.tools),
        "tool_guides": simulation.environment.guides_for(task.actor.tools),
        "simulator_model": simulator.model,
        "simulator_revision": simulator.model_revision,
        # The job can pin a different judge without changing the default in this package.
        "judge_model": simulator.model,
        "judge_revision": simulator.model_revision,
        "system_prompt": simulator.system_prompt,
        "seed": simulator.seed,
        "initial_state": simulation.initial_state,
        "goal": simulation.goal,
        "policy": simulation.policy,
        "permissions": simulation.permissions,
        "max_turns": task.episode.max_turns,
        "max_actions": task.episode.max_actions,
        "rubric": task.grading.rubric.model_dump(mode="json"),
        "reference": task.grading.reference,
        "final_prompt": task.grading.final_prompt,
    }
    return canonical_json_bytes(body)


def _render(
    task: ResolvedTask, runtime: bytes
) -> tuple[HarborTaskPackage, dict[PackagePath, bytes]]:
    """Hash the complete closed file set before any path is opened for writing."""
    assert_secret_free(task)
    content: dict[PackagePath, bytes] = {
        "environment/Dockerfile": _IMAGE,
        "instruction.md": _instruction(task),
        "task.toml": _task_config(task),
        "tests/driver.py": runtime,
        "tests/task.json": _binding(task),
        "tests/test.sh": _TEST,
    }
    entries = tuple(
        FileEntry(
            path=path,
            sha256=sha256_bytes(data),
            size_bytes=len(data),
            mode=0o700 if path == "tests/test.sh" else 0o600,
        )
        for path, data in sorted(content.items())
    )
    ref = task.simulation.environment.ref
    package = HarborTaskPackage(
        task_ref=task.ref,
        slug=stable_id("task", task.ref),
        environment_id=ref.environment_id,
        environment_revision=ref.revision,
        actor_sha256=sha256_json(task.actor),
        episode_sha256=sha256_json(task.episode),
        grading_sha256=sha256_json(task.grading),
        package_digest=sha256_json([item.model_dump(mode="json") for item in entries]),
        files=entries,
    )
    return package, content


class HarborPackages:
    """Resolve and materialize private packages from a single frozen sample selection."""

    def __init__(self, suite: Suite, inputs: ExportInput) -> None:
        """Render each selected task once in suite order without writing or contacting models."""
        refs = inputs.select(suite.task_refs)
        try:
            runtime = Path(driver.__file__).read_bytes()
        except OSError as exc:
            raise ValueError(
                "Missing simulation driver. Reinstall Experiential before export."
            ) from exc
        self._data: dict[str, dict[PackagePath, bytes]] = {}
        self._packages: dict[TaskRef, HarborTaskPackage] = {}
        for ref in refs:
            task = suite.resolve(ref)
            if task.ref != ref:
                raise ValueError("Task revision changed. Restore the verified suite.")
            package, data = _render(task, runtime)
            if package.slug in self._data:
                raise ValueError("Task directories collide. Choose a different selection.")
            self._packages[ref] = package
            self._data[package.slug] = data
        self._manifest = HarborManifest(
            suite_ref=suite.suite_ref, packages=tuple(self._packages.values())
        )

    @property
    def manifest(self) -> HarborManifest:
        """Return the immutable directory inventory."""
        return self._manifest

    @property
    def dataset_ref(self) -> DatasetRef:
        """Return the selected inventory's exact content identity."""
        return self.manifest.dataset_ref

    @property
    def task_refs(self) -> tuple[TaskRef, ...]:
        """Return the ordered active tasks in this collection."""
        return self.manifest.task_refs

    @property
    def report(self) -> ExportReport:
        """Count every unpacked byte and file, including the manifest."""
        entries = [entry for package in self.manifest.packages for entry in package.files]
        return ExportReport(
            tasks=len(self.task_refs),
            files=1 + len(entries),
            bytes_total=len(canonical_json_bytes(self.manifest))
            + sum(e.size_bytes for e in entries),
        )

    @property
    def verification(self) -> Literal["packaged"]:
        """Report local packaging only. Trial validation requires an authorized actor."""
        return self.report.verification

    def package(self, task_ref: TaskRef) -> HarborTaskPackage:
        """Return a selected task's inventory, rejecting omitted or stale revisions."""
        if task_ref not in self._packages:
            raise ValueError("Unknown task revision. Select a task from this export.")
        return self._packages[task_ref]

    def _files(
        self, task_refs: tuple[TaskRef, ...] | None, *, prefix: str
    ) -> Iterator[tuple[str, bytes, int]]:
        """Return exact bytes under a destination-specific task root in canonical order."""
        selected = ExportInput(task_refs=task_refs).select(self.task_refs)
        manifest = HarborManifest(
            suite_ref=self.manifest.suite_ref, packages=tuple(self.package(t) for t in selected)
        )
        yield "manifest.json", canonical_json_bytes(manifest), 0o600
        for package in manifest.packages:
            for entry in package.files:
                data = self._data[package.slug][entry.path]
                if entry.sha256 != sha256_bytes(data) or entry.size_bytes != len(data):
                    raise ValueError("Task file changed. Reload the verified export.")
                yield f"{prefix}{package.slug}/{entry.path}", data, entry.mode

    def materialize(
        self, destination: Path, *, task_refs: tuple[TaskRef, ...] | None = None
    ) -> Path:
        """Atomically publish an owner-only dataset with a tasks directory and manifest.

        Args:
            destination: New, empty or byte-identical output directory.
            task_refs: Optional nonempty subset of the selected task revisions.

        Returns:
            Destination directory containing a complete package.

        Raises:
            ValueError: Selection, permissions, content or destination conflict.
        """
        files = tuple(self._files(task_refs, prefix="tasks/"))
        try:
            if destination.is_symlink() or any(p.is_symlink() for p in destination.parents):
                raise ValueError("Unsafe export path. Choose a directory without symlinks.")
            if destination.exists() and any(destination.iterdir()):
                _verify_existing(destination, files)
                return destination
            destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with TemporaryDirectory(dir=destination.parent) as temp:
                staging = Path(temp) / "dataset"
                staging.mkdir(mode=0o700)
                for relative, data, mode in files:
                    path = staging / relative
                    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    path.write_bytes(data)
                    path.chmod(mode)
                staging.rename(destination)
                fsync_directory_best_effort(destination.parent)
        except OSError as exc:
            raise ValueError(
                "Cannot publish Harbor export. Check permissions and choose an empty directory."
            ) from exc
        return destination

    def write_archive(
        self, destination: Path, *, task_refs: tuple[TaskRef, ...] | None = None
    ) -> Path:
        """Create a reproducible private ZIP, with each task directly under its slug.

        Args:
            destination: New archive path or a byte-identical prior archive.
            task_refs: Optional nonempty subset in the export's suite order.

        Returns:
            Path to the owner-only archive.

        Raises:
            ValueError: A requested task, verification or output path is invalid.
        """
        with BytesIO() as data:
            with ZipFile(data, mode="w") as archive:
                for relative, payload, mode in self._files(task_refs, prefix=""):
                    info = ZipInfo(relative)
                    info.create_system = 3
                    info.external_attr = (stat.S_IFREG | mode) << 16
                    archive.writestr(info, payload)
            write_private_bundle(destination, data.getvalue())
        return destination


def _verify_existing(destination: Path, files: tuple[tuple[str, bytes, int], ...]) -> None:
    """Verify an existing directory as a closed tree with no symlinks or extra files."""
    expected = {name: (data, mode) for name, data, mode in files}
    directories = {parent.as_posix() for name in expected for parent in Path(name).parents}
    conflict = "Harbor destination differs. Choose a new empty directory."
    for path in destination.rglob("*"):
        relative = path.relative_to(destination).as_posix()
        if path.is_symlink():
            raise ValueError(conflict)
        if path.is_dir() and relative in directories:
            continue
        if relative not in expected or not path.is_file():
            raise ValueError(conflict)
        data, mode = expected.pop(relative)
        if stat.S_IMODE(path.stat().st_mode) != mode or path.read_bytes() != data:
            raise ValueError(conflict)
    if expected:
        raise ValueError(conflict)
