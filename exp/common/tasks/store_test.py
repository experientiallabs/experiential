"""Tests for verified immutable task-set reads."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from exp.common.core.artifacts import (
    canonical_json_bytes,
    canonical_jsonl_bytes,
    sha256_bytes,
)
from exp.common.project import ArtifactCorruptionError, ArtifactStore, ProjectPaths
from exp.common.project.testing import RawArtifact
from exp.common.tasks import TaskCase, TaskSet
from exp.common.tasks.store import load_task_set


def _task_set_store(
    tmp_path: Path,
    task_set_id: str = "task-set-fixture",
) -> tuple[ArtifactStore, TaskSet]:
    """Create one persisted representative task set for loader checks."""
    store = ArtifactStore(ProjectPaths(root=tmp_path, project_id="support"))
    cases = tuple(
        TaskCase(
            task_id=f"task-{index}",
            lineage_group_id=f"group-{index}",
            partition="fit",
            instruction=f"Handle request {index}",
            workload_weight=0.5,
            source_trace_ids=(f"trace-{index}",),
        )
        for index in (1, 2)
    )
    payload = canonical_jsonl_bytes(cases)
    task_set = TaskSet(
        schema_version=1,
        task_set_id=task_set_id,
        created_at=datetime.now(UTC),
        code_revision="test",
        task_ids=tuple(case.task_id for case in cases),
        tasks_path="tasks.jsonl",
        tasks_sha256=sha256_bytes(payload),
    )
    store.write(
        artifact_id=task_set_id,
        artifact_type="task-set",
        envelope=task_set,
        files={"task-set.json": canonical_json_bytes(task_set), "tasks.jsonl": payload},
    )
    return store, task_set


def test_load_task_set_returns_the_artifact_envelope_and_exact_ordered_tasks(tmp_path) -> None:  # noqa: ANN001
    """The task-set read boundary is typed, digest-verified, and source-read free."""
    store, task_set = _task_set_store(tmp_path)

    loaded = load_task_set(store, task_set.task_set_id)

    assert loaded.task_set == task_set
    assert tuple(task.task_id for task in loaded.tasks) == task_set.task_ids
    assert all(isinstance(task, TaskCase) for task in loaded.tasks)


def test_load_task_set_rejects_a_typed_envelope_with_wrong_task_ids(tmp_path) -> None:  # noqa: ANN001
    """A manifest cannot silently point to task records that disagree with its envelope."""
    store, task_set = _task_set_store(tmp_path)
    artifact = store.read(task_set.task_set_id)
    task_set_path = RawArtifact(store._paths, artifact.manifest.artifact_id) / "task-set.json"
    payload = task_set.model_copy(update={"task_ids": tuple(reversed(task_set.task_ids))})
    task_set_path.write_text(payload.model_dump_json(), encoding="utf-8")

    with pytest.raises(ArtifactCorruptionError, match="data file digest mismatch"):
        load_task_set(store, task_set.task_set_id)
