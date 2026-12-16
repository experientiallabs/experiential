"""Verify export publication and portability against a complete sampled suite."""

from pathlib import Path

import pytest

from exp.build.export.contracts import ExportInput
from exp.build.export.service import execute_export, load_export, plan_export
from exp.build.sample.service import load_suite
from exp.build.sample.service_test import sampled_project
from exp.runtime.simulation import driver


def test_export_reuse_and_reader(tmp_path: Path) -> None:
    """Verify that publication never modifies a sample or silently widens a selection."""
    store, upstream = sampled_project(tmp_path)
    suite = load_suite(store, upstream)
    inputs = ExportInput(task_refs=(suite.task_refs[-1],))
    original = store.artifacts.list_ids()
    preview = plan_export(store, upstream, inputs)
    assert preview.checkpoint is None and preview.task_refs == inputs.task_refs
    assert preview.estimated_bytes > 0 and store.artifacts.list_ids() == original
    with pytest.raises(ValueError, match="preview"):
        execute_export(store, upstream, ExportInput(), preview)
    assert store.artifacts.list_ids() == original
    checkpoint = execute_export(store, upstream, inputs, preview)
    reader = load_export(store, checkpoint)
    assert reader.checkpoint == checkpoint
    assert reader.dataset_ref == preview.dataset_ref
    assert reader.report.bytes_total == preview.estimated_bytes
    assert reader.task_refs == preview.task_refs
    assert reader.verification == "packaged" and reader.report.spent_usd == 0
    assert (
        reader.package(reader.task_refs[0]).environment_revision
        == suite.resolve(reader.task_refs[0]).simulation.environment.ref.revision
    )
    with pytest.raises(ValueError, match="revision"):
        reader.package(suite.task_refs[0])
    with pytest.raises(ValueError, match="digest"):
        load_export(store, checkpoint.model_copy(update={"sha256": "0" * 64}))
    replay = plan_export(store, upstream, inputs)
    assert replay.checkpoint == checkpoint
    assert execute_export(store, upstream, inputs, replay) == checkpoint
    assert load_suite(store, upstream).suite_ref == suite.suite_ref


def test_changed_verifier_cannot_substitute_different_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even a valid suite cannot serve an export with mismatched execution code."""
    store, sample = sampled_project(tmp_path)
    options = ExportInput()
    plan = plan_export(store, sample, options)
    checkpoint = execute_export(store, sample, options, plan)
    altered = tmp_path / "driver.py"
    altered.write_bytes(Path(driver.__file__).read_bytes() + b"\n")
    monkeypatch.setattr(driver, "__file__", str(altered))
    with pytest.raises(ValueError, match="Harbor files changed"):
        load_export(store, checkpoint)
    with pytest.raises(ValueError, match="Harbor files changed"):
        plan_export(store, sample, options)
