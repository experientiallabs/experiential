"""Require exact, private, self-contained downstream transfers."""

import json
from pathlib import Path

import pytest

from exp.build.analyze.tests.support import analyzed_project
from exp.build.base.contracts import BuildStage
from exp.build.bundle import read_build_bundle, write_build_bundle
from exp.build.export.service import load_export
from exp.build.ground.contracts import GroundInput
from exp.build.service import execute_build
from exp.common.project import ProjectStore


def test_bundle_restores_last_three_stages_and_rejects_corruption(tmp_path: Path) -> None:
    """A moved export can be recovered offline from one exact, closed graph."""
    source, ref = analyzed_project(tmp_path)
    ground, sample, export = execute_build(
        "demo",
        root=source.paths.root,
        input_checkpoint=ref,
        ground_input=GroundInput(compiler_model=None),
    )
    original = load_export(source, export).manifest
    source.paths.runtime_directory.mkdir(parents=True, exist_ok=True)
    (source.paths.runtime_directory / "unrelated").write_text("unrelated-content")
    bundle = tmp_path / "private.json"
    write_build_bundle(source, BuildStage.EXPORT, export, bundle)
    source.paths.root.rename(tmp_path / "away")
    assert "unrelated-content" not in bundle.read_text()
    assert read_build_bundle(bundle, BuildStage.EXPORT, expected=export) == export
    fresh = ProjectStore(tmp_path / "receive", "copy")
    with pytest.raises(ValueError, match="Invalid build transfer"):
        read_build_bundle(bundle, BuildStage.EXPORT, destination=fresh, expected=sample)
    with pytest.raises(ValueError, match="Invalid build transfer"):
        read_build_bundle(bundle, BuildStage.SAMPLE, destination=fresh)
    bad = tmp_path / "bad.json"
    for i in range(3):
        data = json.loads(bundle.read_bytes())
        data["entries"][i]["result"]["code_revision"] = "tampered"
        bad.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="Invalid build transfer"):
            read_build_bundle(bad, BuildStage.EXPORT, destination=fresh)
        assert not fresh.paths.root.exists()
    for _ in range(2):
        assert read_build_bundle(bundle, BuildStage.EXPORT, destination=fresh) == export
    assert load_export(fresh, export).manifest == original
    assert fresh.artifacts.exists(ground.artifact_id)
    recovered = tmp_path / "recovered.json"
    write_build_bundle(fresh, BuildStage.EXPORT, export, recovered)
    assert recovered.read_bytes() == bundle.read_bytes()
