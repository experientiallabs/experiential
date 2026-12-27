"""Inspect private Harbor directories and portable archive contents."""

import json
import os
import stat
import subprocess
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest

from exp.build.export.contracts import ExportInput, HarborManifest
from exp.build.export.packages import HarborPackages
from exp.build.sample.service import load_suite
from exp.build.sample.service_test import sampled_project
from exp.common.core.artifacts import sha256_bytes
from exp.runtime.simulation import driver


@pytest.fixture(scope="module")
def packages(tmp_path_factory: pytest.TempPathFactory) -> HarborPackages:
    """Resolve a real, independently reusable suite without live credentials."""
    store, upstream = sampled_project(tmp_path_factory.mktemp("sample"))
    with pytest.MonkeyPatch.context() as env:
        env.setenv("EXPLABS_API_KEY", "private-runtime-grant")
        env.setenv("EXPLABS_GATEWAY_BASE_URL", "https://private-runtime-host.invalid/v1")
        env.setenv("EXPLABS_ACTOR_MODEL", "private-runtime-actor")
        return HarborPackages(load_suite(store, upstream), ExportInput())


def test_visible_history_and_private_task_files(packages: HarborPackages, tmp_path: Path) -> None:
    """A multi-turn request keeps its original context but never discloses private answers."""
    root = packages.materialize(tmp_path / "dataset")
    assert packages.materialize(root) == root
    assert (
        HarborManifest.model_validate_json((root / "manifest.json").read_bytes())
        == packages.manifest
    )
    files = [p for p in root.rglob("*") if p.is_file()]
    assert len(files) == packages.report.files
    assert sum(p.stat().st_size for p in files) == packages.report.bytes_total
    assert packages.report.tasks == 2
    for packaged in packages.manifest.packages:
        task = root / "tasks" / packaged.slug
        for entry in packaged.files:
            path = task / entry.path
            assert stat.S_IMODE(path.stat().st_mode) == entry.mode
            data = path.read_bytes()
            assert sha256_bytes(data) == entry.sha256
            assert len(data) == entry.size_bytes
            assert b"private-runtime-" not in data
        config = tomllib.loads((task / "task.toml").read_text())
        assert config["metadata"]["harbor_mode"] == "simulation"
        assert "env" not in config["verifier"]
        assert "env" not in config["agent"]
        tests = task / "tests"
        assert (tests / "driver.py").read_bytes() == Path(driver.__file__).read_bytes()
        assert os.access(tests / "test.sh", os.X_OK)
        subprocess.run(["sh", "-n", "tests/test.sh"], cwd=task, check=True)
        binding = json.loads((tests / "task.json").read_bytes())
        assert binding["revision"] == packaged.task_ref.revision
        assert binding["judge_model"] == binding["simulator_model"]
        assert binding["judge_revision"] == binding["simulator_revision"]
        instruction = (task / "instruction.md").read_text()
        visible = json.loads(instruction.splitlines()[-1])
        assert visible["messages"] == binding["actor_messages"]
        assert visible["tools"] == binding["tools"]
        assert "tool_guides" not in instruction
        assert set(binding["tool_guides"]) == {t["function"]["name"] for t in visible["tools"]}
        assert "system_prompt" not in instruction
        assert "rubric" not in instruction
        if len(binding["actor_messages"]) == 1:
            assert "Provide the number." not in instruction
            assert "Provide the number." not in str(binding["reference"])
        else:
            assert "Provide the number." in instruction
            assert instruction.count("Order 42.") == 1
        assert "Resolve the particular order" in binding["reference"]["objective"]
        assert "Resolve the particular order" not in instruction
        assert "unrelated orders" not in instruction


def test_subset_archive_is_deterministic(packages: HarborPackages, tmp_path: Path) -> None:
    """ZIPs contain slug-rooted tasks with the very same executable bytes as directories."""
    selected = packages.task_refs[1:]
    package = packages.package(selected[0])
    destination = packages.materialize(tmp_path / "one", task_refs=selected)
    archive = packages.write_archive(tmp_path / "one.zip", task_refs=selected)
    duplicate = packages.write_archive(tmp_path / "other.zip", task_refs=selected)
    assert stat.S_IMODE(archive.stat().st_mode) == 0o600
    assert archive.read_bytes() == duplicate.read_bytes()
    with ZipFile(archive) as stream:
        assert len(stream.infolist()) == 1 + len(package.files)
        assert stream.read("manifest.json") == (destination / "manifest.json").read_bytes()
        for entry in package.files:
            member = f"{package.slug}/{entry.path}"
            assert stream.read(member) == (destination / "tasks" / member).read_bytes()
            assert stat.S_IMODE(stream.getinfo(member).external_attr >> 16) == entry.mode
    with pytest.raises(ValueError, match="destination exists"):
        packages.write_archive(archive)
    assert archive.read_bytes() == duplicate.read_bytes()


def test_conflicts_and_invalid_members_never_overwrite(
    packages: HarborPackages, tmp_path: Path
) -> None:
    """Reject modified files, extra directories and stale selections before publication."""
    destination = tmp_path / "exports"
    ref = packages.task_refs[0].model_copy(update={"revision": "f" * 64})
    with pytest.raises(ValueError, match="revision"):
        packages.materialize(destination, task_refs=(ref,))
    assert not destination.exists()
    packages.materialize(destination)
    extra = destination / "extra"
    extra.mkdir()
    with pytest.raises(ValueError, match="destination differs"):
        packages.materialize(destination)
    extra.rmdir()
    manifest = destination / "manifest.json"
    manifest.write_bytes(b"changed")
    with pytest.raises(ValueError, match="destination differs"):
        packages.materialize(destination)
    assert manifest.read_bytes() == b"changed"
    target = tmp_path / "other"
    target.mkdir()
    alias = tmp_path / "link"
    alias.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        packages.materialize(alias)
    assert not any(target.iterdir())
