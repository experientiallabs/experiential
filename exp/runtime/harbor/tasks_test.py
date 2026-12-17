"""Directory and archive integrity checks without a sandbox."""

from pathlib import Path
from zipfile import ZipFile

import pytest

from exp.build.export.contracts import ExportInput
from exp.build.export.packages import HarborPackages
from exp.build.sample.service import load_suite
from exp.build.sample.service_test import sampled_project
from exp.runtime.harbor.tasks import load_dataset


def test_directory_and_zip_have_identical_pins(tmp_path: Path) -> None:
    """Check the public package boundary with a real, portable two-task export."""
    store, ref = sampled_project(tmp_path)
    packages = HarborPackages(load_suite(store, ref), ExportInput())
    folder = packages.materialize(tmp_path / "tasks")
    archive = packages.write_archive(tmp_path / "all.zip")
    dataset = load_dataset(folder)
    assert dataset == load_dataset(archive)
    assert len(dataset.tasks) == 2
    assert dataset.tasks[0].identity.revision == packages.task_refs[0].revision
    assert dataset.tasks[0].identity.simulator
    test = next(folder.glob("tasks/*/tests/test.sh"))
    test.write_text("exit 0")
    with pytest.raises(ValueError, match="manifest"):
        load_dataset(folder)


@pytest.mark.parametrize("bad", ["/tmp/task", "../file", "x/../file", "x//y", "A:\\file"])
def test_no_zip_path_escape(tmp_path: Path, bad: str) -> None:
    """Do not extract untrusted paths to inspect a ZIP."""
    z = tmp_path / "bad.zip"
    with ZipFile(z, "w") as writer:
        writer.writestr(bad, b"x")
    with pytest.raises(ValueError, match="paths"):
        load_dataset(z)


def test_unsafe_settings_and_links(tmp_path: Path) -> None:
    """No uploaded task can interpolate secrets or replace the runner's Compose policy."""
    folder = tmp_path / "task"
    for key in ("instruction.md", "tests/test.sh", "environment/Dockerfile"):
        f = folder / key
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("ok")
    config = folder / "task.toml"
    config.write_text('[verifier.env]\nTOKEN="${KEY}"')
    with pytest.raises(ValueError, match="host"):
        load_dataset(folder)
    config.write_text('schema_version="1.4"')
    (folder / "environment" / "docker-compose.yaml").write_text("services: {}")
    with pytest.raises(ValueError, match="Compose"):
        load_dataset(folder)
    (folder / "indirect").symlink_to(config)
    with pytest.raises(ValueError, match="symbolic"):
        load_dataset(folder)
