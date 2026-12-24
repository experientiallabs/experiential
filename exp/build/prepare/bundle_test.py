"""Round trips for a single verified preparation and its private trace evidence."""

import json
from pathlib import Path

import pytest

from exp.build.prepare.bundle import restore_prepare_bundle, write_prepare_bundle
from exp.build.prepare.contracts import PrepareInput
from exp.build.prepare.service import execute_prepare, load_prepared_evidence, plan_prepare
from exp.common.project import ProjectStore


def test_bundle_moves_one_import_without_the_original_sources(tmp_path: Path) -> None:
    """Fresh storage receives the same graph without the unrelated project import."""
    source = tmp_path / "input.json"
    origin = ProjectStore(tmp_path / "source", "work")
    inputs = PrepareInput(path=source, source="chat-json")
    for message in ("unrelated-record", "Which order?"):
        source.write_text(
            json.dumps({"id": "case", "messages": [{"role": "user", "content": message}]})
        )
        preview = plan_prepare(origin, inputs)
        ref = execute_prepare(origin, inputs, preview)
    before = load_prepared_evidence(origin, ref)
    source.unlink()
    bundle = tmp_path / "transfer.json"
    write_prepare_bundle(origin, ref, bundle)
    assert "unrelated-record" not in bundle.read_text()
    destination = ProjectStore(tmp_path / "fresh", "restored")
    assert restore_prepare_bundle(destination, bundle) == ref
    assert restore_prepare_bundle(destination, bundle) == ref
    assert before == load_prepared_evidence(destination, ref)
    assert before.counts.unanswered == 1
    restored = tmp_path / "again.json"
    write_prepare_bundle(destination, ref, restored)
    assert restored.read_bytes() == bundle.read_bytes()
    assert bundle.stat().st_mode & 0o077 == 0
    write_prepare_bundle(destination, ref, bundle)


def test_corrupt_bundle_never_initializes_a_workspace(tmp_path: Path) -> None:
    """Refuse mutated trace content and never overwrite an unrelated destination file."""
    source = tmp_path / "input.json"
    source.write_text(
        '{"id":"record","messages":[{"role":"user","content":"question"},{"role":"assistant","content":"answer"}]}'
    )
    store = ProjectStore(tmp_path / "original", "work")
    inputs = PrepareInput(path=source, source="chat-json")
    ref = execute_prepare(store, inputs, plan_prepare(store, inputs))
    with pytest.raises(ValueError, match="exists"):
        write_prepare_bundle(store, ref, source)
    bundle = tmp_path / "transfer.json"
    write_prepare_bundle(store, ref, bundle)
    pin = ref.model_copy(update={"sha256": "0" * 64})
    root = tmp_path / "clean"
    with pytest.raises(ValueError, match="bundle"):
        restore_prepare_bundle(ProjectStore(root, "work"), bundle, expected=pin)
    assert not root.exists()
    bundle.write_bytes(bundle.read_bytes().replace(b"question", b"changed"))
    with pytest.raises(ValueError, match="bundle"):
        restore_prepare_bundle(ProjectStore(root, "work"), bundle)
    assert not root.exists()
