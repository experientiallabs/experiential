"""Check immutable, exact selections and the supported packaging profile."""

import pytest

from exp.build.export.contracts import ExportInput
from exp.build.sample.contracts import TaskRef


def test_selection_uses_suite_order_and_rejects_unavailable_revisions() -> None:
    """Selection is a subset of active entries, preserving the frozen order."""
    first = TaskRef(task_id="case-a", revision="1" * 64)
    second = TaskRef(task_id="case-b", revision="2" * 64)
    refs = (first, second)
    assert ExportInput().select(refs) == refs
    assert ExportInput(task_refs=(second, first)).select(refs) == refs
    assert ExportInput(task_refs=(second,)).select(refs) == (second,)
    with pytest.raises(ValueError, match="revision"):
        ExportInput(task_refs=(first,)).select((second,))
    with pytest.raises(ValueError, match="revision"):
        ExportInput(task_refs=(second.model_copy(update={"revision": first.revision}),)).select(
            refs
        )
    with pytest.raises(ValueError, match="duplicate"):
        ExportInput(task_refs=(first, first))
    with pytest.raises(ValueError):
        ExportInput(task_refs=())


def test_unsupported_bindings_are_rejected() -> None:
    """An offline packaging stage cannot certify execution or publish private keys."""
    for request in ({"target": "other"}, {"verification": "executed"}, {"asset_policy": "public"}):
        with pytest.raises(ValueError):
            ExportInput.model_validate(request)
