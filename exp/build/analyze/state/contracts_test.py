"""Exercise the integrity of persisted question definitions."""

import pytest
from pydantic import ValidationError

from exp.build.analyze.state.contracts import StateQuestion, StateVocabulary


def test_identity_binds_order_definitions_and_instructions() -> None:
    """Retain the meaning and order of each question across serialization."""
    a = StateQuestion(component_id="A", definition="First", instructions="First?")
    b = StateQuestion(component_id="B", definition="Second", instructions="Second?")
    bank = StateVocabulary.create((a, b))
    assert StateVocabulary.model_validate_json(bank.model_dump_json()) == bank
    assert StateVocabulary.create((b, a)).revision != bank.revision
    with pytest.raises(ValidationError):
        StateVocabulary.create((a, a))
    for field in ("definition", "instructions", "component_id"):
        changed = a.model_copy(update={field: "CHANGED"})
        with pytest.raises(ValidationError):
            StateVocabulary(components=(changed, b), revision=bank.revision)


def test_frozen_hierarchy_checks_parent_links_capacity_and_gate() -> None:
    """Reject broken paths even if their definitions have a matching digest."""
    root = StateQuestion(component_id="A", definition="First", instructions="First?")
    other = root.model_copy(update={"component_id": "B"})
    child = root.model_copy(update={"component_id": "C", "parents": ("A",), "level": 2})
    bank = StateVocabulary.create((root, other, child), route_threshold=0.5)
    assert bank.revision != StateVocabulary.create(bank.components, route_threshold=0.6).revision
    swapped = child.model_copy(update={"parents": ("B",)})
    assert (
        bank.revision
        != StateVocabulary.create((root, other, swapped), route_threshold=0.5).revision
    )
    with pytest.raises(ValidationError, match="identity"):
        StateVocabulary(components=bank.components, revision=bank.revision, route_threshold=0.6)
    with pytest.raises(ValidationError, match="threshold"):
        StateVocabulary.create(bank.components)
    for invalid in (
        (root, child, other),
        (root, child, child),
        (root, swapped),
        (root, child.model_copy(update={"level": 3})),
        (root, child.model_copy(update={"parents": ("A", "A")})),
        (root, child.model_copy(update={"parents": ()})),
    ):
        with pytest.raises(ValidationError):
            StateVocabulary.create(invalid, route_threshold=0.5)
    oversized = tuple(child.model_copy(update={"component_id": f"C{i}"}) for i in range(33))
    with pytest.raises(ValidationError, match="limit"):
        StateVocabulary.create((root, *oversized), route_threshold=0.5)
