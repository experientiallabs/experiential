"""Verify that decision prompts preserve all component definitions."""

from exp.build.analyze.state.vocabulary import vocabulary


def test_wire_questions_are_independent_and_ordered() -> None:
    """Mutating a wire projection cannot change a later call or a saved definition."""
    bank = vocabulary()
    wire = bank.questions
    assert tuple(wire) == tuple(c.component_id for c in bank.components)
    assert all(c.definition in wire[c.component_id] for c in bank.components)
    wire.clear()
    assert [len(bank.level_questions(i)) for i in (1, 2, 3)] == [5, 6, 6]
    assert len(bank.feature_ids) == 11 and len(bank.questions) == 17
    assert bank.level_questions(1) == vocabulary(depth=1).questions
    assert all(
        set(q.parents) <= set(bank.level_questions(q.level - 1))
        for q in bank.components
        if q.level > 1
    )
    assert bank.revision == vocabulary().revision


def test_integer_route_threshold_is_inclusive() -> None:
    """The maximum integer cutoff and its float form have identical identities."""
    assert vocabulary(route_threshold=1) == vocabulary(route_threshold=1.0)
