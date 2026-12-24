"""Relationships between shared conversation IDs and exact request evidence."""

from exp.build.prepare.leakage import form_leakage_groups
from exp.build.prepare.replay import ReplayInput, classify_replay_inputs


def test_leakage_is_transitive_without_merging_history() -> None:
    """A duplicate request can connect two declared conversations across records."""
    records = [
        ReplayInput(
            trace_id=source,
            conversation_id=conversation,
            messages=(
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": source},
            ),
        )
        for source, conversation, prompt in (
            ("one", "left", "foo"),
            ("two", "left", "bar"),
            ("three", "right", "bar"),
            ("four", "right", "baz"),
            ("five", "other", "unrelated"),
        )
    ]
    corpus = classify_replay_inputs(records)
    groups = form_leakage_groups(corpus)
    assert len(groups) == 2
    assert groups == form_leakage_groups(classify_replay_inputs(reversed(records)))
    assert {frozenset(g.trace_ids) for g in groups} == {
        frozenset({"one", "two", "three", "four"}),
        frozenset({"five"}),
    }
    assert len(corpus.traces) == 5


def test_prompt_comparison_includes_history() -> None:
    """Identical requests made under different instructions need independent support."""
    corpus = classify_replay_inputs(
        [
            ReplayInput(
                trace_id=source,
                messages=(
                    {"role": "developer", "content": source},
                    {"role": "user", "content": "Proceed"},
                ),
            )
            for source in ("a", "b")
        ]
    )
    assert len(form_leakage_groups(corpus)) == 2
