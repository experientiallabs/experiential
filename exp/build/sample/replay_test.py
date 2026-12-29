"""Turn-level replay inputs with private targets and conversation weighting."""

from collections import Counter

import pytest

from exp.build.prepare.replay import ReplayInput, classify_replay_inputs
from exp.build.sample.replay import replay_cases


def test_every_complete_turn_gets_only_its_recorded_prefix() -> None:
    """Answers are inputs to later tasks only and dangling turns are never graded."""
    corpus = classify_replay_inputs(
        [
            ReplayInput(
                trace_id="long",
                messages=(
                    {"role": "system", "content": "rules"},
                    {"role": "developer", "content": "tone"},
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "a1"},
                    {"role": "user", "content": "u2"},
                    {"role": "assistant", "content": "a2"},
                    {"role": "user", "content": "u3"},
                ),
            ),
            ReplayInput(
                trace_id="short",
                messages=(
                    {"role": "user", "content": "question"},
                    {"role": "assistant", "content": "answer"},
                ),
            ),
        ]
    )
    a, b, c = replay_cases(corpus)
    assert a.trace_id == b.trace_id == "long"
    assert (a.recorded_answer, b.recorded_answer) == ("a1", "a2")
    assert [m.content for m in a.messages] == ["rules", "tone", "u1"]
    assert [m.content for m in b.messages] == ["rules", "tone", "u1", "a1", "u2"]
    assert b.task.instruction == "u2"
    assert b.task.reference_answer is None
    assert b.task.initial_context["messages"] == [m.model_dump() for m in b.messages[:-1]]
    assert a.task.task_id != b.task.task_id
    assert a.task.lineage_group_id == b.task.lineage_group_id
    assert a.task.partition == b.task.partition == "fit"
    assert a.task.workload_weight == b.task.workload_weight == 0.5
    assert c.task.workload_weight == 1
    assert c.task.source_trace_ids == ("short",)
    assert "a2" not in [m.content for m in b.messages]
    assert len(replay_cases(corpus)) == 3


def test_two_requests_with_one_conversation_have_one_vote() -> None:
    """Separate trace IDs can name different requests in the same source conversation."""
    traces = [
        ReplayInput(
            trace_id=t,
            conversation_id="conversation",
            messages=(
                {"role": "user", "content": t},
                {"role": "assistant", "content": "answer"},
            ),
        )
        for t in ("left", "right")
    ]
    a, b = replay_cases(classify_replay_inputs(traces))
    assert a.task.workload_weight == b.task.workload_weight == 0.5
    assert a.task.lineage_group_id == b.task.lineage_group_id


def test_user_turns_do_not_borrow_an_older_reference() -> None:
    """An earlier assistant reply cannot be the answer to a trailing prompt."""
    corpus = classify_replay_inputs(
        [
            ReplayInput(
                trace_id="a",
                messages=(
                    {"role": "assistant", "content": "intro"},
                    {"role": "user", "content": "question"},
                ),
            )
        ]
    )
    assert replay_cases(corpus) == ()


def test_seeded_cap_renormalizes_only_selected_conversations() -> None:
    """The selected set is reproducible across input order and ignores dangling turns."""
    records = [
        ReplayInput(
            trace_id=str(i),
            messages=(
                {"role": "user", "content": f"first {i}"},
                {"role": "assistant", "content": "a"},
                {"role": "user", "content": "second"},
                {"role": "assistant", "content": "b"},
                {"role": "user", "content": "draft"},
            ),
        )
        for i in range(8)
    ]
    corpus = classify_replay_inputs(records)
    subset = replay_cases(corpus, max_cases=10, seed=7)
    shuffled = replay_cases(classify_replay_inputs(reversed(records)), max_cases=10, seed=7)
    assert len(subset) == 10
    assert {c.task.task_id for c in subset} == {c.task.task_id for c in shuffled}
    assert {c.task.task_id for c in subset} != {
        c.task.task_id for c in replay_cases(corpus, max_cases=10, seed=1)
    }
    counts = Counter(c.trace_id for c in subset)
    for case in subset:
        assert case.task.workload_weight == 1 / counts[case.trace_id]
        assert case.task.instruction != "draft"
    assert replay_cases(corpus, max_cases=0) == ()
    with pytest.raises(ValueError, match="max_cases"):
        replay_cases(corpus, max_cases=-1)
