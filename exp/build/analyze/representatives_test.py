"""Seeded selection, occurrence coverage and whole-group partitioning."""

import random

import pytest

from exp.build.analyze.representatives import assign_partitions, select_representatives
from exp.build.prepare.leakage import form_leakage_groups
from exp.build.prepare.replay import ReplayInput, classify_replay_inputs


def _request(i: int) -> ReplayInput:
    """Return a draft without a recorded answer."""
    return ReplayInput(
        trace_id=f"request-{i}", messages=({"role": "user", "content": f"task {i}"},)
    )


def test_sampling_is_order_independent_and_local() -> None:
    """A seed determines the same sample even after reordering input."""
    records = [_request(i) for i in range(80)]
    state = random.getstate()
    corpus = classify_replay_inputs(records)
    result = select_representatives(corpus, fit_budget=40, held_out_budget=10, seed=3)
    other = select_representatives(
        classify_replay_inputs(reversed(records)), fit_budget=40, held_out_budget=10, seed=3
    )
    assert other == result
    assert result != select_representatives(corpus, fit_budget=40, held_out_budget=10, seed=42)
    assert random.getstate() == state
    assert len(result.tasks) == len({case.task_id for case in result.tasks}) == 50
    assert all(not draft.replayable for draft in result.drafts)
    assert result.coverage.fit.selected_task_count == 40
    assert result.coverage.held_out.selected_task_count == 10
    assert result.coverage.split_separation_verified
    assert result.coverage.input_trace_count == result.coverage.eligible_trace_count == 80


def test_duplicate_requests_retain_sources_and_count_only_real_coverage() -> None:
    """Exact duplicates collapse to one draft with combined mass and a complete source."""
    original = ReplayInput(
        trace_id="completed",
        messages=(
            {"role": "user", "content": "task 1"},
            {"role": "assistant", "content": "safe"},
        ),
    )
    tool = ReplayInput(trace_id="tool", messages=({"role": "tool", "content": "no"},))
    result = select_representatives(
        classify_replay_inputs([_request(1), original, tool]), fit_budget=4
    )
    assert result.coverage.input_trace_count == 3
    assert result.coverage.eligible_trace_count == 2
    assert result.coverage.duplicate_trace_count == 1
    assert result.coverage.selected_task_count == 1
    assert result.drafts[0].replayable
    (case,) = result.tasks
    assert case.source_trace_ids == ("completed", "request-1")
    assert case.workload_weight == 2
    assert case.reference_answer is None
    assert "safe" not in case.model_dump_json()


def test_conversation_boundaries_precede_selection() -> None:
    """Every represented conversation has total weight one and a single split."""
    corpus = classify_replay_inputs(
        [
            _request(0),
            ReplayInput(
                trace_id="long",
                messages=(
                    {"role": "user", "content": "a"},
                    {"role": "assistant", "content": "b"},
                    {"role": "user", "content": "c"},
                ),
            ),
        ]
    )
    assigned = assign_partitions(
        form_leakage_groups(corpus), fit_budget=5, held_out_budget=5, seed=10
    )
    result = select_representatives(corpus, fit_budget=5, held_out_budget=5, seed=10)
    assert len(result.tasks) == 3
    assert {task.partition for task in result.tasks} == {"fit", "held_out"}
    assert all(assigned[t.lineage_group_id] == t.partition for t in result.tasks)
    assert sorted(t.workload_weight for t in result.tasks) == [0.5, 0.5, 1.0]
    repeated = [t for t in result.tasks if t.source_trace_ids == ("long",)]
    assert len({t.partition for t in repeated}) == 1


def test_zero_and_negative_budgets() -> None:
    """An empty budget selects nothing, and invalid counts are refused."""
    corpus = classify_replay_inputs([_request(1)])
    assert not select_representatives(corpus, fit_budget=0).tasks
    assert (
        select_representatives(corpus, fit_budget=0, held_out_budget=1).tasks[0].partition
        == "held_out"
    )
    with pytest.raises(ValueError, match="budget"):
        select_representatives(corpus, fit_budget=-1)


def test_capacity_shortfalls_do_not_break_a_conversation_across_splits() -> None:
    """One indivisible conversation cannot fill two splits even with enough turns."""
    traces = [_request(i).model_copy(update={"conversation_id": "one"}) for i in range(6)]
    result = select_representatives(
        classify_replay_inputs(traces), fit_budget=3, held_out_budget=3, seed=17
    )
    assert result.coverage.fit.eligible_task_count == 6
    assert result.coverage.held_out.selected_task_count == 0
    assert len(result.tasks) == 3
    assert sum(t.workload_weight for t in result.tasks) == pytest.approx(1)
    assert result.coverage.split_separation_verified


def test_empty_corpus_has_an_honest_zero_count() -> None:
    """No division by zero, fabricated representatives or padded draws."""
    result = select_representatives(classify_replay_inputs([]), fit_budget=4, held_out_budget=3)
    assert not result.tasks
    assert result.coverage.selected_task_count == 0
    assert result.coverage.duplicate_trace_count == 0
