"""Exercise largest-first planning with real packet sizes and no model access."""

import pytest

from exp.build.analyze.errors.compression import plan_review
from exp.build.analyze.errors.context import Window
from exp.build.analyze.errors.evidence import Trajectory
from exp.build.analyze.errors.pipeline_test import actor, recording


@pytest.mark.parametrize(
    ("context", "expected"),
    [(131072, []), (48000, [2]), (32000, [2, 0]), (14000, [2, 0, 3])],
)
def test_stop_after_the_first_fitting_prefix(context: int, expected: list[int]) -> None:
    """A larger window retains the same observations in full without a fixed size cutoff."""
    corpus = recording(15000, 500, 19000, 12500)
    engine = actor(context)
    trace = Trajectory(corpus, corpus.evidence.requests[0])
    actions = list(trace.turns())
    data = trace.request_data()
    assert data
    plan = plan_review(data, actions, engine.requests, engine.turns)
    assert plan and plan.request.shortened == bool(expected)
    assert [i for i, _, _ in plan.selected] == expected
    assert engine.requests.fits(plan.request.data)
    assert plan.request.data["resolution"] == "Delivery completed."
    for i, action in enumerate(actions):
        if i in expected:
            assert "result" not in action.step
            assert "queued" in str(action.step["references"])
            assert action.step["tags"] == list(engine.turns.questions)
        else:
            assert "tags" not in action.step and action.step["result"] == action.action.result
    if expected:
        last = actions[expected[-1]]
        last.step.pop("tags")
        last.step.pop("references")
        last.step.pop("shortened", None)
        last.step["result"] = last.action.result
        assert not engine.requests.fits(data)


def test_ties_choose_earliest_action_and_missing_observations_never_get_tags() -> None:
    """Use token size and source order only, including a failed first action."""
    corpus = recording(16000, 16000, 24000)
    request = corpus.evidence.requests[0]
    first, _, last, _ = request.call_ids
    for cid, changes in (
        (first, {"failed": True}),
        (last, {"result_span_id": None}),
    ):
        call = corpus.calls[cid]
        changed = call.actions[0].model_copy(update=changes)
        corpus.calls[cid] = call.model_copy(update={"actions": (changed,)})
    engine = actor()
    trace = Trajectory(corpus, request)
    actions = list(trace.turns())
    data = trace.request_data()
    assert data
    plan = plan_review(data, actions, engine.requests, engine.turns)
    assert plan and [i for i, _, _ in plan.selected] == [0]
    assert actions[0].step["failed"] and "result" in actions[1].step
    assert actions[2].step["observed"] is False and "tags" not in actions[2].step


def test_ordinary_results_do_not_require_an_action_window_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not even build a fitted action payload on a request that fits intact."""
    corpus = recording(6000, 7000, 4000, 80)
    trace = Trajectory(corpus, corpus.evidence.requests[0])
    turns = list(trace.turns())
    data = trace.request_data()
    assert data

    def reject(*args: object) -> None:
        """Action sizing must never run on this path."""
        pytest.fail("Unexpected action fit")

    monkeypatch.setattr(Window, "fit_action", reject)
    engine = actor()
    plan = plan_review(data, turns, engine.requests, engine.turns)
    assert plan and not plan.selected and not plan.request.shortened
