"""Exercise reproducible selection and authored binding against approved private worlds."""

import pytest

from exp.build.analyze.tests.support import analyzed_project
from exp.build.ground.contracts import Grounding, GroundInput
from exp.build.ground.service import execute_ground, load_grounding, plan_ground
from exp.build.sample.contracts import SampleInput, ScoreFilter, ScoreKey, TaskInput
from exp.build.sample.engine import sample_tasks
from exp.build.sample.rubrics import Rubric, RubricCheck


@pytest.fixture(scope="module")
def grounding(tmp_path_factory: pytest.TempPathFactory) -> Grounding:
    """Expose the same public snapshot to several independent in-memory callers."""
    path = tmp_path_factory.mktemp("selection")
    store, source = analyzed_project(path)
    inputs = GroundInput()
    ref = execute_ground(store, source, inputs, plan_ground(store, source, inputs))
    result = load_grounding(store, ref)
    store.paths.root.rename(path / "offline")
    return result


def test_query_order_scores_and_unknown_inputs(grounding: Grounding) -> None:
    """Seeded selection respects stable order, exact pins, filters and requested counts."""
    (ref,) = grounding.usable_environments
    evidence = grounding.sampling_evidence(ref)
    request_ids = tuple(r.request_id for r in evidence.requests)
    exact = SampleInput(request_ids=request_ids[::-1])
    explicit = sample_tasks(grounding, exact)
    assert tuple(t.origin.request_id for t in explicit.tasks) == exact.request_ids
    assert sample_tasks(grounding, exact) == explicit
    assert explicit.report.requests == explicit.report.tasks == 2
    policy = SampleInput(
        filters=(
            ScoreFilter(bank="environment", question_id="account", maximum=0.1),
            ScoreFilter(bank="shared_errors", question_id="wrong", minimum=0.5),
        ),
        rank_by=ScoreKey(
            bank="environment", question_id="refund", revision=evidence.environment_bank.revision
        ),
        limit=3,
    )
    matched = sample_tasks(grounding, policy)
    assert len(matched.tasks) == 2 and matched.report.shortfall == 1
    assert [t.origin.request_id for t in matched.tasks] == sorted(request_ids)
    assert matched.suite_ref != explicit.suite_ref
    assert {t.ref for t in matched.tasks} == {t.ref for t in explicit.tasks}
    chosen = SampleInput(seed=41, limit=1)
    draw = sample_tasks(grounding, chosen)
    assert len(draw.tasks) == 1
    assert sample_tasks(grounding, chosen).suite_ref == draw.suite_ref
    with pytest.raises(ValueError, match="Only 1 usable"):
        sample_tasks(grounding, SampleInput(limit=1, required_count=2))
    with pytest.raises(ValueError, match="Only 0 usable"):
        sample_tasks(
            grounding,
            SampleInput(
                filters=(ScoreFilter(bank="environment", question_id="account", minimum=0.5),)
            ),
        )
    with pytest.raises(ValueError, match="revision"):
        sample_tasks(
            grounding,
            SampleInput(
                rank_by=ScoreKey(bank="environment", question_id="refund", revision="0" * 64)
            ),
        )
    with pytest.raises(ValueError, match="Unknown question"):
        sample_tasks(
            grounding, SampleInput(rank_by=ScoreKey(bank="family_errors", question_id="wrong"))
        )
    with pytest.raises(ValueError, match="unsupported request"):
        sample_tasks(grounding, SampleInput(request_ids=("unknown",)))
    with pytest.raises(ValueError, match="environment"):
        sample_tasks(grounding, SampleInput(environment_ids=("unknown",)))


def test_authored_cases_revisions_and_grading(grounding: Grounding) -> None:
    """Bind private facts and shared checks while retaining only explicit parent links."""
    (ref,) = grounding.usable_environments
    parent = grounding.sampling_evidence(ref).requests[0]
    check = RubricCheck(check_id="account", label="Correct ID", question="Did the actor find it?")
    shared = RubricCheck(
        check_id="brevity", label="Brevity", question="Was the answer concise?", role="supporting"
    )
    manual = TaskInput(
        environment_id=ref.environment_id,
        task_id="jordan",
        request="Which Jordan?",
        history=({"role": "system", "content": "Find a customer."},),
        initial_state={"answer": "acct_17"},
        goal="Find acct_17",
        permissions={"read": True},
        policy={"require_evidence": True},
        rubric=Rubric(checks=(check,), instructions="Check the ID."),
    )
    variant = manual.model_copy(
        update={"task_id": "variant", "kind": "derived", "parent_request_id": parent.request_id}
    )
    settings = SampleInput(
        include_recorded=False,
        authored=(manual, variant),
        shared_checks=(shared,),
        max_turns=4,
        max_actions=3,
        instructions="Private guidance.",
    )
    suite = sample_tasks(grounding, settings)
    first, derived = suite.tasks
    assert not first.origin.trace_refs and first.origin.conversation_id is None
    assert derived.origin.request_id == parent.request_id
    assert derived.origin.leakage_group_id == parent.leakage_group_id
    assert derived.origin.trace_refs == tuple(t.trace_ref for t in parent.traces)
    assert first.initialization.goal == "Find acct_17"
    assert first.initialization.permissions == {"read": True}
    assert first.initialization.policy == {"require_evidence": True}
    assert first.actor.messages[0]["role"] == "system"
    assert "acct_17" not in first.actor.model_dump_json()
    assert "Private guidance." not in first.actor.model_dump_json()
    assert first.grading.rubric.instructions == "Private guidance.\nCheck the ID."
    assert first.grading.rubric.checks == (shared, check)
    assert first.grading.rubric.reward({"brevity": False, "account": True}) == 1
    assert first.episode.max_actions == 3 and first.episode.max_turns == 4
    changed = sample_tasks(grounding, settings.model_copy(update={"max_actions": 2}))
    assert changed.tasks[0].ref.task_id == first.ref.task_id
    assert changed.tasks[0].ref.revision != first.ref.revision
    recorded = sample_tasks(
        grounding,
        SampleInput(
            request_ids=(parent.request_id,),
            recorded_rubrics={parent.request_id: Rubric(checks=(check,))},
        ),
    )
    assert recorded.tasks[0].grading.rubric.checks == (check,)
    with pytest.raises(ValueError, match="rubric target"):
        sample_tasks(grounding, SampleInput(recorded_rubrics={"missing": Rubric(checks=(check,))}))
    with pytest.raises(ValueError, match="task history"):
        sample_tasks(
            grounding,
            SampleInput(
                authored=(
                    manual.model_copy(
                        update={
                            "history": ({"role": "unknown", "content": "question"},),
                        }
                    ),
                )
            ),
        )
    with pytest.raises(ValueError, match="supported parent"):
        sample_tasks(
            grounding,
            SampleInput(authored=(variant.model_copy(update={"parent_request_id": "wrong"}),)),
        )
    with pytest.raises(ValueError, match="overall grading"):
        sample_tasks(
            grounding,
            SampleInput(authored=(manual.model_copy(update={"rubric": Rubric(checks=(shared,))}),)),
        )
