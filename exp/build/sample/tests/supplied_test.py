"""Check in-memory task inputs and rubric validation before any paid work."""

from pathlib import Path

import pytest

from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import KEY_ENV, FixtureGateway, fixed_input, settings, tool
from exp.build.base.contracts import BuildStage
from exp.build.bundle import read_build_bundle, write_build_bundle
from exp.build.ground.contracts import GroundInput
from exp.build.ground.service import execute_ground, load_grounding, plan_ground
from exp.build.prepare.service_test import execute, source_file
from exp.build.sample import Rubric, RubricCheck, SampleInput, Scenario
from exp.build.sample.authoring.batch_test import project, response
from exp.build.sample.authoring.contracts import RubricDraft
from exp.build.sample.authoring.contracts_test import proposal
from exp.build.sample.engine import recorded_id, select_candidates
from exp.build.sample.service import execute_sample, load_sample, load_suite, plan_sample
from exp.common.core.artifacts import JsonObject
from exp.common.project import ProjectStore
from exp.runtime.models.gateway import GatewayCallError
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.scripted import ScriptedJsonTransport


def check(check_id: str = "delivery") -> RubricCheck:
    """Define one owner-controlled criterion with an externally stable identity."""
    return RubricCheck(check_id=check_id, label="Delivery", question="Was the request resolved?")


def test_supplied_cases_are_explicit_and_independent_of_recorded_selection() -> None:
    """A complete case takes no author, and automatic selection remains the no-input default."""
    case = Scenario(
        task_id="scenario-123",
        request="Inspect the order.",
        initial_state={"order": 1},
        tools=({"name": "lookup", "input_schema": {"type": "object"}},),
    )
    assert SampleInput().include_recorded
    assert not SampleInput(scenarios=(case,)).include_recorded
    complete = SampleInput(scenarios=(case,), rubric=Rubric(checks=(check(),)))
    assert not complete.needs_authoring
    assert SampleInput(scenarios=(case,), include_recorded=True).needs_authoring
    with pytest.raises(ValueError, match="unique"):
        SampleInput(scenarios=(case, case))
    with pytest.raises(ValueError, match="recorded"):
        SampleInput(scenarios=(case,), limit=1)
    with pytest.raises(ValueError, match="scenario"):
        SampleInput(include_recorded=False)


def test_rubric_authorities_do_not_silently_conflict() -> None:
    """Reject duplicate IDs, conflicting policies and ignored targets before preview."""
    rubric = Rubric(checks=(check(),))
    with pytest.raises(ValueError, match="complete"):
        SampleInput(rubric=rubric, extra_checks=(check("extra"),))
    with pytest.raises(ValueError, match="unique"):
        SampleInput(extra_checks=(check(), check()))
    with pytest.raises(ValueError, match="reserved"):
        SampleInput(extra_checks=(check("check-1"),))
    with pytest.raises(ValueError):
        SampleInput.model_validate({"rubric": {**rubric.model_dump(), "task_id": "unknown"}})


def test_complete_cases_roundtrip_with_no_gateway_and_no_recorded_candidates(
    tmp_path: Path,
) -> None:
    """Bind by exact world or normalized declarations, without widening access or changing state."""
    store, ref, _ = project(tmp_path)
    ground = load_grounding(store, ref)
    (world,) = ground.usable_environments
    rubric = Rubric(checks=(check(),))
    case = Scenario(
        task_id="scenario-test",
        request=" Inspect 42. ",
        initial_state={"orders": [42]},
        environment=world,
        expected_answer={"status": "not available"},
        rubric=rubric,
    )
    other = Scenario(
        task_id="scenario-next",
        request="Inspect 52.",
        initial_state={"orders": [52]},
        tools=(
            {"name": "lookup", "description": "Order lookup.", "input_schema": {"type": "object"}},
        ),
        rubric=rubric,
    )
    inputs = SampleInput(scenarios=(case, other), authoring=None, max_usd=0)
    plan = plan_sample(store, ref, inputs)
    assert plan.supplied == 2 and plan.report.requests == plan.report.selected == plan.calls == 0
    saved = execute_sample(store, ref, inputs, plan)
    suite = load_suite(store, saved)
    assert [t.task_id for t in suite.task_refs] == [case.task_id, other.task_id]
    first, second = (suite.resolve(t) for t in suite.task_refs)
    assert first.weight == second.weight == 1.0
    assert first.actor.tools == () and second.actor.tools == (tool(),)
    assert first.grading.reference == {"expected_answer": case.expected_answer}
    assert first.simulation.initial_state == case.initial_state
    assert not first.origin.request_id and first.origin.kind == "authored"
    first.simulation.initial_state.clear()
    assert suite.resolve(first.ref).simulation.initial_state == case.initial_state
    package = tmp_path / "private.json"
    write_build_bundle(store, BuildStage.SAMPLE, saved, package)
    fresh = ProjectStore(tmp_path / "copy", "restored")
    assert read_build_bundle(package, BuildStage.SAMPLE, destination=fresh, expected=saved) == saved
    restored = load_suite(fresh, saved)
    assert restored.suite_ref == suite.suite_ref and restored.resolve(first.ref) == suite.resolve(
        first.ref
    )
    assert not load_sample(fresh, saved).selection.candidates


def test_invalid_and_ambiguous_scenarios_fail_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject unsupported, widened, stale or ambiguous bindings even in a mixed suite."""
    rows: list[JsonObject] = [
        {"id": f"row-{i}", "tools": tools, "messages": [{"role": "user", "content": f"Order {i}."}]}
        for i, tools in enumerate(([tool()], [tool(), tool("refund")]))
    ]
    store, prep = execute(tmp_path / "root", source_file(tmp_path, rows))
    config = fixed_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    analysis = execute_analyze(
        store, prep, config, plan_analyze(store, prep, config), transport=FixtureGateway()
    )
    g = GroundInput(compiler_model=None)
    ref = execute_ground(store, analysis, g, plan_ground(store, analysis, g))
    monkeypatch.delenv(KEY_ENV)
    ground = load_grounding(store, ref)
    assert len(ground.usable_environments) == 2
    pin = ground.usable_environments[0]
    selection = select_candidates(ground, SampleInput())
    candidate_id = recorded_id(selection.candidates[0])
    case = Scenario(task_id="scenario-a", request="Lookup 42.", initial_state={}, tools=(tool(),))
    bound = case.model_copy(update={"environment": pin})
    before = store.artifacts.list_ids()
    for bad, msg in (
        (case, "Ambiguous"),
        (case.model_copy(update={"tools": (tool("unknown"),)}), "No usable"),
        (case.model_copy(update={"tools": (tool(), tool())}), "Duplicate"),
        (
            case.model_copy(
                update={
                    "tools": (
                        {
                            "name": "lookup",
                            "description": "Order lookup.",
                            "input_schema": {"type": "object", "required": ["id"]},
                        },
                    )
                }
            ),
            "No usable",
        ),
        (bound.model_copy(update={"task_id": candidate_id}), "Duplicate task"),
        (
            bound.model_copy(update={"environment": pin.model_copy(update={"revision": "0" * 64})}),
            "No usable",
        ),
        (bound.model_copy(update={"initial_state": {"large": "word " * 90000}}), "exceeds context"),
    ):
        with pytest.raises(ValueError, match=msg):
            plan_sample(
                store, ref, SampleInput(scenarios=(bad,), include_recorded=True, gateway=settings())
            )
    assert store.artifacts.list_ids() == before
    valid = SampleInput(scenarios=(bound,), rubric=Rubric(checks=(check(),)))
    task = load_sample(store, execute_sample(store, ref, valid, plan_sample(store, ref, valid)))
    assert task.authored and task.authored.tasks[0].environment == pin
    assert task.authored.tasks[0].actor.tools == (tool(),)


def test_mixed_resume_preserves_paid_rubrics_and_private_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused recorded generation resumes after the completed rubric-only request."""
    store, ref, _ = project(tmp_path)
    case = Scenario(
        task_id="scenario-a",
        request="Lookup 42.",
        initial_state={"order": 42},
        tools=(tool(),),
        expected_answer="grader-private",
    )
    inputs = SampleInput(
        scenarios=(case,), include_recorded=True, gateway=settings(), required_count=1
    )
    draft = proposal().task
    assert draft
    author = response(RubricDraft(checks=draft.checks).model_dump_json())
    http = ScriptedJsonTransport(
        [author, JsonHttpResponse(status_code=400, body={}, known_unbilled=True)]
    )
    monkeypatch.setenv(KEY_ENV, "fixture")
    with pytest.raises(GatewayCallError):
        execute_sample(store, ref, inputs, plan_sample(store, ref, inputs), transport=http)
    resumed = plan_sample(store, ref, inputs)
    assert resumed.calls == 2 and resumed.accounted_usd > 0
    retry = ScriptedJsonTransport([response(proposal())])
    saved = execute_sample(store, ref, inputs, resumed, transport=retry)
    assert len(retry.requests) == 1 and "grader-private" not in str(http.requests)
    assert "rubric_author" in str(http.requests[0].payload)
    original = load_suite(store, saved)
    monkeypatch.delenv(KEY_ENV)
    updated = inputs.model_copy(
        update={"scenarios": (case.model_copy(update={"expected_answer": "different-private"}),)}
    )
    again = plan_sample(store, ref, updated)
    assert again.calls == 0 and again.output_id != resumed.output_id
    other = load_suite(store, execute_sample(store, ref, updated, again))
    assert original.task_refs[0] == other.task_refs[0]
    assert original.task_refs[1].task_id == other.task_refs[1].task_id == case.task_id
    assert original.task_refs[1].revision != other.task_refs[1].revision
    assert other.resolve(other.task_refs[1]).grading.reference == {
        "expected_answer": "different-private"
    }
    assert original.resolve(original.task_refs[1]).grading.reference == {
        "expected_answer": "grader-private"
    }


def test_individual_rubric_and_shared_checks_apply_to_their_own_tasks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep per-case policies exact and reuse a paid decision when only owner checks change."""
    store, ref, _ = project(tmp_path)
    policy = Rubric(checks=(check(),))
    first = Scenario(
        task_id="scenario-local",
        request="Review 42.",
        initial_state={"id": 42},
        tools=(tool(),),
        rubric=policy,
        expected_answer="private-local",
    )
    second = Scenario(
        task_id="scenario-generated",
        request="Review 43.",
        initial_state={"id": 43},
        tools=(tool(),),
        expected_answer="private-generated",
    )
    inputs = SampleInput(
        scenarios=(first, second), gateway=settings(), extra_checks=(check("owner"),)
    )
    draft = proposal().task
    assert draft
    transport = ScriptedJsonTransport(
        [response(RubricDraft(checks=draft.checks).model_dump_json())]
    )
    monkeypatch.setenv(KEY_ENV, "fixture")
    plan = plan_sample(store, ref, inputs)
    assert plan.calls == 2 and plan.supplied == 2
    saved = execute_sample(store, ref, inputs, plan, transport=transport)
    suite = load_suite(store, saved)
    assert len(transport.requests) == 1
    payload = str(transport.requests[0].payload)
    assert "Review 43." in payload and "Review 42." not in payload
    assert "private-generated" not in payload and "private-local" not in payload
    a, b = suite.task_refs
    assert (a.task_id, b.task_id) == (first.task_id, second.task_id)
    assert suite.resolve(a).grading.rubric == policy
    assert suite.resolve(b).grading.rubric.checks[-1] == check("owner")
    changed = inputs.model_copy(update={"extra_checks": (check("other"),)})
    preview = plan_sample(store, ref, changed)
    assert preview.calls == 0
    revised = load_suite(store, execute_sample(store, ref, changed, preview))
    assert revised.task_refs[0] == a and revised.task_refs[1].revision != b.revision


def test_bad_supplied_rubric_never_drops_a_case_or_starts_recorded_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invalid rubric-only decision fails closed and cannot trigger duplicate spend."""
    store, ref, _ = project(tmp_path)
    case = Scenario(
        task_id="scenario-unresolved", request="Inspect 42.", initial_state={}, tools=(tool(),)
    )
    inputs = SampleInput(scenarios=(case,), include_recorded=True, gateway=settings())
    monkeypatch.setenv(KEY_ENV, "fixture")
    bad = ScriptedJsonTransport([response(proposal()), response(proposal())])
    plan = plan_sample(store, ref, inputs)
    with pytest.raises(ValueError, match="scenario-unresolved"):
        execute_sample(store, ref, inputs, plan, transport=bad)
    assert len(bad.requests) == 2 and all("rubric_author" in str(r.payload) for r in bad.requests)
    assert not store.artifacts.exists(plan.output_id)
    with pytest.raises(ValueError, match="scenario-unresolved"):
        plan_sample(store, ref, inputs)
