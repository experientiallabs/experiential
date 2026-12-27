"""Exercise the sampling stage using real immutable predecessor checkpoints."""

from pathlib import Path

import pytest

from exp.build.analyze.service import execute_analyze, plan_analyze
from exp.build.analyze.tests.support import (
    KEY_ENV,
    FixtureGateway,
    analyzed_project,
    fixed_input,
    tool,
)
from exp.build.base.checkpoints import load_checkpoint
from exp.build.base.contracts import BuildStage
from exp.build.ground.contracts import GroundInput
from exp.build.ground.service import execute_ground, plan_ground
from exp.build.prepare.service_test import conversation, execute, source_file
from exp.build.sample.contracts import SampleInput
from exp.build.sample.service import SampleStage, execute_sample, load_suite, plan_sample
from exp.common.core.artifacts import ArtifactInput, JsonObject
from exp.common.project import ProjectStore


def sampled_project(tmp_path: Path) -> tuple[ProjectStore, ArtifactInput]:
    """Build two interactive tasks from one conversation without live model access."""
    store, analysis = analyzed_project(tmp_path)
    ground = GroundInput(compiler_model=None, review_mode="disabled")
    upstream = execute_ground(store, analysis, ground, plan_ground(store, analysis, ground))
    inputs = SampleInput()
    preview = plan_sample(store, upstream, inputs)
    return store, execute_sample(store, upstream, inputs, preview)


def test_ground_to_sampling_roundtrip(tmp_path: Path) -> None:
    """Only earlier messages appear in each actor view. Unanswered prompts remain usable."""
    store, ref = sampled_project(tmp_path)
    (tmp_path / "orders.json").unlink()
    suite = load_suite(store, ref)
    assert suite.checkpoint == ref
    assert len(suite.task_refs) == 2
    assert suite.report.tasks == 2
    first, followup = sorted(
        (suite.resolve(task) for task in suite.task_refs), key=lambda t: len(t.actor.messages)
    )
    assert first.actor.messages == ({"role": "user", "content": "Refund my order."},)
    assert followup.actor.request == "Order 42."
    assert followup.actor.messages[1]["content"] == "Provide the number."
    assert len(followup.actor.messages) == 3
    assert followup.simulation.environment == first.simulation.environment
    assert first.weight == followup.weight == 0.5
    assert first.ref != followup.ref
    assert first.origin.leakage_group_id == followup.origin.leakage_group_id
    with pytest.raises(ValueError, match="revision"):
        suite.resolve(first.ref.model_copy(update={"revision": "0" * 64}))
    first.actor.messages[0].clear()
    assert suite.resolve(first.ref).actor.messages[0]["content"] == "Refund my order."
    assert first.grading.reference and "Provide the number." in str(first.grading.reference)
    assert followup.grading.reference is None
    marker = load_checkpoint(store.artifacts, ref, stage=BuildStage.SAMPLE)
    assert marker.upstream is not None
    inputs = SampleInput()
    plan = plan_sample(store, marker.upstream, inputs)
    assert plan.checkpoint == ref
    assert execute_sample(store, marker.upstream, inputs, plan) == ref
    with pytest.raises(ValueError, match="preview changed"):
        execute_sample(store, marker.upstream, SampleInput(limit=1), plan)
    with pytest.raises(ValueError, match="digest"):
        load_suite(store, ref.model_copy(update={"sha256": "0" * 64}))


def test_interactive_tool_sample_uses_only_approved_private_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep repeated lookup results, errors and answers private and preserve redaction."""
    source = source_file(tmp_path, [{**conversation(secret=True), "tools": [tool()]}])
    store, prep = execute(tmp_path / "tool-root", source)
    source.path.unlink()
    options = fixed_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    analysis = execute_analyze(
        store, prep, options, plan_analyze(store, prep, options), transport=FixtureGateway()
    )
    monkeypatch.delenv(KEY_ENV)
    ground = GroundInput(compiler_model=None, review_mode="disabled")
    upstream = execute_ground(store, analysis, ground, plan_ground(store, analysis, ground))
    stage = SampleStage()
    assert stage.plan(store).blockers
    assert not stage.plan(store, predecessor_scheduled=True).blockers
    before = store.artifacts.list_ids()
    plan = stage.plan(store, input_checkpoint=upstream)
    assert plan.estimated_cost_usd == 0 and not plan.blockers
    assert store.artifacts.list_ids() == before
    checkpoint = stage.execute(store, plan)
    suite = load_suite(store, checkpoint)
    (ref,) = suite.task_refs
    task = suite.resolve(ref)
    assert "lookup" in str(task.actor.tools)
    assert len(task.actor.messages) == 1
    assert "failed lookup" not in task.actor.model_dump_json()
    assert task.grading.reference is not None
    transitions = task.grading.reference["transitions"]
    assert isinstance(transitions, list) and len(transitions) == 2
    assert all(isinstance(t, dict) and t["failed"] for t in transitions)
    assert "failed lookup" in str(transitions)
    assert "sensitive-value" not in task.model_dump_json()
    assert "effects" in {check.check_id for check in task.grading.rubric.checks}


def test_recorded_tool_scope_is_independent_of_other_family_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep conversational requests without granting them tools from other recordings."""
    credit: JsonObject = {
        "type": "function",
        "function": {
            "name": "credit",
            "description": "Credit an order.",
            "parameters": {"type": "object"},
        },
    }
    rows: list[JsonObject] = [
        {
            "id": "declared",
            "messages": [{"role": "user", "content": "Credit order."}],
            "tools": [credit],
        },
        {"id": "empty", "messages": [{"role": "user", "content": "Explain order."}], "tools": []},
        {"id": "missing", "messages": [{"role": "user", "content": "Describe order."}]},
        {**conversation(), "tools": [tool()]},
    ]
    store, prepared = execute(tmp_path / "root", source_file(tmp_path, rows))
    inputs = fixed_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    analysis = execute_analyze(
        store, prepared, inputs, plan_analyze(store, prepared, inputs), transport=FixtureGateway()
    )
    ground = GroundInput(compiler_model=None)
    upstream = execute_ground(store, analysis, ground, plan_ground(store, analysis, ground))
    options = SampleInput()
    ref = execute_sample(store, upstream, options, plan_sample(store, upstream, options))
    suite = load_suite(store, ref)
    tasks = {task.actor.request: task for task in map(suite.resolve, suite.task_refs)}
    assert len(tasks) == 4 and len(suite.report.environments) == 4
    assert tasks["Credit order."].actor.tools == (credit,)
    for prompt in ("Explain order.", "Describe order."):
        assert tasks[prompt].actor.tools == ()
        assert tasks[prompt].simulation.environment.tools == ()
    observed = tasks["Find the order twice"]
    assert len(observed.simulation.environment.tools) == 1
    (lookup,) = observed.actor.tools
    assert "lookup" in str(lookup) and "credit" not in str(lookup)
    assert "effects" in {c.check_id for c in observed.grading.rubric.checks}


def test_sample_preserves_per_request_declarations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two versions of a function may have no unambiguous family default."""
    rows: list[JsonObject] = []
    for kind in ("integer", "string"):
        rows.append(
            {
                "id": kind,
                "messages": [{"role": "user", "content": f"Fetch a {kind} record"}],
                "tools": [
                    {
                        "name": "lookup",
                        "description": "Read a record",
                        "input_schema": {"type": "object", "properties": {"id": {"type": kind}}},
                    }
                ],
            }
        )
    store, prepared = execute(tmp_path / "root", source_file(tmp_path, rows))
    inputs = fixed_input()
    monkeypatch.setenv(KEY_ENV, "fixture")
    analysis = execute_analyze(
        store, prepared, inputs, plan_analyze(store, prepared, inputs), transport=FixtureGateway()
    )
    options = GroundInput(compiler_model=None)
    upstream = execute_ground(store, analysis, options, plan_ground(store, analysis, options))
    spec = SampleInput()
    checkpoint = execute_sample(store, upstream, spec, plan_sample(store, upstream, spec))
    suite = load_suite(store, checkpoint)
    tasks = [suite.resolve(ref) for ref in suite.task_refs]
    assert len(tasks) == 2
    for task in tasks:
        assert not task.simulation.environment.tools
        (declared,) = task.actor.tools
        assert "lookup" in str(declared) and task.actor.request.split()[2] in str(declared)
