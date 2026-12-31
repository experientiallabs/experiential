"""Verify the text-only Ground handoff without depending on a specific family clusterer."""

import json
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from exp.build.analyze.tests.support import KEY_ENV, settings
from exp.build.export.contracts import ExportInput
from exp.build.export.service import execute_export, load_export, plan_export
from exp.build.ground.contracts import Grounding, SamplingEvidence
from exp.build.ground.service import load_grounding
from exp.build.sample import SampleInput, Scenario
from exp.build.sample.authoring.batch_test import project, response
from exp.build.sample.authoring.contracts import Criterion, Decision, Draft
from exp.build.sample.engine import recorded_id, select_candidates
from exp.build.sample.service import execute_sample, load_suite, plan_sample
from exp.build.sample.tests.owner_policy_test import _policy
from exp.common.core.artifacts import JsonObject
from exp.runtime.transport.scripted import ScriptedJsonTransport

_REQUEST = "  Translate 'good night' to French.\nUse one line.  "
_CONTEXT: JsonObject = {"locale": "fr", "private-note": {"line_limit": 1}}


def _text_ground(ground: Grounding, missing: bool) -> Grounding:
    """Expose one supported opening through a zero-operation Ground reader without an index."""
    (env,) = ground.usable_environments
    world = ground.environment(env)
    world = world.model_copy(
        update={
            "tools": (),
            "operations": (),
            "description": "Text questions and answers.",
            "coverage": world.coverage.model_copy(update={"operations": 0, "unobserved": 0}),
        }
    )
    member = ground.sampling_evidence(env).requests[0]
    item = member.input.model_copy(
        update={
            "tools": None if missing else [],
            "messages": ({"role": "user", "content": _REQUEST},),
            "context": _CONTEXT,
        }
    )
    member = member.model_copy(
        update={
            "input": item,
            "calls": (),
            "profile": member.profile.model_copy(update={"capabilities": (), "definitions": ()}),
            "environment_vector": (),
        }
    )
    (outcome,) = ground.outcomes
    reader = Mock(
        spec=Grounding,
        checkpoint=ground.checkpoint,
        usable_environments=(env,),
        outcomes=(outcome.model_copy(update={"environment": world}),),
    )
    reader.environment.return_value = world
    reader.sampling_evidence.return_value = SamplingEvidence(
        environment_ref=env, requests=(member,), capabilities=()
    )
    reader.transition_index.return_value = None
    return reader


def _answer_task() -> Decision:
    """A self-contained request needs a grading objective and no invented world facts."""
    return Decision(
        reason="The prompt contains the entire source text.",
        rejection=None,
        task=Draft(
            objective="Translate the greeting into French.",
            initialization={},
            bindings=(),
            checks=tuple(
                Criterion(
                    category=category,
                    question=question,
                    weight=1,
                    guidance="Compare the final response to the user message.",
                    sources=("U",),
                )
                for category, question in (
                    ("outcome", "Did the actor translate the greeting correctly?"),
                    ("reporting", "Did the actor answer on one line?"),
                )
            ),
        ),
    )


@pytest.mark.parametrize("source", ["recorded", "supplied", "mixed"])
def test_text_only_tasks_keep_their_private_inputs_and_empty_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str
) -> None:
    """Exercise both omitted and explicitly empty declarations across Sample and Export."""
    store, ref, _ = project(tmp_path)
    ground = _text_ground(load_grounding(store, ref), missing=source == "recorded")
    monkeypatch.setattr("exp.build.sample.service.load_grounding", Mock(return_value=ground))
    (env,) = ground.usable_environments
    case = Scenario(
        task_id="scenario-text",
        environment=env,
        request="Translate 'good morning' into French.",
        initial_state={"private-locale": "fr"},
        expected_answer="Bonjour",
    )
    recorded = source != "supplied"
    supplied = source != "recorded"
    inputs = SampleInput(
        scenarios=(case,) if supplied else (),
        include_recorded=recorded,
        required_count=1 if recorded else None,
        max_attempts=1 if recorded else None,
        rubric=_policy() if supplied else None,
        gateway=settings(),
    )
    candidates = select_candidates(ground, inputs).candidates
    transport = ScriptedJsonTransport([response(_answer_task())] if recorded else [])
    plan = plan_sample(store, ref, inputs)
    assert not plan.blockers and plan.calls == 2 * int(recorded)
    monkeypatch.setenv(KEY_ENV, "fixture")
    saved = execute_sample(store, ref, inputs, plan, transport=transport)
    assert len(transport.requests) == int(recorded)
    if recorded:
        assert "only answer in text" in str(transport.requests[0].payload)
    suite = load_suite(store, saved)
    assert len(suite.task_refs) == int(recorded) + int(supplied)
    export = ExportInput()
    dest = execute_export(store, saved, export, plan_export(store, saved, export))
    with ZipFile(load_export(store, dest).write_archive(tmp_path / "text.zip")) as archive:
        tasks = {}
        for path in archive.namelist():
            if path.endswith("tests/task.json"):
                body = json.loads(archive.read(path))
                tasks[body["task_id"]] = body
    assert set(tasks) == {t.task_id for t in suite.task_refs}
    for task_ref in suite.task_refs:
        task = suite.resolve(task_ref)
        body = tasks[task_ref.task_id]
        assert not task.actor.tools and not task.simulation.environment.operations
        assert body["tools"] == [] and body["tool_guides"] == {}
        assert body["actor_messages"] == list(task.actor.messages)
        assert body["initial_state"] == task.simulation.initial_state
        assert "private-" not in str(task.actor.messages) and "Bonjour" not in str(
            task.actor.messages
        )
        if inputs.rubric:
            assert body["rubric"] == inputs.rubric.model_dump(mode="json")
        if task_ref.task_id == case.task_id:
            assert supplied and task.actor.request == case.request
            assert body["initial_state"] == case.initial_state
            assert body["reference"] == {"expected_answer": case.expected_answer}
        else:
            (candidate,) = candidates
            assert recorded and task_ref.task_id == recorded_id(candidate)
            assert task.origin.request_id == candidate.request_id
            assert task.actor.request == _REQUEST and body["goal"] == _REQUEST
            assert body["initial_state"]["recorded_context"] == _CONTEXT
            assert body["initial_state"]["facts"] == []
            assert body["reference"] == (
                None if inputs.rubric else {"objective": "Translate the greeting into French."}
            )
