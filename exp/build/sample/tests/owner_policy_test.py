"""Exercise large, private owner policies through the Sample and Harbor export readers."""

import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from exp.build.analyze.tests.support import KEY_ENV, settings
from exp.build.export.contracts import ExportInput
from exp.build.export.service import execute_export, load_export, plan_export
from exp.build.ground.service import load_grounding
from exp.build.sample import Rubric, RubricCheck, SampleInput, Scenario
from exp.build.sample.authoring.batch_test import project, response
from exp.build.sample.authoring.contracts import Authoring, RubricDraft
from exp.build.sample.authoring.contracts_test import proposal
from exp.build.sample.service import execute_sample, load_suite, plan_sample
from exp.runtime.transport.scripted import ScriptedJsonTransport


def _policy() -> Rubric:
    """Give five independent scales one equal deciding vote per score increment."""
    names = ("Accuracy", "Clarity", "Completeness", "Relevance", "Conciseness")
    return Rubric(
        instructions="Apply the private-scale policy. Choose a score from 0 to 100 on each axis. "
        "Pass every threshold up to that score. "
        + json.dumps(
            {name: {"0": "Missing", "50": "Partial", "100": "Complete"} for name in names}
        ),
        checks=tuple(
            RubricCheck(
                check_id=f"axis-{axis}-step-{step}",
                label=name,
                question=f"Does {name} score at least {step} on its anchored scale?",
            )
            for axis, name in enumerate(names, 1)
            for step in range(1, 101)
        ),
    )


@pytest.mark.parametrize("mixed", [False, True])
def test_complete_owner_policy_survives_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mixed: bool
) -> None:
    """Never regenerate a complete policy, add a veto or charge for a supplied task."""
    store, ref, _ = project(tmp_path)
    (env,) = load_grounding(store, ref).usable_environments
    case = Scenario(
        task_id="scenario-summarize",
        environment=env,
        request="  Summarize the sentence.\nThe parcel is delayed.  ",
        initial_state={"notes": ["private-state"], "events": []},
        expected_answer={"summary": "private-reference"},
        permissions={"write": False},
    )
    policy = _policy()
    inputs = SampleInput(
        scenarios=(case,),
        include_recorded=mixed,
        required_count=1 if mixed else None,
        max_attempts=1 if mixed else None,
        rubric=policy,
        authoring=Authoring(max_input_tokens=8192),
        gateway=settings(),
        max_usd=None if mixed else 0,
    )
    monkeypatch.delenv(KEY_ENV, raising=False)
    plan = plan_sample(store, ref, inputs)
    assert not plan.blockers and plan.calls == 2 * int(mixed)
    assert plan.supplied == 1 and plan.report.selected == int(mixed)
    assert (plan.estimated_cost_usd > 0) == mixed
    if mixed:
        monkeypatch.setenv(KEY_ENV, "fixture")
    transport = ScriptedJsonTransport([response(proposal())] if mixed else [])
    saved = execute_sample(store, ref, inputs, plan, transport=transport)
    assert len(transport.requests) == int(mixed)
    prompts = str([r.payload for r in transport.requests])
    assert "private-" not in prompts and "axis-1-step" not in prompts
    monkeypatch.delenv(KEY_ENV, raising=False)
    again = plan_sample(store, ref, inputs)
    assert again.calls == 0 and execute_sample(store, ref, inputs, again) == saved
    suite = load_suite(store, saved)
    assert len(suite.task_refs) == 1 + int(mixed)
    for task_ref in suite.task_refs:
        assert suite.resolve(task_ref).grading.rubric == policy

    export = ExportInput()
    published = execute_export(store, saved, export, plan_export(store, saved, export))
    archive = load_export(store, published).write_archive(tmp_path / "tasks.zip")
    with ZipFile(archive) as package:
        tasks = [
            json.loads(package.read(p)) for p in package.namelist() if p.endswith("tests/task.json")
        ]
        for path in package.namelist():
            if path.endswith("instruction.md"):
                visible = package.read(path)
                assert b"private-" not in visible and b"axis-1-step" not in visible
    assert len(tasks) == len(suite.task_refs)
    assert {t["task_id"] for t in tasks} == {t.task_id for t in suite.task_refs}
    for task in tasks:
        assert task["rubric"] == policy.model_dump(mode="json")
        frozen = Rubric.model_validate(task["rubric"])
        assert len(frozen.checks) == 500
        assert all(c.role == "deciding" and c.weight == 1 and not c.critical for c in frozen.checks)
        assert (
            frozen.reward({c.check_id: i < 257 for i, c in enumerate(frozen.checks)}) == 257 / 500
        )
        if task["task_id"] == case.task_id:
            assert task["actor_messages"] == [{"role": "user", "content": case.request}]
            assert task["tools"] == [] and task["tool_guides"] == {}
            assert task["initial_state"] == case.initial_state
            assert task["permissions"] == case.permissions
            assert task["reference"] == {"expected_answer": case.expected_answer}
        else:
            assert task["reference"] is None


def test_large_additions_preserve_generated_criteria_and_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Count generated criteria separately and reject impossible authoring before dispatch."""
    store, ref, _ = project(tmp_path)
    (env,) = load_grounding(store, ref).usable_environments
    case = Scenario(
        task_id="scenario-rewrite",
        environment=env,
        request="Rewrite the sentence in the past tense. I run.",
        initial_state={"memo": "word " * 2000},
    )
    policy = _policy()
    inputs = SampleInput(
        scenarios=(case,),
        extra_checks=policy.checks[:257],
        instructions=policy.instructions,
        gateway=settings(),
    )
    monkeypatch.delenv(KEY_ENV, raising=False)
    with pytest.raises(ValueError, match="exceeds context"):
        plan_sample(
            store, ref, inputs.model_copy(update={"authoring": Authoring(max_input_tokens=1024)})
        )
    with pytest.raises(ValueError, match="Insufficient authoring budget"):
        plan_sample(store, ref, inputs.model_copy(update={"max_usd": 0}))
    draft = proposal().task
    assert draft
    http = ScriptedJsonTransport([response(RubricDraft(checks=draft.checks).model_dump_json())])
    plan = plan_sample(store, ref, inputs)
    monkeypatch.setenv(KEY_ENV, "fixture")
    saved = execute_sample(store, ref, inputs, plan, transport=http)
    assert len(http.requests) == 1 and "private-scale" not in str(http.requests[0].payload)
    suite = load_suite(store, saved)
    (task_ref,) = suite.task_refs
    frozen = suite.resolve(task_ref).grading.rubric
    assert frozen.instructions == policy.instructions
    assert [c.check_id for c in frozen.checks[:3]] == ["check-1", "check-2", "check-3"]
    assert frozen.checks[2].critical and frozen.checks[3:] == inputs.extra_checks


def test_mixed_batch_checks_required_recorded_context_before_any_authoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A small supplied rubric request must not be billed for an impossible mixed suite."""
    store, ref, _ = project(tmp_path)
    (env,) = load_grounding(store, ref).usable_environments
    case = Scenario(
        task_id="scenario-text", environment=env, request="What is 2+2?", initial_state={}
    )
    inputs = SampleInput(
        scenarios=(case,), gateway=settings(), authoring=Authoring(max_input_tokens=1600)
    )
    monkeypatch.delenv(KEY_ENV, raising=False)
    assert plan_sample(store, ref, inputs).calls == 2
    mixed = SampleInput(
        scenarios=(case,),
        include_recorded=True,
        required_count=1,
        max_attempts=2,
        gateway=settings(),
        authoring=inputs.authoring,
    )
    with pytest.raises(ValueError, match="recorded.*context"):
        plan_sample(store, ref, mixed)
