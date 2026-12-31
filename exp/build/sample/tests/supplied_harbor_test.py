"""Drive all combinations of in-memory case selection and grading through Harbor and Eval."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pytest

from exp.build.analyze.tests.support import KEY_ENV, settings, tool
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.export.contracts import ExportInput
from exp.build.export.service import execute_export, load_export, plan_export
from exp.build.sample import Rubric, RubricCheck, SampleInput, Scenario
from exp.build.sample.authoring.batch_test import project, response
from exp.build.sample.authoring.contracts import RubricDraft
from exp.build.sample.authoring.contracts_test import proposal
from exp.build.sample.service import execute_sample, load_sample, load_suite, plan_sample
from exp.eval.evidence import read_rollouts
from exp.eval.harbor import execute_harbor, plan_harbor, read_comparison
from exp.eval.judge import execute_judging, plan_judging
from exp.runtime.harbor.contracts import Trial, TrialResult
from exp.runtime.harbor.relay import TrialRelay, serve_trial
from exp.runtime.harbor.runner import _attach
from exp.runtime.harbor.tasks import TaskSnapshot
from exp.runtime.models.gateway import GatewaySession, GatewaySettings
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.scripted import ScriptedJsonTransport

_CASE = Scenario(
    task_id="scenario-0123456789abcdef",
    request="  Inspect order 42.\nReport the status.  ",
    initial_state={"orders": [{"id": 42, "status": "private-status"}], "empty": []},
    tools=(tool(),),
    permissions={"write": False},
    policy={"limit": 2},
    expected_answer="private-expectation",
)
_OWNER = RubricCheck(
    check_id="audit", label="Owner audit", question="Was the lookup cited?", role="supporting"
)
_POLICY = Rubric(
    checks=(
        RubricCheck(check_id="axis-1", label="Status", question="Is the status correct?"),
        RubricCheck(check_id="axis-2", label="Detail", question="Is the time supplied?"),
    ),
    instructions="private-owner-policy",
)


class _Verifier:
    """Execute the actual exported driver in a separate interpreter over a local trial relay."""

    revision = "sample-harbor-driver"

    def __init__(self, session: GatewaySession, gateway: GatewaySettings) -> None:
        """Share the metered transport across isolated tasks."""
        self.session = session
        self.gateway = gateway
        self.calls = 0

    def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
        """Read only the exported task files, exposing a per-trial key to the child."""
        assert trial.task == task.identity
        relay = TrialRelay(trial, self.session, self.gateway)
        with TemporaryDirectory() as directory, serve_trial(relay) as endpoint:
            folder = task.materialize(Path(directory), max_turns=trial.max_turns)
            result = subprocess.run(
                [sys.executable, "-I", "tests/driver.py", "tests/task.json"],
                cwd=folder,
                env={
                    "EXPLABS_HARBOR_ROLE": "actor",
                    "EXPLABS_ACTOR_MODEL": trial.model,
                    "EXPLABS_EVALUATION_GATEWAY_URL": endpoint,
                    "EXPERIENTIAL_EVALUATION_KEY": relay.token,
                },
                check=True,
                capture_output=True,
                timeout=trial.timeout_seconds,
            )
        self.calls += 1
        return _attach(TrialResult(status="scored", **json.loads(result.stdout)), relay, 0.0)


def _reply(text: str) -> JsonHttpResponse:
    """Emit a billed observation, final answer or grading response."""
    return JsonHttpResponse(
        200,
        {
            "model": DEFAULT_CHAT_MODEL,
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": text}}
            ],
            "usage": {"prompt_tokens": 16, "completion_tokens": 9},
        },
    )


def _tool_call() -> JsonHttpResponse:
    """Make the actor use one authorized tool before grading."""
    return JsonHttpResponse(
        200,
        {
            "model": DEFAULT_CHAT_MODEL,
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "lookup-1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"},
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 16, "completion_tokens": 9},
        },
    )


@pytest.mark.parametrize("source", ["recorded", "supplied", "mixed"])
@pytest.mark.parametrize("grading", ["generated", "augmented", "complete"])
def test_sample_export_and_eval_matrix(
    source: str,
    grading: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Freeze each combination once, then package, execute and replay its exact scoring policy."""
    store, ground, _ = project(tmp_path)
    supplied = source != "recorded"
    recorded = source != "supplied"
    count = int(recorded) + int(supplied)
    complete = grading == "complete"
    augmented = grading == "augmented"
    paid = recorded or not complete
    inputs = SampleInput(
        scenarios=(_CASE,) if supplied else (),
        include_recorded=recorded,
        max_attempts=1 if recorded else None,
        required_count=1 if recorded else None,
        rubric=_POLICY if complete else None,
        extra_checks=(_OWNER,) if augmented else (),
        instructions="private-owner-policy" if augmented else None,
        gateway=settings() if paid else SampleInput().gateway,
    )
    draft = proposal()
    assert draft.task
    author = []
    if supplied and not complete:
        author.append(response(RubricDraft(checks=draft.task.checks).model_dump_json()))
    if recorded:
        author.append(response(draft))
    transport = ScriptedJsonTransport(author)
    monkeypatch.delenv(KEY_ENV, raising=False)
    preview = plan_sample(store, ground, inputs)
    assert preview.calls == 2 * len(author) and preview.supplied == int(supplied)
    assert preview.report.selected == int(recorded) and not preview.blockers
    if paid:
        monkeypatch.setenv(KEY_ENV, "fixture")
    else:
        assert not preview.estimated_cost_usd and preview.author_model is None
    ref = execute_sample(store, ground, inputs, preview, transport=transport)
    assert len(transport.requests) == len(author)
    assert "private-expectation" not in str(transport.requests)
    assert "private-owner-policy" not in str(transport.requests)
    monkeypatch.delenv(KEY_ENV, raising=False)
    again = plan_sample(store, ground, inputs)
    assert again.calls == 0 and execute_sample(store, ground, inputs, again) == ref
    output = load_sample(store, ref)
    assert output.authored and len(output.authored.tasks) == count
    assert output.authored.report.supplied == int(supplied)
    assert output.authored.report.accepted == count
    assert bool(output.authored.pin) == paid
    suite = load_suite(store, ref)
    for task_ref in suite.task_refs:
        task = suite.resolve(task_ref)
        if task_ref.task_id == _CASE.task_id:
            assert not task.origin.trace_refs and task.origin.request_id is None
            assert task.actor.request == _CASE.request and task.actor.tools == _CASE.tools
            assert (
                task.simulation.initial_state == _CASE.initial_state
                and task.simulation.policy == _CASE.policy
            )
            assert task.simulation.permissions == _CASE.permissions
        if complete:
            assert task.grading.rubric == _POLICY
        elif augmented:
            assert task.grading.rubric.checks.count(_OWNER) == 1
            assert task.grading.rubric.instructions == "private-owner-policy"
        else:
            assert task.grading.rubric.instructions is None
    export = ExportInput()
    dest = execute_export(store, ref, export, plan_export(store, ref, export))
    dataset = load_export(store, dest)
    archive = dataset.write_archive(tmp_path / "tasks.zip")
    with ZipFile(archive) as packaged:
        for path in packaged.namelist():
            if path.endswith("instruction.md"):
                public = packaged.read(path)
                assert b"private-" not in public and b"axis-1" not in public
    gateway = settings()
    plan = plan_harbor(
        archive, [DEFAULT_CHAT_MODEL], gateway=gateway, harness_revision=_Verifier.revision
    )
    assert len(plan.tasks) == count and plan.estimated_cost_usd
    assert (_CASE.task_id in {t.task_id for t in plan.tasks}) == supplied
    results = (
        {"axis-1": True, "axis-2": False}
        if complete
        else {"check-1": True, "check-2": False, "check-3": True}
    )
    if augmented:
        results["audit"] = False
    script = ScriptedJsonTransport(
        [
            _tool_call(),
            _reply('{"observation":"ok"}'),
            _reply("finished"),
            _reply(json.dumps({"results": results})),
        ]
        * count
    )
    monkeypatch.setenv(KEY_ENV, "fixture")
    with GatewaySession(
        gateway,
        ledger=tmp_path / "budget",
        max_usd=plan.estimated_cost_usd,
        artifacts=store.artifacts,
        transport=script,
    ) as session:
        verifier = _Verifier(session, gateway)
        out = tmp_path / "comparison"
        report = execute_harbor(plan, out=out, executor=verifier, approved=True)
        assert report == read_comparison(out)
        assert verifier.calls == count
    assert len(script.requests) == 4 * count
    assert sum("private-expectation" in str(r.payload) for r in script.requests) == int(supplied)
    for i in range(count):
        first, action, last, grade = script.requests[4 * i : 4 * i + 4]
        assert "private-expectation" not in str([first, action, last])
        assert str(grade.payload).count("private-owner-policy") == int(augmented or complete)
        assert "private-owner-policy" not in str([first, action, last])
        assert "private-status" not in str([first, last])
        assert ("private-expectation" in str(grade)) == ("private-status" in str(action))
        assert ("private-owner-policy" in str(grade)) == (augmented or complete)
    path = out / "rollouts.jsonl"
    assert "private-" not in path.read_text()
    rollouts = read_rollouts(path)
    expected = 0.5 if complete else 0.8
    assert report.models[0].mean_reward == pytest.approx(expected)
    assert {r.task_id for r in rollouts} == {t.task_id for t in suite.task_refs}
    for row in rollouts:
        assert (
            row.verdicts
            and row.verdicts.grader_revision == gateway.models[DEFAULT_CHAT_MODEL].identity
        )
        assert set(row.verdicts.checks) == set(results)
    replay = plan_judging(archive, path)
    assert replay.requests == 0
    grades = execute_judging(replay, out=tmp_path / "offline")
    assert [row.reward for row in grades] == [expected] * count
