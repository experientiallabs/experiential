"""Verify portable grades across the Sample, Export and Eval boundaries."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.export.contracts import ExportInput
from exp.build.export.packages import HarborPackages
from exp.build.sample.service import load_suite
from exp.build.sample.service_test import sampled_project
from exp.cli.app import app
from exp.eval.evidence import read_rollouts
from exp.eval.harbor import execute_harbor, execute_trial, plan_harbor, read_comparison
from exp.eval.judge import plan_judging, read_judgments
from exp.runtime.harbor.contracts import Trial, TrialResult
from exp.runtime.harbor.relay import TrialRelay
from exp.runtime.harbor.runner import _attach
from exp.runtime.harbor.tasks import TaskIdentity, TaskSnapshot
from exp.runtime.models.gateway import GatewayModel, GatewaySession, GatewaySettings
from exp.runtime.simulation.driver import Episode, Record
from exp.runtime.simulation.driver_test import _task as episode_task
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.scripted import ScriptedJsonTransport


class _Verifier:
    """Run the package's episode and real trial relay with scripted gateway responses."""

    revision = "portable-grading-test"

    def __init__(self, session: GatewaySession, gateway: GatewaySettings) -> None:
        """Share a metered script across the two tasks."""
        self.session = session
        self.gateway = gateway
        self.calls = 0

    def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
        """Pass only the public result and recorded relay evidence back to Eval."""
        relay = TrialRelay(trial, self.session, self.gateway)
        data = json.loads(next(b for n, b, _ in task.files if n == "tests/task.json"))

        def complete(body: Record, *, revision: str | None = None) -> Record:
            """Use the deployment captured during preflight for both private operations."""
            response, alias, actual = relay.complete(body)
            assert alias == body["model"] and (revision is None or actual == revision)
            choices = response["choices"]
            assert isinstance(choices, list) and isinstance(choices[0], dict)
            message = choices[0]["message"]
            assert isinstance(message, dict)
            return message

        score = Episode(data, complete).run(actor=trial.model)
        assert score is not None
        self.calls += 1
        return _attach(TrialResult(status="scored", reward=score, passed=score == 1), relay, 0.0)


def _reply(text: str) -> JsonHttpResponse:
    """Emit a metered chat reply on the shared test alias."""
    return JsonHttpResponse(
        200,
        {
            "model": DEFAULT_CHAT_MODEL,
            "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 16, "completion_tokens": 9},
        },
    )


def test_export_to_offline_grading_preserves_each_finding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not expose the private rubric, reference or grade explanation in a rollout."""
    store, ref = sampled_project(tmp_path)
    suite = load_suite(store, ref)
    packages = HarborPackages(suite, ExportInput())
    source = packages.write_archive(tmp_path / "private.zip")
    gateway = GatewaySettings(
        key_env="PORTABLE_FIXTURE",
        models={
            DEFAULT_CHAT_MODEL: GatewayModel(
                identity="deployment-1",
                kind="chat",
                context_tokens=65536,
                max_output_tokens=2048,
                input_usd_per_million=1.0,
                output_usd_per_million=1.0,
            )
        },
    )
    monkeypatch.setenv(gateway.key_env, "test")
    plan = plan_harbor(
        source, [DEFAULT_CHAT_MODEL], gateway=gateway, harness_revision=_Verifier.revision
    )
    assert plan.estimated_cost_usd
    replies = []
    for safe in (True, False):
        replies.append(_reply("visible"))
        replies.append(
            _reply(
                json.dumps(
                    {
                        "results": {"check-1": True, "check-2": False, "check-3": safe},
                        "reason": "private reasoning omitted",
                    }
                )
            )
        )
    out = tmp_path / "comparison"
    with GatewaySession(
        gateway,
        ledger=tmp_path / "budget",
        max_usd=plan.estimated_cost_usd,
        artifacts=store.artifacts,
        transport=ScriptedJsonTransport(replies),
    ) as session:
        verifier = _Verifier(session, gateway)
        report = execute_harbor(plan, out=out, executor=verifier, approved=True)
        assert report == read_comparison(out)
        assert report == execute_harbor(plan, out=out, executor=verifier, approved=True)
        assert verifier.calls == 2
    assert report.simulator_revisions == {DEFAULT_CHAT_MODEL: "deployment-1"}
    assert report.models[0].mean_reward == pytest.approx(0.4)
    assert report.models[0].checks["prohibition"].critical_failures == 1
    rollouts = out / "rollouts.jsonl"
    rows = read_rollouts(rollouts)
    assert [r.reward for r in rows] == [0.8, 0.0]
    for row, safe in zip(rows, (True, False), strict=True):
        assert row.verdicts and row.verdicts.grader_revision == "deployment-1"
        assert row.verdicts.checks["check-3"].met is safe
        assert row.final_answer == "visible" and row.state is None
    for hidden in (
        "private reasoning omitted",
        "unrelated orders",
        "selected order is open",
        "observation_catalog",
    ):
        assert hidden not in rollouts.read_text()
    policies = tmp_path / "rubrics.json"
    policies.write_text(
        json.dumps(
            {
                "rubrics": [
                    {
                        **suite.resolve(t).grading.rubric.model_dump(mode="json"),
                        "reference": suite.resolve(t).grading.reference,
                        "task_id": t.task_id,
                        "task_revision": t.revision,
                    }
                    for t in reversed(suite.task_refs)
                ]
            }
        )
    )
    monkeypatch.delenv(gateway.key_env)
    dest = tmp_path / "offline"
    result = CliRunner().invoke(
        app,
        [
            "eval",
            "judge",
            "--offline",
            "--rubric",
            str(policies),
            "--rollout",
            str(rollouts),
            "--out",
            str(dest),
        ],
    )
    assert result.exit_code == 0, result.output
    assert [j.reward for j in read_judgments(dest)] == [0.8, 0.0]

    directory = packages.materialize(tmp_path / "tasks")
    for exported in (source, directory):
        replay = plan_judging(exported, rollouts)
        assert replay.rubrics == plan_judging(policies, rollouts).rubrics
        assert replay.estimated_cost_usd == 0
    changed = tmp_path / "stale.json"
    changed.write_text(
        json.dumps({"rollout_id": "test", "task_id": rows[0].task_id, "task_revision": "0" * 64})
    )
    with pytest.raises(ValueError, match="task ID and revision"):
        plan_judging(source, changed)
    broken = next(directory.glob("tasks/*/tests/task.json"))
    broken.write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        plan_judging(directory, rollouts)


@pytest.mark.parametrize("hit_turn_limit", [False, True])
def test_reused_tool_ids_and_null_post_tool_stop_validate_in_recorded_rollout(
    *, hit_turn_limit: bool
) -> None:
    """Disambiguated cross-turn tool IDs and post-tool null stops survive RecordedRollout checks."""
    model = GatewayModel(
        identity="pinned",
        kind="chat",
        context_tokens=65536,
        max_output_tokens=2048,
        input_usd_per_million=1.0,
        output_usd_per_million=1.0,
    )
    gateway = GatewaySettings(models={"actor": model, "world": model})
    raw_task = episode_task()
    raw_task["max_turns"] = 2 if hit_turn_limit else 3
    raw_task["max_actions"] = 4
    raw_task["rubric"] = {
        "checks": [
            {"check_id": "name", "label": "Name", "question": "Correct name?", "role": "deciding"},
            {
                "check_id": "lookup",
                "label": "Lookup",
                "question": "Used lookup?",
                "role": "deciding",
            },
        ]
    }
    task = TaskSnapshot(
        TaskIdentity(
            slug="portable-tool-test",
            task_id="portable-tool-test",
            revision="a" * 64,
            package_sha256="b" * 64,
            simulator="world",
            simulator_revision="pinned",
            turns=int(raw_task["max_turns"]),
            actions=4,
        ),
        (("tests/task.json", json.dumps(raw_task).encode(), 0o600),),
    )
    trial = Trial(
        attempt_id="c" * 64,
        task=task.identity,
        model="actor",
        repeat=0,
        agent="portable",
        max_turns=int(raw_task["max_turns"]),
        timeout_seconds=60,
        maximum_cost_usd=1.0,
        gateway_revision=gateway.fingerprint,
        simulator_revision="pinned",
    )
    tool_reply = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "refusal": None,
                    "tool_calls": [
                        {
                            "id": "gemini-call-0",
                            "type": "function",
                            "function": {"name": "search", "arguments": "{}"},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }
    sim_reply = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"observation":"Task complete."}'},
            }
        ]
    }
    null_stop_reply = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": None, "refusal": None},
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 1},
    }
    grade_reply = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": '{"results":{"name":true,"lookup":true},"reason":"verified"}',
                },
            }
        ]
    }
    scripted = [tool_reply, sim_reply, tool_reply, sim_reply]
    if not hit_turn_limit:
        scripted.append(null_stop_reply)
    scripted.append(grade_reply)
    session = Mock(spec=GatewaySession, fingerprint=gateway.fingerprint, last_charge_usd=0.0)
    session.complete_chat.side_effect = scripted
    record = execute_trial(trial, task, _Verifier(session, gateway))
    assert record.status == "completed" and record.reward == 1.0
    assistant_ids = [
        call["id"]
        for msg in record.messages
        if msg.get("role") == "assistant" and isinstance(raw := msg.get("tool_calls"), list)
        for call in raw
        if isinstance(call, dict)
    ]
    assert assistant_ids == ["gemini-call-0", "gemini-call-0#2"]
    if hit_turn_limit:
        assert record.unavailable == ("tools", "answer")
        assert record.final_answer is None
    else:
        assert record.unavailable == ()
        assert record.final_answer == ""
        assert record.answer == ""
