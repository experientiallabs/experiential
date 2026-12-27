"""Exercise private terminal grading from a real tool-free export through offline replay."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from exp.build.analyze.tests.support import KEY_ENV, settings
from exp.build.base.contracts import DEFAULT_CHAT_MODEL
from exp.build.export.contracts import ExportInput
from exp.build.export.packages import HarborPackages
from exp.build.ground.service import load_grounding
from exp.build.sample import Rubric, RubricCheck, SampleInput, Scenario
from exp.build.sample.authoring.batch_test import project
from exp.build.sample.service import execute_sample, load_suite, plan_sample
from exp.cli.app import app
from exp.common.core.artifacts import canonical_json_bytes, sha256_bytes
from exp.common.project import ProjectStore
from exp.eval.evidence import read_rollouts
from exp.eval.harbor import execute_harbor, execute_trial, plan_harbor, read_comparison
from exp.eval.judge import execute_judging, plan_judging
from exp.runtime.harbor.contracts import Trial, TrialGrade, TrialResult
from exp.runtime.harbor.relay import TrialRelay, serve_trial
from exp.runtime.harbor.runner import _attach
from exp.runtime.harbor.tasks import TaskSnapshot, load_dataset
from exp.runtime.models.gateway import GatewaySession, GatewaySettings
from exp.runtime.simulation.driver import Record
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.scripted import ScriptedJsonTransport


@pytest.fixture
def exported(tmp_path: Path) -> Path:
    """Publish a supplied task with no granted tools and a large exact rubric."""
    store, ref, _ = project(tmp_path)
    world = load_grounding(store, ref).usable_environments[0]
    scenario = Scenario(
        task_id="read-order",
        request="Report the status.",
        initial_state={"state": "private-order"},
        expected_answer="private-reference",
        environment=world,
    )
    checks = tuple(
        RubricCheck(
            check_id=f"check-{i}", label=f"Item {i}", question=f"Meets private criterion {i}?"
        )
        for i in range(500)
    )
    options = SampleInput(scenarios=(scenario,), rubric=Rubric(checks=checks))
    sample = execute_sample(store, ref, options, plan_sample(store, ref, options))
    suite = load_suite(store, sample)
    return HarborPackages(suite, ExportInput()).write_archive(tmp_path / "supplied.zip")


def _pins() -> GatewaySettings:
    """Keep actor, simulation and review revisions distinct even on one gateway."""
    cfg = settings()
    chat = cfg.models[DEFAULT_CHAT_MODEL]
    cfg.models.update(
        {
            k: chat.model_copy(
                update={"identity": k + "-rev", "context_tokens": 131072, "max_output_tokens": 8192}
            )
            for k in ("actor", "review")
        }
    )
    return cfg


class _Runner:
    """Run the original exported verifier without any SDK imports in the child."""

    revision = "isolated-judge"

    def __init__(self, session: GatewaySession, pins: GatewaySettings) -> None:
        """Use controlled completions under the same authorization as the reviewed plan."""
        self.session = session
        self.pins = pins

    def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
        """Send the grader only through the per-trial socket."""
        relay = TrialRelay(trial, self.session, self.pins)
        assert trial.judge_model and trial.judge_revision
        with TemporaryDirectory() as directory, serve_trial(relay) as url:
            folder = task.materialize(Path(directory), max_turns=trial.max_turns)
            result = subprocess.run(
                [sys.executable, "-I", "-S", "tests/driver.py", "tests/task.json"],
                cwd=folder,
                env={
                    "EXPLABS_HARBOR_ROLE": "actor",
                    "EXPLABS_ACTOR_MODEL": trial.model,
                    "EXPLABS_JUDGE_MODEL": trial.judge_model,
                    "EXPLABS_JUDGE_REVISION": trial.judge_revision,
                    "EXPLABS_EVALUATION_GATEWAY_URL": url,
                    "EXPERIENTIAL_EVALUATION_KEY": relay.token,
                },
                capture_output=True,
                check=True,
                timeout=20,
            )
        assert json.loads(result.stdout) == {"passed": False, "reward": 0.998}
        assert relay.actor_calls == 1 and relay.simulator_calls == 0
        return _attach(TrialResult(status="scored", **json.loads(result.stdout)), relay, 0.0)


def _response(alias: str, content: str) -> JsonHttpResponse:
    """Supply one metered response through the authorized local transport."""
    return JsonHttpResponse(
        200,
        {
            "model": alias,
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": content}}
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        },
    )


def test_private_grade_flows_through_export_and_offline_replay(
    exported: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Grade once, preserve every result and refuse to resume under a different judge."""
    cfg = _pins()
    raw = exported.read_bytes()
    plan = plan_harbor(
        exported, ["actor"], judge_model="review", gateway=cfg, harness_revision=_Runner.revision
    )
    default = plan_harbor(exported, ["actor"], gateway=cfg, harness_revision=_Runner.revision)
    assert plan.estimated_cost_usd and plan.trials[0].judge_revision == "review-rev"
    task = load_dataset(exported).tasks[0]
    assert not task.identity.actions
    assert plan.estimated_cost_usd == pytest.approx(
        cfg.models["actor"].bound_usd() * task.identity.turns + cfg.models["review"].bound_usd()
    )
    assert task.definition()["tools"] == [] and task.definition()["tool_guides"] == {}
    results = {f"check-{i}": bool(i) for i in range(500)}
    script = ScriptedJsonTransport(
        [
            _response("actor", "ready"),
            _response("review", json.dumps({"results": results, "reason": "private-reason"})),
        ]
    )
    monkeypatch.setenv(KEY_ENV, "fixture")
    out = tmp_path / "out"
    with GatewaySession(
        cfg,
        artifacts=ProjectStore(tmp_path / "exp", "test").artifacts,
        ledger=tmp_path / "ledger",
        max_usd=plan.estimated_cost_usd,
        transport=script,
    ) as session:
        runner = _Runner(session, cfg)
        report = execute_harbor(plan, out=out, approved=True, executor=runner)
        assert (
            report
            == read_comparison(out)
            == execute_harbor(plan, out=out, approved=True, executor=runner)
        )
        with pytest.raises(ValueError, match="differs"):
            execute_harbor(default, out=out, approved=True, executor=runner)
    assert exported.read_bytes() == raw
    actor, grade = script.requests
    assert actor.payload["model"] == "actor" and "tools" not in actor.payload
    assert "private-" not in str(actor.payload)
    assert grade.payload["model"] == "review" and "private-reference" in str(grade.payload)
    assert report.judge_revisions == {"review": "review-rev"}
    for file in ("plan.json", "report.json", "rollouts.jsonl"):
        assert "private-" not in (out / file).read_text()
    rows = out / "rollouts.jsonl"
    (record,) = read_rollouts(rows)
    assert record.verdicts and record.verdicts.grader_revision == "review-rev"
    assert {k: f.met for k, f in record.verdicts.checks.items()} == results
    monkeypatch.delenv(KEY_ENV)
    offline = plan_judging(exported, rows)
    assert offline.requests == 0 and offline.estimated_cost_usd == 0
    (judged,) = execute_judging(offline, out=tmp_path / "grades")
    assert judged.reward == 0.998 and len(judged.verdicts.checks) == 500
    assert judged.grader_revision == "review-rev"

    # A reassembled report may have consistent file digests but the wrong deployment.
    changed = json.loads(rows.read_bytes())
    changed["verdicts"]["grader_revision"] = "other-revision"
    rows.write_bytes(canonical_json_bytes(changed) + b"\n")
    summary = out / "report.json"
    edited = json.loads(summary.read_bytes())
    edited["rollouts_sha256"] = sha256_bytes(rows.read_bytes())
    summary.write_bytes(canonical_json_bytes(edited))
    (out / "digests.json").write_bytes(
        canonical_json_bytes(
            {
                n: sha256_bytes((out / n).read_bytes())
                for n in ("plan.json", "report.json", "rollouts.jsonl")
            }
        )
    )
    with pytest.raises(ValueError, match="judge revision"):
        read_comparison(out)


def test_embedded_trial_rejects_a_substituted_grader(exported: Path) -> None:
    """Use the typed private result directly and reject an inaccurate receipt."""
    plan = plan_harbor(exported, ["actor"], gateway=_pins(), judge_model="review")
    trial = plan.trials[0]
    task = load_dataset(exported).tasks[0]
    calls = []

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """Return an unscored judgment for one unavailable criterion."""
        calls.append((body["model"], revision))
        if body["model"] == "actor":
            assert "tools" not in body and "private-" not in str(body)
            return {"role": "assistant", "content": "ready"}
        return {
            "role": "assistant",
            "content": json.dumps(
                {"results": {f"check-{i}": None if i == 0 else True for i in range(500)}}
            ),
        }

    outcome = trial.run_episode(task, complete)
    grade = TrialGrade.from_episode(outcome)
    assert outcome.reward is None and grade.rubric_sha256 == trial.rubric_sha256
    executor = Mock()
    executor.run.return_value = TrialResult(
        status="unscored", error_code="unavailable", grade=grade, cost_usd=0.0
    )
    row = execute_trial(trial, task, executor)
    assert row.reward is None and row.verdicts and row.verdicts.grader_revision == "review-rev"
    assert calls == [("actor", None), ("review", "review-rev")]
    for change in (
        {"judge_revision": "wrong"},
        {"judge_model": "actor"},
        {"judge_revision": None, "judge_model": None},
    ):
        executor.run.return_value = TrialResult(
            status="unscored",
            error_code="unavailable",
            grade=grade.model_copy(update=change),
            cost_usd=0.0,
        )
        with pytest.raises(ValueError, match="Judge revision"):
            execute_trial(trial, task, executor)


def test_judge_capacity_preflight_and_cli(exported: Path, tmp_path: Path) -> None:
    """Check both fixed input size and complete answer capacity before spending."""
    pins = _pins()
    config = tmp_path / "pins.json"
    config.write_text(pins.model_dump_json())
    args = [
        "eval",
        "run",
        str(exported),
        "--models",
        "actor",
        "--judge-model",
        "review",
        "--gateway",
        str(config),
        "--dry-run",
    ]
    preview = CliRunner().invoke(app, args)
    assert preview.exit_code == 0 and "Judge review@review-rev" in preview.output, preview.output
    for key in ("max_output_tokens", "context_tokens"):
        cfg = _pins()
        cfg.models["review"] = cfg.models["review"].model_copy(update={key: 256})
        with pytest.raises(ValueError, match="Judge capacity"):
            plan_harbor(exported, ["actor"], gateway=cfg, judge_model="review")
