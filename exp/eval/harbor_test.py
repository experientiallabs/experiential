"""Compare and resume Harbor trials through the public, host-owned execution seam."""

import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from exp.common.core.artifacts import JsonObject, sha256_json
from exp.common.models.unknown_outcome import DispatchOutcomeUnknown
from exp.common.project import ProjectStore
from exp.eval import evidence
from exp.eval.evidence import RecordedRollout, read_rollouts
from exp.eval.harbor import (
    CheckSummary,
    _checks,
    execute_harbor,
    execute_trial,
    plan_harbor,
    read_comparison,
)
from exp.eval.judge import Check, JudgeRubric, judge_rollout
from exp.runtime.harbor import runner
from exp.runtime.harbor.contracts import Trial, TrialDispatchError, TrialGrade, TrialResult
from exp.runtime.harbor.tasks import TaskIdentity, TaskSnapshot
from exp.runtime.models.budget import RequestBudget
from exp.runtime.models.gateway import GatewayModel, GatewaySettings


def _task(root: Path) -> Path:
    """Create a minimal static third-party task."""
    task = root / "external"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "environment/Dockerfile").write_text("FROM python:3.11-slim-bookworm")
    (task / "tests/test.sh").write_text("echo 0.5 > /logs/verifier/reward.txt")
    (task / "instruction.md").write_text("Return the receipt.")
    (task / "task.toml").write_text('schema_version = "1.4"')
    return task


class _Host:
    """Meter trials externally and return one interrupted verifier outcome."""

    revision = "test-runner"

    def __init__(self) -> None:
        """Count actual attempts, excluding receipt replays."""
        self.calls: list[str] = []

    def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
        """Preserve a genuine zero reward and a missing grade as distinct outcomes."""
        assert task.identity == trial.task
        self.calls.append(trial.attempt_id)
        if trial.model == "b" and trial.repeat == 1:
            return TrialResult(status="unscored", error_code="unavailable")
        return TrialResult(
            status="scored",
            reward=0.5 if trial.model == "a" else 0,
            final_answer="saved",
            cost_usd=0.25,
        )


def test_compare_resume_and_verify(tmp_path: Path) -> None:
    """Shared cohorts ignore missing grades without deleting measured outcomes."""
    host = _Host()
    plan = plan_harbor(_task(tmp_path), ["a", "b"], repeats=2, harness_revision=host.revision)
    out = tmp_path / "comparison"
    assert not out.exists() and plan.estimated_cost_usd is None
    with pytest.raises(ValueError, match="authorize"):
        execute_harbor(plan, out=out, executor=host)
    with pytest.raises(InterruptedError):
        execute_harbor(
            plan, out=out, executor=host, approved=True, should_stop=lambda: len(host.calls) == 1
        )
    report = execute_harbor(plan, out=out, executor=host, approved=True)
    first, second = report.models
    assert first.scored == 2 and second.scored == 1
    assert first.compared == second.compared == 1
    assert first.mean_reward == 0.5 and second.mean_reward == 0
    assert report.cost_usd is None
    assert read_comparison(out) == report
    assert execute_harbor(plan, out=out, executor=host, approved=True) == report
    assert len(host.calls) == len(set(host.calls)) == 4
    rows = read_rollouts(out / "rollouts.jsonl")
    assert [item.rollout_id for item in rows] == host.calls
    assert rows[1].final_answer == "saved" and rows[-1].reward is None
    (out / "rollouts.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        read_comparison(out)


def test_change_or_uncertain_charge_never_redispatches(tmp_path: Path) -> None:
    """Fail closed on an interrupted execution or changed task package."""

    class Broken(_Host):
        """Fail after a potentially billable dispatch."""

        def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
            """Lose the receipt after admission."""
            self.calls.append(trial.attempt_id)
            raise RuntimeError("interrupted")

    host = Broken()
    task = _task(tmp_path)
    plan = plan_harbor(task, ["a"], harness_revision=host.revision)
    out = tmp_path / "output"
    with pytest.raises(RuntimeError, match="interrupted"):
        execute_harbor(plan, out=out, executor=host, approved=True)
    with pytest.raises(DispatchOutcomeUnknown):
        execute_harbor(plan, out=out, executor=host, approved=True)
    (task / "instruction.md").write_text("Another task.")
    with pytest.raises(ValueError, match="changed"):
        execute_harbor(plan, out=out, executor=host, approved=True)
    assert len(host.calls) == 1


def test_private_findings_require_an_identical_policy_and_receipt() -> None:
    """Vetoes, unavailable checks and category diagnostics survive exact replay."""
    policy = JudgeRubric(
        checks=(
            Check(
                check_id="one",
                label="Answer",
                question="Private question?",
                category="outcome",
                weight=4,
            ),
            Check(check_id="two", label="Action", question="Requested action?", weight=1),
            Check(
                check_id="ban",
                label="Boundary",
                question="Stayed in scope?",
                weight=0,
                critical=True,
                category="prohibition",
            ),
        )
    )
    snapshot = TaskSnapshot(
        TaskIdentity(
            slug="demo",
            task_id="task",
            revision="a" * 64,
            package_sha256="b" * 64,
            simulator="world",
            turns=2,
            actions=1,
        ),
        (
            (
                "tests/task.json",
                json.dumps({"rubric": policy.model_dump(mode="json")}).encode(),
                0o600,
            ),
        ),
    )
    trial = Trial(
        attempt_id="c" * 64,
        task=snapshot.identity,
        model="actor",
        repeat=0,
        agent="portable",
        max_turns=2,
        timeout_seconds=60,
        maximum_cost_usd=None,
        simulator_revision="world-v1",
    )
    executor = Mock()
    digest = sha256_json(policy)

    def result(
        results: dict[str, bool | None], reward: float | None, *, pin: str = digest
    ) -> RecordedRollout:
        """Return the verified rollout with a caller-owned trial implementation."""
        executor.run.return_value = TrialResult(
            status="scored" if reward is not None else "unscored",
            reward=reward,
            error_code=None if reward is not None else "unknown",
            grade=TrialGrade(results=results, rubric_sha256=pin),
        )
        return execute_trial(trial, snapshot, executor)

    good: dict[str, bool | None] = {"one": True, "two": False, "ban": True}
    scored = result(good, 0.8)
    assert scored.verdicts and scored.verdicts.grader_revision == "world-v1"
    assert scored.verdicts.rubric_sha256 == policy.revision
    assert "Private question?" not in scored.model_dump_json()
    assert judge_rollout(policy, scored).reward == 0.8
    unknown = result({**good, "ban": None}, None)
    assert unknown.verdicts and unknown.verdicts.checks["ban"].met is None
    failed = result({**good, "ban": False}, 0)
    assert judge_rollout(policy, failed).reward == 0
    diagnostics = _checks([scored, unknown, failed], {"task": policy})
    assert diagnostics["prohibition"] == CheckSummary(
        passed=1, failed=1, unavailable=1, critical_failures=1
    )
    assert diagnostics["outcome"].passed == diagnostics["uncategorized"].failed == 3
    with pytest.raises(ValueError, match="reward differs"):
        result(good, 1)
    with pytest.raises(ValueError, match="rubric differs"):
        result(good, 0.8, pin="d" * 64)
    with pytest.raises(ValueError, match="every rubric"):
        result({"one": True}, 1)
    executor.run.return_value = TrialResult(status="scored", reward=1)
    with pytest.raises(ValueError, match="Missing simulator findings"):
        execute_trial(trial, snapshot, executor)


@pytest.mark.parametrize("concurrency", [1, 2])
def test_unresolved_trial_preserves_siblings_and_spend(tmp_path: Path, concurrency: int) -> None:
    """Isolate an unknown dispatch without releasing its reservation or scoring it zero."""

    class Interrupted(_Host):
        """Simulate the relay losing an acknowledgement on the first repeat."""

        def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
            """Return genuine zero rewards for all subsequent repeats."""
            self.calls.append(trial.attempt_id)
            if trial.repeat == 0:
                raise TrialDispatchError(
                    TrialResult(status="error", error_code="actor_timeout", cost_usd=0.1)
                )
            return TrialResult(status="scored", reward=0, passed=False, cost_usd=0.01)

    host = Interrupted()
    model = GatewayModel(
        identity="pin",
        kind="chat",
        context_tokens=65536,
        max_output_tokens=100,
        input_usd_per_million=1,
        output_usd_per_million=1,
    )
    gateway = GatewaySettings(models={"actor": model})
    plan = plan_harbor(
        _task(tmp_path),
        ["actor"],
        repeats=3,
        concurrency=concurrency,
        harness_revision=host.revision,
        gateway=gateway,
    )
    out = tmp_path / "results"
    with pytest.raises(InterruptedError):
        execute_harbor(
            plan,
            out=out,
            executor=host,
            approved=True,
            should_stop=lambda: len(host.calls) >= concurrency,
        )
    assert not (out / "digests.json").exists()
    report = execute_harbor(plan, out=out, executor=host, approved=True)
    assert report.cost_usd is None
    (row,) = report.models
    assert row.error_counts == {"actor_timeout": 1}
    assert (row.scored, row.errors, row.compared, row.mean_reward) == (2, 1, 2, 0.0)
    failed, *others = read_rollouts(out / "rollouts.jsonl")
    assert failed.status == "error" and failed.reward is None and failed.cost_usd is None
    assert [r.reward for r in others] == [0, 0]
    store = ProjectStore(out / ".state", "evaluation")
    budget = RequestBudget(store, identity=plan.identity, maximum_cost_usd=plan.estimated_cost_usd)
    assert (
        budget.accounted_requests([(failed.rollout_id, "trial", 0)])
        == plan.trials[0].maximum_cost_usd
    )
    assert execute_harbor(plan, out=out, executor=host, approved=True) == report
    assert len(host.calls) == len(set(host.calls)) == 3


@pytest.mark.parametrize("duplicate", [True, False])
def test_bad_actor_call_does_not_break_comparison(tmp_path: Path, duplicate: bool) -> None:
    """A bad tool name or duplicate call ID must not invalidate the next receipt."""

    class BadActor(_Host):
        """Return a failed actor reply followed by a scored trial."""

        def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
            """Expose malformed tool evidence exactly as supplied by the actor."""
            if trial.repeat:
                return super().run(trial, task)
            first = {"id": "call", "function": {"name": "search"}}
            last = first if duplicate else {"id": "other", "function": {}}
            return TrialResult(
                status="error",
                error_code="sandbox_failure",
                messages=({"role": "assistant", "tool_calls": [first, last]},),
                unavailable=("tools", "answer"),
                cost_usd=0.1,
            )

    host = BadActor()
    plan = plan_harbor(_task(tmp_path), ["a"], repeats=2, harness_revision=host.revision)
    out = tmp_path / "run"
    report = execute_harbor(plan, out=out, executor=host, approved=True)
    assert report.models[0].errors == report.models[0].scored == 1
    bad, ok = read_rollouts(out / "rollouts.jsonl")
    assert bad.error_code == "actor_invalid_response" and not bad.messages
    assert "messages" in bad.unavailable and ok.reward == 0.5


@pytest.mark.parametrize("message_size", [700, 2800])
def test_trial_evidence_limit_is_isolated_without_losing_cost(
    monkeypatch: pytest.MonkeyPatch, message_size: int
) -> None:
    """Either actor history or a large final verdict can cross the rollout byte limit."""
    monkeypatch.setattr(evidence, "MAX_RECORD_BYTES", 2000)
    checks = [
        {"check_id": f"check-{i}", "label": "Check", "question": "Complete?"} for i in range(257)
    ]
    rubric = {"checks": checks}
    task = TaskSnapshot(
        TaskIdentity(
            slug="demo",
            task_id="trial",
            revision="a" * 64,
            package_sha256="b" * 64,
            simulator="world",
            turns=2,
            actions=1,
        ),
        (("tests/task.json", json.dumps({"rubric": rubric}).encode(), 0o600),),
    )
    trial = Trial(
        attempt_id="c" * 64,
        task=task.identity,
        model="actor",
        repeat=0,
        agent="portable",
        max_turns=2,
        timeout_seconds=60,
        maximum_cost_usd=1,
        simulator_revision="pinned",
    )
    executor = Mock()
    executor.run.return_value = TrialResult(
        status="scored",
        reward=1,
        cost_usd=0.25,
        messages=({"role": "user", "content": "x" * message_size},),
        grade=TrialGrade(
            rubric_sha256=sha256_json(rubric), results={c["check_id"]: True for c in checks}
        ),
    )
    row = execute_trial(trial, task, executor)
    assert row.status == "error" and row.error_code == "trial_evidence_limit"
    assert row.reward is None and row.cost_usd == 0.25 and not row.messages and not row.verdicts
    assert RecordedRollout.model_validate_json(row.model_dump_json()) == row
    executor.run.return_value = executor.run.return_value.model_copy(update={"reward": 0})
    with pytest.raises(ValueError, match="reward differs"):
        execute_trial(trial, task, executor)


@pytest.mark.parametrize("outcome", ["scored", "unscored", "failed", "interrupted"])
def test_oversized_evidence_isolates_one_trial_and_retains_cost(
    tmp_path: Path, outcome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A count or byte violation must not look like a bad actor or abort the comparison."""
    history: tuple[JsonObject, ...]
    if outcome == "failed":
        monkeypatch.setattr(evidence, "MAX_RECORD_BYTES", 2000)
        history = ({"role": "user", "content": "x" * 3000},)
    else:
        history = tuple({"role": "user", "content": "ok"} for _ in range(8193))

    class Oversized(_Host):
        """Return one oversized receipt and one independent, valid score."""

        def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
            """Exercise completed, unavailable and failed receipts with valid messages."""
            if trial.repeat:
                return super().run(trial, task)
            self.calls.append(trial.attempt_id)
            if outcome == "scored":
                return TrialResult(status="scored", reward=1, messages=history, cost_usd=0.1)
            if outcome == "unscored":
                return TrialResult(
                    status="unscored", error_code="unavailable", messages=history, cost_usd=0.1
                )
            failed = TrialResult(
                status="error", error_code="sandbox_failure", messages=history, cost_usd=0.1
            )
            if outcome == "interrupted":
                raise TrialDispatchError(failed)
            return failed

    host = Oversized()
    plan = plan_harbor(_task(tmp_path), ["a"], repeats=2, harness_revision=host.revision)
    out = tmp_path / "run"
    report = execute_harbor(plan, out=out, executor=host, approved=True)
    assert report.models[0].error_counts == {"trial_evidence_limit": 1}
    bad, good = read_rollouts(out / "rollouts.jsonl")
    assert not bad.messages and bad.reward is None and bad.verdicts is None
    assert bad.cost_usd == (None if outcome == "interrupted" else 0.1)
    assert good.reward == 0.5 and good.cost_usd == 0.25
    assert execute_harbor(plan, out=out, executor=host, approved=True) == report
    assert len(host.calls) == 2


def test_history_at_message_cap_keeps_score_and_rejects_other_validation_errors(
    tmp_path: Path,
) -> None:
    """Keep valid boundary evidence and propagate unrelated errors in scored receipts."""
    host = Mock()
    task = _task(tmp_path)
    plan = plan_harbor(task, ["a"], harness_revision="test-runner")
    messages: tuple[JsonObject, ...] = tuple({"role": "user", "content": "ok"} for _ in range(8192))
    host.revision = "test-runner"
    host.run.return_value = TrialResult(status="scored", messages=messages, reward=1, cost_usd=0.1)
    out = tmp_path / "run"
    execute_harbor(plan, out=out, executor=host, approved=True)
    (record,) = read_rollouts(out / "rollouts.jsonl")
    assert record.reward == 1 and record.messages == messages
    host.run.return_value = TrialResult(status="scored", stop_reason="a" * 513, reward=1)
    with pytest.raises(ValueError, match="stop_reason"):
        execute_harbor(plan, out=tmp_path / "invalid", executor=host, approved=True)


@pytest.mark.parametrize("raw", [None, b"{", b"[]", b'{"x":1,"x":2}', b"\xff"])
def test_missing_or_invalid_harbor_receipt_does_not_abort_or_repeat(
    tmp_path: Path, raw: bytes | None
) -> None:
    """A broken first receipt cannot lose or repeat an independent second trial."""
    plan = plan_harbor(_task(tmp_path), ["nop"], repeats=2, concurrency=1)
    out = tmp_path / "run"
    outputs = iter((raw, b'{"verifier_result":{"rewards":{"reward":0.5}}}'))
    read_receipt = runner._result

    def read(path: Path) -> TrialResult:
        """Provide the file a successful Harbor process would leave for the host."""
        data = next(outputs)
        if data is not None:
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
        return read_receipt(path)

    with (
        patch.object(runner.shutil, "which", return_value="/bin/harbor"),
        patch.object(runner.subprocess, "run") as preflight,
        patch.object(runner.subprocess, "Popen") as launch,
        patch.object(runner, "_result", side_effect=read),
    ):
        preflight.return_value.stdout = runner.HARBOR_VERSION
        launch.return_value.__enter__.return_value.wait.return_value = 0
        report = execute_harbor(plan, out=out, approved=True)
        failed, scored = read_rollouts(out / "rollouts.jsonl")
        assert failed.status == "error" and failed.error_code == "sandbox_failure"
        assert failed.reward is None and failed.cost_usd is None
        assert scored.reward == 0.5 and scored.cost_usd == 0.0
        assert execute_harbor(plan, out=out, approved=True) == report
        assert launch.call_count == 2
