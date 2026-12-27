"""Check Harbor launch parameters and reward receipts without executing a model."""

import json
import re
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from exp.runtime.harbor import runner
from exp.runtime.harbor.contracts import Trial, TrialResult
from exp.runtime.harbor.runner import HarborExecutor, _result
from exp.runtime.harbor.tasks import TaskIdentity, TaskSnapshot
from exp.runtime.models.gateway import GatewayModel, GatewaySession, GatewaySettings
from exp.runtime.simulation.driver import Episode, Record
from exp.runtime.simulation.driver_test import _task


@pytest.mark.parametrize("separate", [False, True])
def test_portable_trial_grades_at_the_comparison_turn_limit(
    tmp_path: Path, *, separate: bool
) -> None:
    """One allowed tool turn must lead to grading without a second actor dispatch."""
    model = GatewayModel(
        identity="pinned",
        kind="chat",
        context_tokens=4096,
        max_output_tokens=320,
        input_usd_per_million=1,
        output_usd_per_million=1,
    )
    judge = "review" if separate else "world"
    revision = "judge-rev" if separate else model.identity
    settings = GatewaySettings(
        models={
            "actor": model,
            "world": model,
            "review": model.model_copy(update={"identity": "judge-rev"}),
        }
    )
    session = Mock(spec=GatewaySession, fingerprint=settings.fingerprint)
    original = _task()
    frozen = json.dumps(original).encode()
    task = TaskSnapshot(
        TaskIdentity(
            slug="demo",
            task_id="demo",
            revision="a" * 64,
            package_sha256="b" * 64,
            simulator="world",
            turns=3,
            actions=2,
        ),
        (("tests/task.json", frozen, 0o600),),
    )
    trial = Trial(
        attempt_id="c" * 64,
        task=task.identity,
        model="actor",
        repeat=0,
        agent="portable",
        max_turns=1,
        timeout_seconds=1200,
        maximum_cost_usd=0,
        gateway_revision=settings.fingerprint,
        simulator_revision=model.identity,
        judge_model=judge,
        judge_revision=revision,
    )
    with (
        patch.object(runner.shutil, "which", return_value="/bin/harbor"),
        patch.object(runner, "subprocess") as processes,
        patch.object(runner.tempfile, "TemporaryDirectory", return_value=nullcontext(tmp_path)),
        patch.object(runner, "_launch", return_value=TrialResult(status="scored", reward=1)) as run,
    ):
        processes.run.return_value.stdout = runner.HARBOR_VERSION
        HarborExecutor(session=session, settings=settings).run(trial, task)
    args = run.call_args.args[0]
    assert "EXPLABS_EVALUATION_TIMEOUT_SECONDS=305.0" in args
    assert f"EXPLABS_JUDGE_MODEL={judge}" in args
    assert f"EXPLABS_JUDGE_REVISION={revision}" in args
    overlay = json.loads((tmp_path / "sandbox.json").read_bytes())
    assert overlay["services"]["main"]["command"][-1] == "305.0"
    assert args[args.index("--verifier-timeout") + 1] == "1200"
    binding = Path(args[args.index("--path") + 1]) / "tests/task.json"
    calls: list[str] = []

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """Simulate a tool call, its observation and a final grade at the turn limit."""
        calls.append(str(body["model"]))
        if body["model"] == "actor":
            assert calls == ["actor"]
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call1",
                        "type": "function",
                        "function": {"name": "search", "arguments": "{}"},
                    }
                ],
            }
        messages = body["messages"]
        assert isinstance(messages, list) and isinstance(messages[-1], dict)
        event = json.loads(str(messages[-1]["content"]))
        if event["operation"] == "action":
            return {"content": '{"observation":"Jordan"}'}
        assert event["operation"] == "grade" and event["stop"] == "maximum_turns"
        return {"content": '{"results":{"name":true,"lookup":true,"length":true}}'}

    applied = json.loads(binding.read_bytes())
    assert (
        Episode(applied, complete, judge_model=judge, judge_revision=revision).run(
            actor=trial.model
        )
        == 1
    )
    assert calls == ["actor", "world", judge]
    assert applied == {**original, "max_turns": 1}
    assert task.files == (("tests/task.json", frozen, 0o600),)


@pytest.mark.parametrize("suffix", ["_oobe276", "test123_", "abc___de"])
def test_trial_name_is_safe_for_compose_images(tmp_path: Path, suffix: str) -> None:
    """Keep the Docker image, portable config and receipt aligned under unsafe temp names."""
    root = tmp_path / f"exp-trial-{suffix}"
    root.mkdir()
    settings = GatewaySettings()
    session = Mock(spec=GatewaySession, fingerprint=settings.fingerprint)
    task = TaskSnapshot(
        TaskIdentity(slug="demo", task_id="demo", revision="a" * 64, package_sha256="b" * 64),
        (),
    )
    trial = Trial(
        attempt_id="c" * 64,
        task=task.identity,
        model="actor",
        repeat=0,
        agent="portable",
        max_turns=1,
        timeout_seconds=30,
        maximum_cost_usd=0,
        gateway_revision=settings.fingerprint,
    )
    with (
        patch.object(runner.shutil, "which", return_value="/bin/harbor"),
        patch.object(runner, "subprocess") as processes,
        patch.object(runner.tempfile, "TemporaryDirectory", return_value=nullcontext(root)),
        patch.object(runner, "serve_trial", return_value=nullcontext("http://127.0.0.1/v1")),
        patch.object(
            runner, "_result", return_value=TrialResult(status="scored", reward=1)
        ) as read,
    ):
        processes.run.return_value.stdout = runner.HARBOR_VERSION
        processes.Popen.return_value.__enter__.return_value.wait.return_value = 0
        HarborExecutor(session=session, settings=settings).run(trial, task)
    args = processes.Popen.call_args.args[0]
    name = args[args.index("--trial-name") + 1]
    image = f"{name}__env-main"
    assert re.fullmatch(r"[a-z0-9]+(?:(?:__?|-+)[a-z0-9]+)*", image)
    config = Path(args[args.index("--config") + 1])
    assert json.loads(config.read_bytes())["trial_name"] == name
    assert "EXPLABS_EVALUATION_TIMEOUT_SECONDS=30.0" in args
    overlay = json.loads((root / "sandbox.json").read_bytes())
    assert overlay["services"]["main"]["command"][-1] == "30.0"
    read.assert_called_once_with(Path(args[args.index("--trials-dir") + 1]) / name / "result.json")


@pytest.mark.parametrize(
    ("raw", "status"),
    [
        ('{"reward":0.4}', "scored"),
        ('{"reward":false}', "error"),
        ('{"scored":0}', "unscored"),
        ('{"reward":2}', "error"),
        ("null", "unscored"),
    ],
)
def test_parse_original_reward(tmp_path: Path, raw: str, status: str) -> None:
    """No infra failure or unavailable verifier may be turned into a numeric zero."""
    path = tmp_path / "result.json"
    path.write_text('{"verifier_result":{"rewards":' + raw + "}}")
    result = _result(path)
    assert result.status == status
    if status == "scored":
        assert result.reward == 0.4 and result.passed is False
    else:
        assert result.reward is None


def test_harbor_verifier_deadline_is_not_a_sandbox_crash(tmp_path: Path) -> None:
    """Recognize a verifier timeout without exposing private exception details."""
    receipt = tmp_path / "result.json"
    receipt.write_text(
        json.dumps(
            {
                "exception_info": {
                    "exception_type": "VerifierTimeoutError",
                    "exception_message": "secret",
                }
            }
        )
    )
    result = _result(receipt)
    assert result.error_code == "verifier_timeout"
    assert result.reward is None and "secret" not in result.model_dump_json()


@pytest.mark.parametrize("interrupted", [True, False])
def test_cleanup_timeout_distinguishes_user_interrupt_from_trial_failure(
    tmp_path: Path, interrupted: bool
) -> None:
    """Reap a stuck child while propagating a user's request to stop execution."""
    timeout = runner.subprocess.TimeoutExpired("harbor", 30)
    with (
        patch.object(runner.subprocess, "Popen") as launch,
        patch.object(runner.os, "killpg") as kill,
    ):
        child = launch.return_value.__enter__.return_value
        child.wait.side_effect = [KeyboardInterrupt() if interrupted else timeout, timeout, -9]
        with pytest.raises(KeyboardInterrupt if interrupted else runner.subprocess.SubprocessError):
            runner._launch(["harbor"], {}, tmp_path, "trial", 30)
        kill.assert_called_once_with(child.pid, runner.signal.SIGKILL)
        assert child.wait.call_count == 3
