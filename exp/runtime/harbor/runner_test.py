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
from exp.runtime.models.gateway import GatewaySession, GatewaySettings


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
