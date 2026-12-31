"""Run the pinned Harbor CLI in an isolated environment with one Docker trial per call."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from exp.common.core.artifacts import JsonObject
from exp.common.traces.ingest.json_strict import reject_duplicate_json_keys
from exp.runtime.harbor import bridge
from exp.runtime.harbor.contracts import Trial, TrialDispatchError, TrialResult
from exp.runtime.harbor.relay import GradeCapacityError, TrialRelay, serve_trial
from exp.runtime.harbor.tasks import TaskSnapshot
from exp.runtime.models.gateway import (
    GatewayCallError,
    GatewayOutcomeUnknown,
    GatewaySession,
    GatewaySettings,
)

HARBOR_VERSION = "0.25.0"
HARNESS_REVISION = f"harbor-{HARBOR_VERSION}-docker-v6"


def _environment(directory: Path) -> dict[str, str]:
    """Keep unrelated API keys, cloud credentials and user configuration out of the child."""
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(directory),
        "TMPDIR": str(directory),
        "HARBOR_TELEMETRY": "0",
        "DO_NOT_TRACK": "1",
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def _bridge(root: Path, folder: Path, trial_name: str, timeout: float) -> tuple[Path, Path]:
    """Mount only one private socket and its loopback bridge into the isolated verifier."""
    grant = root / "channel"
    grant.mkdir(mode=0o700)
    shutil.copyfile(bridge.__file__, grant / "bridge.py")
    overlay = root / "sandbox.json"
    overlay.write_text(
        json.dumps(
            {
                "services": {
                    "main": {
                        "network_mode": "none",
                        "command": ["python3", "-I", "/run/exp/bridge.py", str(timeout)],
                        "volumes": [
                            {
                                "type": "bind",
                                "source": str(grant),
                                "target": "/run/exp",
                                "read_only": True,
                            }
                        ],
                    }
                }
            }
        )
    )
    config = root / "trial.json"
    config.write_text(
        json.dumps(
            {
                "task": {"path": str(folder)},
                "trial_name": trial_name,
                "environment": {"extra_docker_compose": [str(overlay)]},
            }
        )
    )
    return config, grant / "session.sock"


def _result(path: Path) -> TrialResult:
    """Accept one finite scalar, separating an absent grade from an incorrect answer."""
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Harbor returned no readable receipt. Check the sandbox and harness.")
    raw = json.loads(path.read_bytes(), object_pairs_hook=reject_duplicate_json_keys)
    if not isinstance(raw, dict):
        raise ValueError("Expected a Harbor trial receipt.")
    failure = raw.get("exception_info")
    if isinstance(failure, dict) and failure.get("exception_type") == "VerifierTimeoutError":
        return TrialResult(status="error", error_code="verifier_timeout")
    if failure:
        return TrialResult(status="error", error_code="sandbox_failure")
    verifier = raw.get("verifier_result")
    rewards = verifier.get("rewards") if isinstance(verifier, dict) else None
    if not rewards or (isinstance(rewards, dict) and rewards.get("scored") == 0):
        return TrialResult(status="unscored", error_code="verifier_unscored")
    if not isinstance(rewards, dict) or set(rewards) != {"reward"}:
        return TrialResult(status="error", error_code="invalid_reward")
    score = rewards["reward"]
    if type(score) not in (int, float) or not 0 <= score <= 1:
        return TrialResult(status="error", error_code="invalid_reward")
    return TrialResult(status="scored", reward=score, passed=score == 1.0)


def _launch(
    args: list[str], env: dict[str, str], root: Path, trial_name: str, timeout: int
) -> TrialResult:
    """Give Harbor time to tear down the sandbox before enforcing a hard process stop."""
    with subprocess.Popen(
        args,
        env=env,
        cwd=root,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    ) as child:
        try:
            code = child.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
                if isinstance(exc, KeyboardInterrupt):
                    raise exc from None
                raise subprocess.SubprocessError(
                    f"Harbor cleanup timed out. Inspect Docker project {trial_name}__env."
                ) from None
            if isinstance(exc, KeyboardInterrupt):
                raise
            return TrialResult(status="error", error_code="trial_timeout")
        if code:
            return TrialResult(status="error", error_code="sandbox_failure")
    try:
        return _result(root / "trials" / trial_name / "result.json")
    except (ValueError, RecursionError):
        # An unreadable result after dispatch is a harness failure. Do not
        # expose the raw receipt or catch validation errors from the caller.
        raise subprocess.SubprocessError("Harbor did not return a valid trial receipt.") from None


def _attach(result: TrialResult, relay: TrialRelay | None, elapsed: float) -> TrialResult:
    """Attach actor evidence and final verdicts without copying simulator context."""
    changes: JsonObject = {"latency_seconds": elapsed, "cost_usd": relay.cost if relay else 0.0}
    if relay and result.error_code == "sandbox_failure" and relay.error_code:
        changes["error_code"] = relay.error_code
    if relay and relay.grade and result.status != "error":
        changes["grade"] = relay.grade.model_dump(mode="json")
    if relay and relay.actor_calls:
        changes["usage"] = {"input_tokens": relay.inputs, "output_tokens": relay.outputs}
        changes["stop_reason"] = relay.episode_stop or relay.stop_reason
        if not relay.partial and relay.messages:
            changes["messages"] = list(relay.messages)
            last = relay.messages[-1]
            answer = last.get("content")
            if relay.error_code and relay.role == "actor":
                changes["unavailable"] = ["answer"]
            elif last.get("tool_calls"):
                # The actor never received another turn to observe these tool results.
                changes["unavailable"] = ["tools", "answer"]
            elif last.get("role") == "assistant" and isinstance(answer, str):
                changes["final_answer"] = answer
            elif (
                relay.trial.agent == "portable"
                and last.get("role") == "assistant"
                and answer is None
                and result.status != "error"
                and relay.stop_reason == "stop"
                and relay.actor_calls >= 2
                and any(m.get("role") == "tool" for m in relay.messages[:-1])
            ):
                changes["final_answer"] = ""
        else:
            changes["unavailable"] = ["messages", "tools", "answer"]
    return TrialResult.model_validate({**result.model_dump(mode="json"), **changes})


class HarborExecutor:
    """Launch one official Harbor trial with an optional caller-owned gateway session."""

    revision = HARNESS_REVISION

    def __init__(
        self,
        *,
        session: GatewaySession | None = None,
        settings: GatewaySettings | None = None,
        executable: str = "harbor",
    ) -> None:
        """Validate the isolated runner before admitting any trial."""
        binary = shutil.which(executable)
        if not binary:
            raise ValueError(f"Install harbor=={HARBOR_VERSION} separately and add harbor to PATH.")
        self.binary = str(Path(binary).absolute())
        self.session = session
        self.settings = settings
        with tempfile.TemporaryDirectory() as tmp:
            env = _environment(Path(tmp))
            result = subprocess.run(
                [self.binary, "--version"],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            if result.stdout.strip() != HARBOR_VERSION:
                raise ValueError(f"Install harbor=={HARBOR_VERSION} for this trial plan.")
            try:
                subprocess.run(
                    ["docker", "info"],
                    cwd=tmp,
                    env=env,
                    capture_output=True,
                    timeout=15,
                    check=True,
                )
            except (OSError, subprocess.SubprocessError):
                raise ValueError(
                    "Start a local Docker daemon and check access before running Harbor."
                ) from None

    def run(self, trial: Trial, task: TaskSnapshot) -> TrialResult:
        """Run the frozen task with bounded gateway access and discard raw sandbox output.

        Args:
            trial: Authorized actor, verifier and resource limits.
            task: Independently verified task snapshot from the same plan.

        Returns:
            The original reward and any available actor evidence.

        Raises:
            ValueError: Identity mismatch or expired authority.
            TrialDispatchError: Trial execution, cleanup or receipt collection failed.
            OSError: The temporary directory or executable is unavailable.
        """
        if trial.task != task.identity:
            raise ValueError("Harbor task differs from the admitted snapshot.")
        started = time.monotonic()
        relay = None
        with tempfile.TemporaryDirectory(prefix="exp-trial-") as tmp:
            root = Path(tmp)
            # Compose builds <trial_name>__env-main. Tempfile underscores can form
            # invalid image separators at either end of the random suffix.
            trial_name = f"exp-trial-{secrets.token_hex(12)}"
            source = root / "source"
            source.mkdir()
            folder = task.materialize(
                source, max_turns=trial.max_turns if trial.agent == "portable" else None
            )
            env = _environment(root)
            args = [
                self.binary,
                "trial",
                "start",
                "--path",
                str(folder),
                "--trials-dir",
                str(root / "trials"),
                "--trial-name",
                trial_name,
                "--env",
                "docker",
                "--delete",
            ]
            receipt = None
            try:
                with ExitStack() as stack:
                    if trial.agent in ("nop", "oracle"):
                        args += ["--agent", trial.agent]
                    else:
                        if not self.session or not self.settings:
                            raise ValueError("Supply a pinned, authorized gateway for the trial.")
                        relay = TrialRelay(trial, self.session, self.settings)
                        if trial.agent == "portable":
                            # Leave time for the host to report a provider deadline over the socket.
                            timeout = min(
                                self.settings.timeout_seconds + 5.0, float(trial.timeout_seconds)
                            )
                            config, socket_path = _bridge(root, folder, trial_name, timeout)
                            args += ["--config", str(config)]
                            url = stack.enter_context(serve_trial(relay, socket_path))
                            env["EXP_TRIAL_TOKEN"] = relay.token
                            args += [
                                "--agent",
                                "nop",
                                "--verifier-timeout",
                                str(trial.timeout_seconds),
                                "--verifier-env",
                                f"EXPLABS_EVALUATION_GATEWAY_URL={url}",
                                "--verifier-env",
                                "EXPERIENTIAL_EVALUATION_KEY=${EXP_TRIAL_TOKEN}",
                                "--verifier-env",
                                f"EXPLABS_ACTOR_MODEL={trial.model}",
                                "--verifier-env",
                                f"EXPLABS_JUDGE_MODEL={trial.judge_model}",
                                "--verifier-env",
                                f"EXPLABS_JUDGE_REVISION={trial.judge_revision}",
                                "--verifier-env",
                                f"EXPLABS_EVALUATION_TIMEOUT_SECONDS={timeout}",
                            ]
                        else:
                            url = stack.enter_context(serve_trial(relay))
                            env["OPENAI_API_KEY"] = relay.token
                            args += [
                                "--agent",
                                "terminus-2",
                                "--model",
                                f"openai/{trial.model}",
                                "--base-url",
                                url,
                                "--api-key-name",
                                "OPENAI_API_KEY",
                                "--api-format",
                                "openai_chat_completions",
                                "--agent-kwarg",
                                f"max_turns={trial.max_turns}",
                            ]
                    receipt = _launch(args, env, root, trial_name, trial.timeout_seconds)
            except GradeCapacityError:
                # No judge request was sent. Keep the settled cost of earlier
                # turns and preserve any deadline already reported by Harbor.
                if receipt is None or receipt.error_code not in (
                    "trial_timeout",
                    "verifier_timeout",
                ):
                    receipt = TrialResult(status="error", error_code="grader_capacity")
            except InterruptedError:
                raise
            except (GatewayCallError, OSError, subprocess.SubprocessError) as exc:
                code = "sandbox_failure"
                if relay and isinstance(exc, (GatewayCallError, TimeoutError)):
                    timed_out = isinstance(exc, TimeoutError) or (
                        isinstance(exc, GatewayOutcomeUnknown) and exc.timed_out
                    )
                    code = f"{relay.role}_timeout" if timed_out else f"{relay.role}_gateway_error"
                # Teardown can finish an outstanding model call after Harbor already timed out.
                failure = (
                    receipt
                    if receipt and receipt.error_code in ("trial_timeout", "verifier_timeout")
                    else TrialResult(status="error", error_code=code)
                )
                raise TrialDispatchError(
                    _attach(failure, relay, time.monotonic() - started)
                ) from exc
            return _attach(receipt, relay, time.monotonic() - started)
