"""Miles fully-async buffer that waits for feedback on real serving requests."""

import asyncio
import os
from argparse import Namespace
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from aiohttp import web

from exp.common.core.artifacts import JsonObject
from exp.common.core.files import write_text_atomic
from exp.optimize.model.rl.config import RunConfig, load_config
from exp.optimize.model.rl.live.api import Endpoint, application, load_keys
from exp.optimize.model.rl.live.records import ReplaySample
from exp.optimize.model.rl.live.replay import Checkpoint, ReplayStore


class ConstructorInput(Protocol):
    """Native Miles actor configuration provided to a custom async buffer."""

    args: Namespace


class LiveBuffer:
    """Deliver one durable batch per optimizer step and keep the inference endpoint alive."""

    def __init__(
        self,
        input: ConstructorInput,
        make_endpoint: Callable[[Namespace, RunConfig], Endpoint],
        group: Callable[[ReplaySample, int], object],
    ) -> None:
        """Open replay and defer listening until Miles publishes its initial weights."""
        self.config = load_config()
        if self.config.live is None:
            raise ValueError("The live buffer requires a CLaaS run")
        self.settings = self.config.live
        self.args = input.args
        self.make_endpoint = make_endpoint
        self.group = group
        self.store = ReplayStore(
            self.config.output_dir / "replay.sqlite3",
            self.config.digest,
            self.settings,
            self.config.seed,
        )
        self.next_step = 0
        self.served = (0, 0)
        self.origin: int | None = None
        self.ready = asyncio.Event()
        self.runner: web.AppRunner | None = None

    async def _listen(self) -> None:
        """Bind only the public authenticated facade to the pod loopback."""
        keys = load_keys(Path(os.environ.get("EXP_CLAAS_KEYS_FILE", "/etc/recipe-auth/token")))
        endpoint = self.make_endpoint(self.args, self.config)
        runner = web.AppRunner(
            application(self.config, self.store, endpoint, lambda: self.served, keys, self.ready),
            access_log=None,
        )
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", self.settings.port).start()
        except BaseException:
            await runner.cleanup()
            raise
        self.runner = runner

    def admits(self, *, in_flight: int) -> bool:
        """External chat requests supply every rollout. Disable the built-in prompt producer."""
        return False

    async def put(self, input: object) -> None:
        """Reject synthetic samples if a rollout producer is unexpectedly enabled."""
        raise RuntimeError("CLaaS only admits real inference through its authenticated endpoint")

    async def get(
        self, *, num_groups: int, current_version: int | None, trainer_model_id: str | None = None
    ) -> list[object]:
        """Wait for an entire eligible batch or continue serving after the training limit."""
        if (
            trainer_model_id is not None
            or num_groups != self.config.batch_size
            or current_version is None
        ):
            raise ValueError("Expected one versioned model and a complete configured batch")
        if self.origin is None:
            self.origin = self.next_step - current_version
        if self.origin + current_version != self.next_step:
            raise RuntimeError(
                "The serving engine did not acknowledge the expected optimizer update"
            )
        await asyncio.to_thread(self.store.publish, self.next_step)
        self.served = (self.next_step, current_version)
        if self.runner is None:
            await self._listen()
        if self.next_step == self.config.optimizer_steps:
            await asyncio.Future()
        while True:
            self.ready.clear()
            selected = await asyncio.to_thread(self.store.reserve, self.next_step, num_groups)
            if selected:
                groups = [
                    self.group(item, self.next_step * num_groups + i)
                    for i, item in enumerate(selected)
                ]
                self.next_step += 1
                return groups
            await self.ready.wait()

    def get_metrics(self, trainer_model_id: str | None = None) -> dict[str, float]:
        """Publish only numeric progress, never user prompts or bearer credentials."""
        return {
            "live/next_optimizer_step": float(self.next_step),
            "live/served_policy_step": float(self.served[0]),
        }

    def state_dict(self) -> JsonObject:
        """Bind the native rollout checkpoint to the SQLite transaction containing its batch."""
        return self.store.checkpoint(self.next_step).model_dump()

    def load_state_dict(self, state: JsonObject) -> None:
        """Resume at the first step absent from the matched model and replay checkpoint."""
        self.next_step = self.store.restore(Checkpoint.model_validate(state))

    def drop_saved_state(self, state: object, *, reason: str) -> None:
        """Refuse a model resume that would discard the replay checkpoint."""
        raise ValueError("The live replay checkpoint must be restored with its adapter")


class LiveDataSource:
    """Native source identity for a rollout supplied entirely by the live buffer."""

    def __init__(self, args: object) -> None:
        """Bind the source to its complete immutable run specification."""
        self.config = load_config()

    def get_samples(self, num_samples: int) -> list:
        """Fail if the native rollout loop requests a synthetic prompt."""
        raise RuntimeError("The continual recipe receives its prompts from live clients")

    def add_samples(self, samples: list) -> None:
        """Reject retries outside the persistent replay ledger."""
        if samples:
            raise ValueError("Unexpected synthetic retry")

    def get_buffer_length(self) -> int:
        """The prompt producer has no queued prompts."""
        return 0

    def save(self, directory: Path) -> None:
        """Persist the immutable live configuration within Miles's atomic rollout checkpoint."""
        directory.mkdir(parents=True, exist_ok=True)
        write_text_atomic(directory / "dataset.sha256", self.config.digest)

    def load(self, directory: Path) -> None:
        """Reject mismatched policy, replay or optimizer settings at startup."""
        if (directory / "dataset.sha256").read_text() != self.config.digest:
            raise ValueError("Live source configuration changed")
