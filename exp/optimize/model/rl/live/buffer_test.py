"""Exercise optimizer admission, engine acknowledgments, restart and the final serving wait."""

import asyncio
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import web

from exp.common.traces.feedback import FeedbackInput
from exp.optimize.model.rl.config import LiveSettings, RunConfig
from exp.optimize.model.rl.live.api import Endpoint
from exp.optimize.model.rl.live.buffer import LiveBuffer
from exp.optimize.model.rl.live.records import Experience, ReplaySample


def endpoint(args: Namespace, cfg: RunConfig) -> Endpoint:
    """Refuse real network startup in this buffer-only test."""
    raise AssertionError("An HTTP runner is already attached")


def test_drain_restart_and_final_serving_wait(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Advance only on complete batches acknowledged by the engine, including after restart."""
    cfg = RunConfig(
        recipe="claas",
        live=LiveSettings(max_reuse=1),
        model_revision="a" * 40,
        model_path=tmp_path,
        output_dir=tmp_path,
        batch_size=1,
        optimizer_steps=2,
        warmup_steps=0,
        checkpoint_interval=1,
    )
    monkeypatch.setattr("exp.optimize.model.rl.live.buffer.load_config", lambda: cfg)

    def new() -> LiveBuffer:
        """Reopen replay with a test group adapter and an attached HTTP runner."""
        b = LiveBuffer(
            SimpleNamespace(args=Namespace()), endpoint, lambda item, index: (item, index)
        )
        b.runner = web.AppRunner(web.Application())
        return b

    def submit(b: LiveBuffer, step: int) -> None:
        """Commit feedback and wake the optimizer through the service's event."""
        rid = b.store.begin("key")
        record = Experience(
            messages=[{"role": "user", "content": "Hi"}],
            response="ok",
            prompt_ids=[2],
            response_ids=[81],
            loss_mask=[1],
            logprobs=[-0.8],
            engine_version=step + 3,
            policy_step=step,
        )
        b.store.finish("key", rid, record)
        b.store.feedback(
            "key", rid, FeedbackInput(feedback="Keep this style"), None, lambda c, f: [5, 3]
        )
        b.ready.set()

    async def run() -> None:
        """Drive native get/save/load calls through two acknowledgments and the training limit."""
        b = new()
        assert not b.admits(in_flight=0)
        initial = asyncio.create_task(b.get(num_groups=1, current_version=3))
        async with asyncio.timeout(3):
            while b.served != (0, 3):
                await asyncio.sleep(0.001)
        assert b.served == (0, 3) and not initial.done()
        submit(b, 0)
        first = await asyncio.wait_for(initial, 3)
        assert len(first) == 1 and b.next_step == 1
        saved = b.state_dict()
        with pytest.raises(RuntimeError, match="acknowledge"):
            await b.get(num_groups=1, current_version=3)
        resumed = new()
        resumed.load_state_dict(saved)
        submit(resumed, 1)
        second = await resumed.get(num_groups=1, current_version=0)
        assert len(second) == 1 and resumed.served == (1, 0) and resumed.next_step == 2
        assert isinstance(second[0], tuple) and isinstance(second[0][0], ReplaySample)
        idle = asyncio.create_task(resumed.get(num_groups=1, current_version=1))
        async with asyncio.timeout(3):
            while resumed.served != (2, 1):
                await asyncio.sleep(0.001)
        assert resumed.served == (2, 1) and not idle.done()
        idle.cancel()
        with pytest.raises(asyncio.CancelledError):
            await idle
        stale = new()
        stale.load_state_dict(saved)
        with pytest.raises(ValueError, match="older policy"):
            await stale.get(num_groups=1, current_version=0)
        with pytest.raises(ValueError, match="older policy"):
            await new().get(num_groups=1, current_version=0)

    asyncio.run(run())
