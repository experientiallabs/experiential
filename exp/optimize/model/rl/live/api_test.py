"""Run the real HTTP contract with an injected text and tool inference backend."""

import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from exp.common.traces.feedback import FeedbackInput
from exp.optimize.model.rl.config import LiveSettings, RunConfig
from exp.optimize.model.rl.live.api import application, chat_body
from exp.optimize.model.rl.live.capture import Completion
from exp.optimize.model.rl.live.records import ChatRequest, Experience
from exp.optimize.model.rl.live.replay import ReplayStore


class Backend:
    """A deterministic tool-call response with a versioned token trace."""

    async def complete(self, body: ChatRequest, origin: int) -> Completion:
        """Simulate the backend capturing the tokens actually used for a tool call."""
        capture = Experience.model_validate(
            dict(
                messages=body["messages"],
                tools=body.get("tools", []),
                response="call total",
                prompt_ids=[700],
                response_ids=[31, 2],
                logprobs=[-1.4, -0.2],
                loss_mask=[1, 1],
                policy_step=origin + 7,
                engine_version=7,
            )
        )
        return Completion(
            200,
            "text/event-stream",
            b'data: {"choices":[{"delta":{"tool_calls":[]}}]}\n\ndata: [DONE]\n\n',
            capture,
        )

    def render_teacher(self, capture: Experience, feedback: FeedbackInput) -> list[int]:
        """Check the original tools and correction supplied to the teacher."""
        assert capture.tools and feedback.correction == "Use total"
        return [9, 91]

    async def close(self) -> None:
        """This deterministic endpoint has no sockets to release."""


def config(path: Path) -> RunConfig:
    """Build a small two-GPU recipe with durable replay for this test."""
    return RunConfig(
        recipe="claas",
        model_revision="a" * 40,
        model_path=path,
        output_dir=path,
        batch_size=1,
        checkpoint_interval=1,
        live=LiveSettings(),
    )


def test_feedback_linked_to_tool_completion(tmp_path: Path) -> None:
    """Check authentication, request ownership, idempotency and the training record."""

    async def run() -> None:
        """Exercise the in-process HTTP service through a real client connection."""
        cfg = config(tmp_path)
        assert cfg.live
        store = ReplayStore(tmp_path / "db", cfg.digest, cfg.live, 1)
        keys = ("first-test-key-0123", "other-test-key-4567")
        app = application(
            cfg,
            store,
            Backend(),
            lambda: (4, 7),
            tuple(hashlib.sha256(k.encode()).digest() for k in keys),
            asyncio.Event(),
        )
        async with TestClient(TestServer(app)) as c:
            auth = {"Authorization": "Bearer " + keys[0]}
            assert (await c.get("/v1/models")).status == 401
            assert (await c.get("/v1/models", headers=auth)).headers["x-policy-step"] == "4"
            tool = {
                "type": "function",
                "function": {"name": "total", "parameters": {"type": "object"}},
            }
            chat = await c.post(
                "/v1/chat/completions",
                headers=auth,
                json={
                    "model": "claas",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Compute 2+2"}],
                    "tools": [tool],
                },
            )
            assert chat.status == 200 and "[DONE]" in await chat.text()
            assert chat.headers["x-policy-step"] == "4"
            feedback_headers = {
                **auth,
                "request-id": chat.headers["x-request-id"],
                "Idempotency-Key": "retry",
            }
            body = {"correction": "Use total"}
            first = await c.post("/v1/feedback", headers=feedback_headers, json=body)
            second = await c.post("/v1/feedback", headers=feedback_headers, json=body)
            assert (first.status, second.status) == (201, 200)
            assert (await first.json()) == (await second.json())
            wrong = {**feedback_headers, "Authorization": "Bearer " + keys[1]}
            assert (await c.post("/v1/feedback", headers=wrong, json=body)).status == 404
            assert (
                await c.post(
                    "/v1/feedback", headers=feedback_headers, json={"feedback": "Different"}
                )
            ).status == 409
            assert (await c.post("/v1/feedback", headers=auth, json=body)).status == 400

    asyncio.run(run())


def test_feedback_on_last_completion_when_requests_overlap(tmp_path: Path) -> None:
    """At capacity one, a slow request stays eligible when a later request finishes first."""

    async def run() -> None:
        """Control completion order through the HTTP API and check both feedback receipts."""
        started, release = asyncio.Event(), asyncio.Event()

        class OrderedBackend(Backend):
            """Keep the first inference request open while a second request completes."""

            async def complete(self, body: ChatRequest, origin: int) -> Completion:
                """Wait for the second response before completing the slow request."""
                if body["messages"][0]["content"] == "slow":
                    started.set()
                    await release.wait()
                return await super().complete(body, origin)

        cfg = config(tmp_path).model_copy(update={"live": LiveSettings(capacity=1)})
        assert cfg.live is not None
        store = ReplayStore(tmp_path / "db", cfg.digest, cfg.live, 1)
        key = "overlap-fixture-key"
        auth = {"Authorization": "Bearer " + key}
        app = application(
            cfg,
            store,
            OrderedBackend(),
            lambda: (4, 7),
            (hashlib.sha256(key.encode()).digest(),),
            asyncio.Event(),
        )
        async with asyncio.timeout(10), TestClient(TestServer(app)) as client:

            async def chat(text: str) -> str:
                """Send a tool-enabled chat and return its authenticated feedback reference."""
                response = await client.post(
                    "/v1/chat/completions",
                    headers=auth,
                    json={
                        "model": "claas",
                        "messages": [{"role": "user", "content": text}],
                        "tools": [{"type": "function", "function": {"name": "total"}}],
                    },
                )
                assert response.status == 200 and response.headers["x-policy-step"] == "4"
                return response.headers["x-request-id"]

            slow = asyncio.create_task(chat("slow"))
            await started.wait()
            try:
                fast_id = await chat("fast")
            finally:
                release.set()
            slow_id = await slow
            for request_id, status in ((slow_id, 201), (fast_id, 404)):
                reply = await client.post(
                    "/v1/feedback",
                    headers={**auth, "request-id": request_id},
                    json={"correction": "Use total"},
                )
                assert reply.status == status

    asyncio.run(run())


def test_unsupported_sampling_and_media(tmp_path: Path) -> None:
    """Prevent an unsupported decode distribution or image from becoming training evidence."""

    base = {"model": "claas", "messages": [{"role": "user", "content": "hi"}]}
    for update in (
        {"n": 2},
        {"top_p": 0.9},
        {"lora_path": "other"},
        {"temperature": 0},
        {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
    ):
        with pytest.raises(ValueError):
            chat_body(json.dumps({**base, **update}).encode(), config(tmp_path))
