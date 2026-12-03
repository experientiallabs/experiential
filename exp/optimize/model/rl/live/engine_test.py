"""Exercise tool feedback against the installed Qwen tokenizer in the Miles image."""

import asyncio
import os
from argparse import Namespace
from pathlib import Path

import pytest

from exp.common.traces.feedback import FeedbackInput
from exp.optimize.model.rl.config import LiveSettings, RunConfig
from exp.optimize.model.rl.live.records import Experience


def test_tool_feedback_with_native_tokenizer(tmp_path: Path) -> None:
    """The Qwen template must receive parsed arguments when a client used JSON on the wire."""
    if not (snapshot := os.environ.get("EXP_RL_TEST_MODEL")):
        pytest.skip("Set EXP_RL_TEST_MODEL to the Qwen snapshot in the native Miles image")
    from exp.optimize.model.rl.live.engine import MilesEndpoint

    model = Path(snapshot)
    config = RunConfig(
        recipe="claas",
        model_path=model,
        model_revision=model.name,
        output_dir=tmp_path,
        live=LiveSettings(),
        checkpoint_interval=1,
        enable_thinking=False,
    )
    capture = Experience(
        messages=[
            {"role": "user", "content": "Read the invoice."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path":"invoice.txt"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "Invoice 84"},
        ],
        tools=[
            {"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}
        ],
        response="84",
        prompt_ids=[1],
        response_ids=[2],
        logprobs=[-0.5],
        loss_mask=[1],
        policy_step=0,
        engine_version=0,
    )
    endpoint = MilesEndpoint(Namespace(chat_template_path=None), config)
    try:
        ids = endpoint.render_teacher(capture, FeedbackInput(feedback="Keep the invoice number."))
        rendered = endpoint.tokenizer.decode(ids)
        assert "invoice.txt" in rendered and "Keep the invoice number." in rendered
    finally:
        asyncio.run(endpoint.close())
