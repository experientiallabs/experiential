"""Admission CPU for long Claude Code prompts on a long route of one repeated wire.

Admits a ~200k and a ~1M token ``/v1/messages`` body on a 17-rung Anthropic
pool (one provider model on 17 credentials) through the real control plane,
then takes the first reservation, and measures the bridge thread's CPU time
for both steps. The reference turns every admission reuse off
(``reference_admission``): a payload build and preflight per rung and pass, a
reply that repeats the payload per rung, and a tokenizer pass per count. The
measured times are logged; the test asserts the structural facts (one
tokenizer pass, one payload in the reply) and that reuse costs less CPU.
"""

from __future__ import annotations

import json
import logging
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway import attempt_tokens
from exp.runtime.gateway.lifecycle import load_gateway_components
from exp.runtime.gateway.native_admission_reply import UPSTREAM_PAYLOAD_FROM
from exp.runtime.gateway.native_bridge import NativeControlPlane
from exp.runtime.gateway.tests.native_admission_equivalence_test import (
    admit_bytes,
    admit_inline,
    configure_pool,
    pool_environment,
    reference_admission,
)

_logger = logging.getLogger(__name__)

RUNGS = 17
"""Credentials on the measured route, all serving one Anthropic model."""

_SOURCE = (
    "def handler(event, context):\n"
    "    records = [r for r in event.get('Records', []) if r.get('eventName') == 'INSERT']\n"
    "    for record in records:\n"
    "        image = record['dynamodb']['NewImage']\n"
    "        log.info(json.dumps(image, indent=2, sort_keys=True))\n"
    "    return {'statusCode': 200, 'body': f'processed {len(records)} records'}\n"
)


def claude_code_body(tokens: int) -> str:
    """A Claude Code ``/v1/messages`` body of about ``tokens`` prompt tokens.

    Tools, a cached system prompt, adaptive thinking, and a tool-use history
    whose results are source files (about four characters per token).
    """
    messages: list[JsonObject] = [{"role": "user", "content": "Refactor the handler module."}]
    characters = 0
    turn = 0
    while characters < tokens * 4:
        call_id = f"toolu_{turn:020d}"
        result = _SOURCE * 30 + f"# file {turn}\n"
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Reading the next file."},
                    {
                        "type": "tool_use",
                        "id": call_id,
                        "name": "Read",
                        "input": {"path": f"src/module_{turn}.py"},
                    },
                ],
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": call_id, "content": result}],
            }
        )
        characters += len(result) + 200
        turn += 1
    messages.append({"role": "user", "content": "Now apply the change."})
    return json.dumps(
        {
            "model": "coding",
            "max_tokens": 32_000,
            "stream": True,
            "system": [
                {"type": "text", "text": "You are Claude Code. " * 400},
                {
                    "type": "text",
                    "text": "Environment details. " * 200,
                    "cache_control": {"type": "ephemeral"},
                },
            ],
            "tools": [
                {
                    "name": f"Tool{index}",
                    "description": "Run a command in the workspace. " * 20,
                    "input_schema": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                }
                for index in range(20)
            ],
            "messages": messages,
        }
    )


def _admission_cpu(control: NativeControlPlane, admit: Callable[[], str]) -> tuple[float, str]:
    """Return the CPU seconds of one admission plus its first reservation, and the reply."""
    started = time.thread_time()
    reply = admit()
    # The reply leads with its request id; parsing a 70 MB reference reply would dominate.
    request_id = json.loads(reply[: reply.index(",")] + "}")["request_id"]
    control.start_attempt(json.dumps({"request_id": request_id, "attempt_ordinal": 0}))
    elapsed = time.thread_time() - started
    control.abandon(json.dumps({"request_id": request_id}))
    return elapsed, reply


@pytest.mark.parametrize("tokens", [200_000, 1_000_000], ids=["200k", "1m"])
def test_admission_cpu_on_a_long_repeated_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tokens: int
) -> None:
    """One tokenizer pass, one payload copy, and less CPU than the reference."""
    raw_key = configure_pool(tmp_path, ("anthropic",) * RUNGS)
    control = NativeControlPlane(
        load_gateway_components(tmp_path, environment=pool_environment(RUNGS))
    )
    body = claude_code_body(tokens)
    with reference_admission(monkeypatch):
        _admission_cpu(control, lambda: admit_inline(control, raw_key, body, "messages"))
        reference = [
            (seconds, len(reply))
            for seconds, reply in (
                _admission_cpu(control, lambda: admit_inline(control, raw_key, body, "messages"))
                for _ in range(3)
            )
        ]
    passes: list[int] = []
    original = attempt_tokens.reservation_token_bound

    def counted(text: str) -> int:
        """Count real tokenizer passes."""
        passes.append(len(text))
        return original(text)

    monkeypatch.setattr(attempt_tokens, "reservation_token_bound", counted)
    reused = [
        _admission_cpu(control, lambda: admit_bytes(control, raw_key, body, "messages"))
        for _ in range(3)
    ]
    assert len(passes) == 3  # one tokenizer pass per request: start frame and reservation
    reply = json.loads(reused[0][1])
    route = cast("list[JsonObject]", reply["route"])
    assert len(route) == RUNGS
    assert sum(UPSTREAM_PAYLOAD_FROM in entry for entry in route) == RUNGS - 1
    reference_cpu = statistics.median(seconds for seconds, _size in reference)
    reused_cpu = statistics.median(seconds for seconds, _reply in reused)
    _logger.info(
        "admission CPU for a %d-token body on %d rungs: reference %.0f ms "
        "(reply %.1f MB), reused %.0f ms (reply %.1f MB)",
        tokens,
        RUNGS,
        reference_cpu * 1000,
        reference[0][1] / 1e6,
        reused_cpu * 1000,
        len(reused[0][1]) / 1e6,
    )
    assert reused_cpu < reference_cpu
