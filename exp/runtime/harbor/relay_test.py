"""Exercise trial-local gateway admission through actual HTTP over loopback."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.project import ProjectStore
from exp.runtime.harbor.contracts import Trial, TrialResult
from exp.runtime.harbor.relay import TrialRelay, serve_trial
from exp.runtime.harbor.runner import _attach
from exp.runtime.harbor.tasks import TaskIdentity
from exp.runtime.models.gateway import GatewayModel, GatewaySession, GatewaySettings
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.scripted import ScriptedJsonTransport


@contextmanager
def _relay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wire: ScriptedJsonTransport, max_turns: int
) -> Iterator[TrialRelay]:
    """Run a trial against scripted chat completions."""
    settings = GatewaySettings(
        key_env="FAKE_KEY",
        models={
            "actor": GatewayModel(
                identity="rev",
                kind="chat",
                context_tokens=65536,
                max_output_tokens=100,
                input_usd_per_million=1,
                output_usd_per_million=2,
            )
        },
    )
    monkeypatch.setenv("FAKE_KEY", "private")
    trial = Trial(
        attempt_id="a" * 64,
        task=TaskIdentity(slug="task", task_id="x", revision="c" * 64, package_sha256="d" * 64),
        model="actor",
        repeat=0,
        agent="terminus-2",
        max_turns=max_turns,
        timeout_seconds=60,
        maximum_cost_usd=1,
        gateway_revision=settings.fingerprint,
    )
    with GatewaySession(
        settings,
        ledger=tmp_path / "budget",
        max_usd=1,
        artifacts=ProjectStore(tmp_path, "a").artifacts,
        transport=wire,
    ) as session:
        yield TrialRelay(trial, session, settings)


def _reply(message: JsonObject, reason: str) -> JsonHttpResponse:
    """Return one chat completion with measured usage."""
    return JsonHttpResponse(
        200,
        {
            "model": "actor",
            "choices": [{"message": message, "finish_reason": reason}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 10},
        },
    )


def test_relay_issues_exactly_one_actor_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce both the scoped token and the frozen call ceiling."""
    wire = ScriptedJsonTransport([_reply({"role": "assistant", "content": "done"}, "stop")])
    with _relay(tmp_path, monkeypatch, wire, max_turns=1) as relay:
        with (
            pytest.raises(ValueError, match="scope"),
            serve_trial(relay) as base,
            httpx.Client(trust_env=False) as client,
        ):
            url = base + "/chat/completions"
            payload = {"model": "actor", "messages": [{"role": "user", "content": "test"}]}
            assert client.post(url, json=payload).status_code == 403
            client.headers["Authorization"] = f"Bearer {relay.token}"
            assert client.post(url, json=payload).status_code == 200
            assert relay.messages[-1]["content"] == "done"
            result = _attach(TrialResult(status="scored", reward=0.5), relay, 1.0)
            assert result.final_answer == "done" and result.stop_reason == "stop"
            assert client.post(url, json=payload).status_code == 502
        assert len(wire.requests) == 1
        assert "private" not in str(relay.messages)
        assert relay.inputs == 5 and relay.outputs == 10


@pytest.mark.parametrize("refusal", [None, "declined"])
def test_replayed_tool_turn_omits_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusal: str | None
) -> None:
    """Retain the transcript only when the driver dropped a null refusal."""
    ask: JsonObject = {"role": "user", "content": "Who?"}
    call: JsonObject = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        ],
    }
    tool: JsonObject = {"role": "tool", "tool_call_id": "c1", "content": "Jordan"}
    answer: JsonObject = {"role": "assistant", "content": "It is Jordan."}
    wire = ScriptedJsonTransport(
        [_reply({**call, "refusal": refusal}, "tool_calls"), _reply(answer, "stop")]
    )
    with _relay(tmp_path, monkeypatch, wire, max_turns=2) as relay:
        relay.complete({"model": "actor", "messages": [ask]})
        relay.complete({"model": "actor", "messages": [ask, call, tool]})
        result = _attach(TrialResult(status="scored", reward=1), relay, 1.0)

    if refusal is None:
        assert result.messages == (ask, call, tool, answer)
        assert result.final_answer == "It is Jordan."
    else:
        assert result.unavailable == ("messages", "tools", "answer")
        assert not result.messages and result.final_answer is None
