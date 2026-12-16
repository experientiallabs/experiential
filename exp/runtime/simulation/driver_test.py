"""Check isolated actor, simulator and verifier transcripts with a scripted gateway."""

import json
from pathlib import Path

import pytest

from exp.runtime.simulation import driver
from exp.runtime.simulation.driver import Episode, Gateway, Record


def _task() -> Record:
    """Define a private case whose answer cannot be inferred from its public request."""
    return {
        "actor_messages": [{"role": "user", "content": "Who moved?"}],
        "tools": [
            {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}
        ],
        "initial_state": {"tenant": "private-state"},
        "policy": {},
        "permissions": {},
        "goal": "Distinguish two callers",
        "system_prompt": "Private simulator",
        "simulator_model": "world",
        "simulator_revision": "pinned",
        "seed": 31,
        "max_turns": 3,
        "max_actions": 2,
        "reference": {"answer": "private-reference"},
        "rubric": {
            "checks": [
                {"check_id": "name", "role": "deciding"},
                {"check_id": "lookup", "role": "deciding"},
                {"check_id": "length", "role": "supporting"},
            ]
        },
        "final_prompt": "Return JSON verdicts.",
    }


def _message(content: str) -> Record:
    """Return one completed chat message."""
    return {"role": "assistant", "content": content}


def test_actor_and_private_simulation_are_isolated() -> None:
    """The grading call continues the actual simulation including the last tool response."""
    calls: list[str] = []
    original: list[Record] = []
    task = _task()

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """Confirm exact model choices, request histories and visibility."""
        name = str(body["model"])
        calls.append(name)
        messages = body["messages"]
        assert isinstance(messages, list)
        last = messages[-1]
        assert isinstance(last, dict)
        if name == "actor":
            assert "private-" not in str(body) and "rubric" not in str(body)
            assert revision is None and body["tools"] == task["tools"]
            if len(calls) == 1:
                assert messages == task["actor_messages"]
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
            assert last == {"role": "tool", "tool_call_id": "call1", "content": "Jordan"}
            return _message("Jordan moved")
        assert name == "world" and revision == "pinned"
        assert "private-state" in str(body) and "private-reference" in str(body)
        assert body["temperature"] == 0 and body["seed"] == 31
        event = json.loads(str(last["content"]))
        if event["operation"] == "action":
            assert event["action"]["function"]["name"] == "search"
            original.extend([m for m in messages if isinstance(m, dict)])
            return _message('{"observation":"Jordan"}')
        assert messages[:-2] == original
        assert messages[-2] == _message('{"observation":"Jordan"}')
        assert event == {
            "operation": "grade",
            "instructions": task["final_prompt"],
            "final_answer": "Jordan moved",
            "stop": "completed",
        }
        return _message('{"results":{"name":true,"lookup":false,"length":true}}')

    session = Episode(task, complete)
    assert session.run(actor="actor") == 0.5
    assert calls == ["actor", "world", "actor", "world"]
    with pytest.raises(ValueError, match="fresh attempt"):
        session.run(actor="actor")
    assert len(calls) == 4


@pytest.mark.parametrize(
    "raw",
    [
        '{"results":{"name":true,"lookup":false,"lookup":true,"length":true}}',
        '{"results":{"name":true}}',
        '{"results":{"name":1,"lookup":false,"length":true}}',
        "bad-json",
    ],
)
def test_malformed_grade_is_never_a_reward(raw: str) -> None:
    """Refuse incomplete, duplicate and non-boolean verdicts without a fallback judge."""

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """Return the malformed response as a completed gateway message."""
        return _message(raw)

    with pytest.raises(ValueError):
        Episode(_task(), complete).run(submission="attempt")


@pytest.mark.parametrize("missing", [True, False])
def test_scoped_trial_distinguishes_missing_grade_from_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    missing: bool,
) -> None:
    """A hosted calibration uses empty submission and a content-free verdict."""
    task = tmp_path / "task.json"
    task.write_text(json.dumps(_task()))
    monkeypatch.setattr(driver.sys, "argv", ["driver", str(task)])
    monkeypatch.setenv("EXPLABS_HARBOR_ROLE", "do_nothing")

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """Verify that no model plays the empty actor."""
        assert body["model"] == "world"
        assert '"final_answer":""' in str(body["messages"])
        return _message(
            json.dumps(
                {"results": {"name": None if missing else False, "lookup": False, "length": True}}
            )
        )

    monkeypatch.setattr(driver, "Gateway", lambda: complete)
    code = driver.main()
    result = capsys.readouterr()
    if missing:
        assert code == 125 and not result.out
    else:
        assert code == 0 and json.loads(result.out) == {"passed": False, "reward": 0.0}


def test_gateway_does_not_reuse_host_credentials_for_a_scoped_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Require a matched job key and refuse untrusted endpoints for a regular API key."""
    monkeypatch.setenv("EXPLABS_EVALUATION_GATEWAY_URL", "http://gateway:8000/v1")
    monkeypatch.setenv("EXPLABS_API_KEY", "host-key")
    monkeypatch.delenv("EXPERIENTIAL_EVALUATION_KEY", raising=False)
    with pytest.raises(ValueError, match="matching job"):
        Gateway()
    monkeypatch.delenv("EXPLABS_EVALUATION_GATEWAY_URL")
    monkeypatch.setenv("EXPLABS_BASE_URL", "http://remote.invalid/v1")
    with pytest.raises(ValueError, match="trusted"):
        Gateway()
