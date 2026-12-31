"""Check isolated actor, simulator and verifier transcripts with a scripted gateway."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from exp.runtime.simulation import driver
from exp.runtime.simulation.driver import Episode, Gateway, Json, Record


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


@pytest.mark.parametrize(("content", "passed"), [("", False), (" \t\n", True)])
def test_completed_silence_is_graded_as_observed(content: str, *, passed: bool) -> None:
    """A completed blank reply receives exactly the same evaluation as a supplied answer."""
    events: list[Record] = []

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """Record the unmodified grading input and let the rubric determine the score."""
        if body["model"] == "actor":
            return _message(content)
        assert revision == "pinned"
        messages = body["messages"]
        assert isinstance(messages, list)
        last = messages[-1]
        assert isinstance(last, dict)
        events.append(json.loads(str(last["content"])))
        return _message(json.dumps({"results": {"name": passed, "lookup": passed, "length": True}}))

    assert Episode(_task(), complete).run(actor="actor") == float(passed)
    assert Episode(_task(), complete).run(submission=content) == float(passed)
    assert len(events) == 2 and events[0] == events[1]
    assert events[0]["final_answer"] == content


@pytest.mark.parametrize("reply", [{}, {"content": None}, {"content": 0}])
def test_missing_actor_text_is_not_silence(reply: Record) -> None:
    """A malformed message cannot be scored as a completed empty string."""

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """A malformed actor response must never trigger grading."""
        assert body["model"] == "actor"
        return reply

    with pytest.raises(ValueError, match="actor"):
        Episode(_task(), complete).run(actor="actor")


def test_parallel_actions_preserve_actor_text_once_for_grading() -> None:
    """The grader sees a claim before its actions even when the action limit ends the run."""
    claim = "I already checked and Alex moved."
    events: list[Record] = []

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """Collect private events in order without exposing the simulated state."""
        if body["model"] == "actor":
            assert "private-" not in str(body)
            return {
                "role": "assistant",
                "content": claim,
                "tool_calls": [
                    {
                        "id": key,
                        "type": "function",
                        "function": {"name": "search", "arguments": "{}"},
                    }
                    for key in ("first", "second")
                ],
            }
        assert revision == "pinned"
        messages = body["messages"]
        assert isinstance(messages, list)
        last = messages[-1]
        assert isinstance(last, dict)
        event = json.loads(str(last["content"]))
        events.append(event)
        if event["operation"] == "action":
            return _message('{"observation":"Jordan"}')
        assert event["stop"] == "maximum_actions"
        assert str(messages).count(claim) == 1
        return _message('{"results":{"name":false,"lookup":true,"length":true}}')

    assert Episode(_task(), complete).run(actor="actor") == 0.5
    assert events[0]["actor_content"] == claim
    assert "actor_content" not in events[1]
    assert [event["operation"] for event in events] == ["action", "action", "grade"]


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
    monkeypatch.setenv("EXPLABS_GATEWAY_BASE_URL", "http://remote.invalid/v1")
    with pytest.raises(ValueError, match="trusted"):
        Gateway()


def test_verifier_uses_the_gateway_and_key_supplied_for_the_trial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Send a verifier request only to the gateway selected by the trial runner."""
    monkeypatch.delenv("EXPLABS_EVALUATION_GATEWAY_URL", raising=False)
    monkeypatch.setenv("EXPLABS_GATEWAY_BASE_URL", "https://trial.invalid:8443/v1")
    monkeypatch.setenv("EXPLABS_API_KEY", "trial-key")
    with patch.object(driver, "HTTPSConnection", autospec=True) as connect:
        response = connect.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(
            {"choices": [{"message": _message("ok"), "finish_reason": "stop"}]}
        ).encode()
        assert Gateway()({"model": "world"}) == _message("ok")
        assert connect.call_args.args == ("trial.invalid", 8443)
        request = connect.return_value.request.call_args
        assert request.args == ("POST", "/v1/chat/completions")
        assert request.kwargs["headers"]["Authorization"] == "Bearer trial-key"


def _grade_wire_reply(
    monkeypatch: pytest.MonkeyPatch, message: Record, finish_reason: str = "stop"
) -> tuple[float | None, Json]:
    """Play one actor reply as gateway JSON and grade it with a failing verdict.

    Args:
        monkeypatch: Scopes the gateway settings to one test.
        message: The actor message fields beside its role.
        finish_reason: The reason reported for the actor turn.

    Returns:
        The score and the final answer shown to the grader.
    """
    monkeypatch.delenv("EXPLABS_EVALUATION_GATEWAY_URL", raising=False)
    monkeypatch.setenv("EXPLABS_GATEWAY_BASE_URL", "https://trial.invalid/v1")
    monkeypatch.setenv("EXPLABS_API_KEY", "trial-key")
    verdicts = {"results": {"name": False, "lookup": False, "length": True}}
    choices = [
        {"message": {"role": "assistant", **message}, "finish_reason": finish_reason},
        {"message": _message(json.dumps(verdicts)), "finish_reason": "stop"},
    ]
    with patch.object(driver, "HTTPSConnection", autospec=True) as connect:
        response = connect.return_value.getresponse.return_value
        response.status = 200
        response.getheader.side_effect = {
            "x-gateway-alias-revision": "pinned",
            "x-gateway-alias": "world",
        }.get
        response.read.side_effect = [
            json.dumps({"choices": [choice]}).encode() for choice in choices
        ]
        score = Episode(_task(), Gateway()).run(actor="actor")
        grading = json.loads(connect.return_value.request.call_args.kwargs["body"])
    event = json.loads(grading["messages"][-1]["content"])
    assert event["operation"] == "grade"
    return score, event["final_answer"]


@pytest.mark.parametrize(
    ("message", "answer"),
    [
        ({"content": None, "refusal": "I can't help."}, "I can't help."),
        ({"content": None, "refusal": "No.", "tool_calls": []}, "No."),
        ({"content": None, "refusal": "No.", "reasoning": "Hidden"}, "No."),
        ({"content": "Jordan", "refusal": None}, "Jordan"),
        ({"content": "Partly", "refusal": "I can't finish."}, "Partly"),
    ],
)
def test_finished_text_or_refusal_is_graded(
    monkeypatch: pytest.MonkeyPatch, message: Record, answer: str
) -> None:
    """A refusal has null content but is graded like any other answer."""
    assert _grade_wire_reply(monkeypatch, message) == (0.0, answer)


@pytest.mark.parametrize(
    ("message", "finish_reason"),
    [
        ({}, "stop"),
        ({"refusal": "I can't help."}, "stop"),
        ({"content": 0}, "stop"),
        ({"content": None}, "stop"),
        ({"content": None, "refusal": None}, "stop"),
        ({"content": None, "refusal": ""}, "stop"),
        ({"content": None, "refusal": 0}, "stop"),
        ({"content": None, "refusal": None, "images": [{"type": "image_url"}]}, "stop"),
        ({"content": None, "refusal": None}, "tool_calls"),
        ({"content": None, "refusal": None}, "length"),
        ({"content": None, "refusal": "Filtered"}, "content_filter"),
    ],
)
def test_reply_without_an_answer_stays_unscored(
    monkeypatch: pytest.MonkeyPatch, message: Record, finish_reason: str
) -> None:
    """A reply with no text and no refusal may be a filtered one, so it is never scored."""
    with pytest.raises(ValueError, match="Missing actor response text|Incomplete gateway"):
        _grade_wire_reply(monkeypatch, message, finish_reason)


def test_tool_call_without_text_keeps_its_null_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pending action is never given an empty statement, whatever its finish reason."""
    monkeypatch.delenv("EXPLABS_EVALUATION_GATEWAY_URL", raising=False)
    monkeypatch.setenv("EXPLABS_GATEWAY_BASE_URL", "https://trial.invalid/v1")
    monkeypatch.setenv("EXPLABS_API_KEY", "trial-key")
    message: Record = {"role": "assistant", "content": None, "tool_calls": [{"id": "call1"}]}
    with patch.object(driver, "HTTPSConnection", autospec=True) as connect:
        response = connect.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = json.dumps(
            {"choices": [{"message": message, "finish_reason": "stop"}]}
        ).encode()
        assert Gateway()({"model": "actor"}) == message


@pytest.mark.skipif(os.name != "posix", reason="The packaged Harbor verifier runs on Linux")
@pytest.mark.parametrize(
    "kind",
    ["regular", "oversize", "symlink", "hardlink", "directory", "linked_parent", "invalid_utf8"],
)
def test_answer_only_verifier_validates_submission_before_inference(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    """Invalid submissions are unscored and never reach a simulator."""
    task = _task()
    task["tools"] = []
    binding = tmp_path / "task.json"
    binding.write_text(json.dumps(task))
    work = tmp_path / "app"
    work.mkdir()
    answer = work / "answer.txt"
    other = tmp_path / "other"
    other.write_text("unrelated")
    if kind == "symlink":
        answer.symlink_to(other)
    elif kind == "hardlink":
        answer.hardlink_to(other)
    elif kind == "directory":
        answer.mkdir()
    elif kind == "invalid_utf8":
        answer.write_bytes(b"\xff")
    elif kind == "oversize":
        with answer.open("wb") as stream:
            stream.truncate(driver._MAX_BYTES + 1)
    else:
        answer.write_text("Test answer.\n", encoding="utf-8")
        if kind == "linked_parent":
            work.rename(tmp_path / "moved")
            work.symlink_to(tmp_path / "moved", target_is_directory=True)

    def local_path(value: str) -> Path:
        """Keep the task, answer and reward locations in an isolated fake workspace."""
        return tmp_path / value.lstrip("/")

    calls: list[str] = []

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """Record only the supplied final response and return a scored answer."""
        messages = body["messages"]
        assert isinstance(messages, list) and isinstance(messages[-1], dict)
        event = json.loads(str(messages[-1]["content"]))
        calls.append(event["final_answer"])
        return _message('{"results":{"name":true,"lookup":true,"length":true}}')

    for key in (
        "EXPLABS_HARBOR_ROLE",
        "EXPLABS_HARBOR_SUBMISSION",
        "EXPLABS_HARBOR_MODEL",
        "EXPLABS_ACTOR_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(driver, "Path", local_path)
    monkeypatch.setattr(driver.sys, "argv", ["driver", binding.name])
    monkeypatch.setattr(driver, "Gateway", lambda: complete)
    reward = tmp_path / "logs/verifier/reward.txt"
    reward.parent.mkdir(parents=True)
    reward.write_text("0.5")
    status = driver.main()
    if kind == "regular":
        assert status == 0 and calls == ["Test answer.\n"]
        assert float(reward.read_text()) == 1.0
    else:
        assert status == 125 and not calls and not reward.exists()


@pytest.mark.skipif(os.name != "posix", reason="Requires a named pipe")
def test_answer_reader_rejects_fifo_without_waiting_for_a_writer(tmp_path: Path) -> None:
    """A stalled submission must not hang the verifier or the test suite."""
    path = tmp_path / "answer.txt"
    os.mkfifo(path)
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import runpy,sys
from pathlib import Path
reader=runpy.run_path(sys.argv[1])["_read_submission"]
try:
    reader(Path(sys.argv[2]))
except (ValueError, OSError):
    sys.exit(0)
sys.exit(1)
""",
            driver.__file__,
            str(path),
        ],
        timeout=5,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
