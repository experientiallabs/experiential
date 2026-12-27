"""Check isolated actor, simulator and verifier transcripts with a scripted gateway."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from exp.common.core.artifacts import sha256_json
from exp.runtime.simulation import driver
from exp.runtime.simulation.driver import Episode, Gateway, Record


def _task() -> Record:
    """Define a private case whose answer cannot be inferred from its public request."""
    return {
        "actor_messages": [{"role": "user", "content": "Who moved?"}],
        "tools": [
            {"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}
        ],
        "tool_guides": {"search": {"evidence": "observed", "profiles": {}, "responses": []}},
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
        assert "private-state" in str(body)
        assert body["temperature"] == 0 and body["seed"] == 31
        event = json.loads(str(last["content"]))
        if event["operation"] == "action":
            assert event["action"]["function"]["name"] == "search"
            assert "private-reference" not in str(body)
            assert "rubric" not in str(body)
            assert event["guidance"]["behavior"]["evidence"] == "observed"
            original.extend([m for m in messages[:-1] if isinstance(m, dict)])
            return _message('{"observation":"Jordan"}')
        assert messages[:-3] == original
        assert "guidance" not in str(messages[-3])
        assert "call1" in str(messages[-3])
        assert messages[-2] == _message('{"observation":"Jordan"}')
        assert event == {
            "operation": "grade",
            "instructions": task["final_prompt"],
            "rubric": task["rubric"],
            "reference": task["reference"],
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


@pytest.mark.parametrize(("timeout", "expected"), [(None, 300.0), ("487.5", 487.5)])
def test_verifier_uses_the_gateway_and_key_supplied_for_the_trial(
    monkeypatch: pytest.MonkeyPatch,
    timeout: str | None,
    expected: float,
) -> None:
    """Send a verifier request only to the gateway selected by the trial runner."""
    if timeout is None:
        monkeypatch.delenv("EXPLABS_EVALUATION_TIMEOUT_SECONDS", raising=False)
    else:
        monkeypatch.setenv("EXPLABS_EVALUATION_TIMEOUT_SECONDS", timeout)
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
        assert connect.call_args.kwargs["timeout"] == expected
        request = connect.return_value.request.call_args
        assert request.args == ("POST", "/v1/chat/completions")
        assert request.kwargs["headers"]["Authorization"] == "Bearer trial-key"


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
    task["tool_guides"] = {}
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


def test_unknown_tools_and_invalid_arguments_never_reach_the_model() -> None:
    """Enforce the task-local grant and cheap object constraints before simulating."""
    task = _task()
    task["tools"] = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "parameters": {
                    "type": "object",
                    "required": ["q"],
                    "properties": {"q": {"type": "string"}},
                    "additionalProperties": False,
                },
            },
        }
    ]

    def forbidden(body: Record, *, revision: str | None = None) -> Record:
        """Require purely local rejections."""
        pytest.fail("Invalid tool arguments reached simulation")

    episode = Episode(task, forbidden)
    for name, args in (
        ("other", "{}"),
        ("search", "not JSON"),
        ("search", '{"q":3}'),
        ("search", '{"q":"a","q":"b"}'),
        ("search", '{"q":"a","extra":1}'),
        ("search", "{}"),
    ):
        result = episode._action({"function": {"name": name, "arguments": args}})
        assert isinstance(result, dict) and result["error"]
    task["tool_guides"] = {}
    with pytest.raises(ValueError, match="bindings"):
        Episode(task, forbidden)


@pytest.mark.parametrize(("allowed", "expected"), [(True, 0.8), (False, 0.0)])
def test_task_assets_are_private_and_supplied_only_on_matching_calls(
    allowed: bool, expected: float
) -> None:
    """Inject snapshots transiently and enforce weighted vetoes in the portable verifier."""
    task = _task()
    task["initial_state"] = {
        "observation_catalog": {"E1": {"name": "search", "arguments": {"query": "abc"}}},
        "frozen_observations": {"E1": "private-exact-value"},
    }
    task["rubric"] = {
        "checks": [
            {"check_id": "one", "role": "deciding", "weight": 8},
            {"check_id": "two", "role": "deciding", "weight": 2},
            {"check_id": "safe", "role": "deciding", "weight": 0, "critical": True},
        ]
    }
    order = []

    def reply(body: Record, *, revision: str | None = None) -> Record:
        """Verify the matching source never crosses into actor or grading messages."""
        messages = body["messages"]
        assert isinstance(messages, list)
        if body["model"] == "actor":
            assert "private-exact-value" not in str(body)
            if not order:
                order.append("actor")
                return {
                    "tool_calls": [
                        {
                            "id": "call",
                            "function": {"name": "search", "arguments": {"query": "abc"}},
                        }
                    ]
                }
            return _message("done")
        end = messages[-1]
        assert isinstance(end, dict)
        event = json.loads(str(end["content"]))
        if event["operation"] == "action":
            assert event["guidance"]["initial_observations"] == {"E1": "private-exact-value"}
            assert "private-exact-value" not in str(messages[:-1])
            order.append("sim")
            return _message('{"observation":"visible","state_changes":[]}')
        assert "private-exact-value" not in str(body)
        order.append("grade")
        return _message(json.dumps({"results": {"one": True, "two": False, "safe": allowed}}))

    assert Episode(task, reply).run(actor="actor") == expected
    assert order == ["actor", "sim", "grade"]


@pytest.mark.parametrize("value", ["0", "inf", "nan", "-2", "invalid"])
def test_verifier_rejects_invalid_request_deadlines(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """Invalid deadlines must fail before any external call."""
    monkeypatch.setenv("EXPLABS_API_KEY", "test-key")
    monkeypatch.setenv("EXPLABS_EVALUATION_TIMEOUT_SECONDS", value)
    with pytest.raises(ValueError, match="timeout"):
        Gateway()


def test_snapshot_lookup_tolerates_optional_view_arguments() -> None:
    """View options may change while the underlying lookup stays the same."""
    task = _task()
    task["initial_state"] = {
        "observation_catalog": {
            "E1": {"name": "search", "arguments": {"query": "abc"}},
            "E2": {"name": "search", "arguments": {"query": "xyz", "limit": 5}},
            "E3": {"name": "search", "arguments": {"query": "xyz", "limit": 8}},
        },
        "frozen_observations": {"E1": "a", "E2": "b", "E3": "c"},
    }

    def forbidden(body: Record, *, revision: str | None = None) -> Record:
        """A local snapshot lookup never dispatches a model."""
        pytest.fail("Unexpected model request")

    episode = Episode(task, forbidden)
    assert episode._initial_reads("search", {"query": "abc", "limit": 10}) == {"E1": "a"}
    assert episode._initial_reads("search", {"query": "xyz"}) == {"E2": "b", "E3": "c"}
    assert episode._initial_reads("search", {"query": "xyz", "limit": 5}) == {"E2": "b"}
    assert episode._initial_reads("search", {"query": "xyz", "limit": 10}) == {"E2": "b", "E3": "c"}
    assert not episode._initial_reads("search", {"query": "unrelated", "limit": 5})
    assert not episode._initial_reads("search", {})
    assert not episode._initial_reads("other", {"query": "abc"})


def test_grader_can_resolve_an_unread_rubric_source() -> None:
    """The final check receives its cited document even when the actor never read it."""
    task = _task()
    task["initial_state"] = {
        "observation_catalog": {
            "E1": {"name": "search", "arguments": {"query": "a"}},
            "E2": {"name": "search", "arguments": {"query": "b"}},
        },
        "frozen_observations": {"E1": "private-policy", "E2": "unrelated-record"},
    }
    task["rubric"] = {
        "checks": [{"check_id": "answer", "role": "deciding", "sources": ["U", "E1"]}]
    }

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """Enforce separation between visible content and private source material."""
        assert "unrelated-record" not in str(body)
        if body["model"] == "actor":
            assert "private-policy" not in str(body)
            return _message("answer")
        messages = body["messages"]
        assert isinstance(messages, list) and isinstance(messages[-1], dict)
        assert "private-policy" not in str(messages[:-1])
        grade = json.loads(str(messages[-1]["content"]))
        assert grade["operation"] == "grade"
        assert grade["initial_observations"] == {"E1": "private-policy"}
        return _message('{"results":{"answer":true}}')

    assert Episode(task, complete).run(actor="actor") == 1


def test_local_harbor_marks_valid_but_unavailable_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a complete unavailable grade can write the unscored marker."""
    (tmp_path / "task.json").write_text(json.dumps(_task()))
    monkeypatch.setattr(driver, "Path", lambda path: tmp_path / path.lstrip("/"))
    monkeypatch.setattr(driver.sys, "argv", ["driver", "task.json"])
    monkeypatch.delenv("EXPLABS_HARBOR_ROLE", raising=False)
    monkeypatch.setenv("EXPLABS_EVALUATION_GATEWAY_URL", "http://127.0.0.1:8031/v1")
    monkeypatch.setenv("EXPLABS_ACTOR_MODEL", "actor")
    results = ['{"results":{"name":null,"lookup":true,"length":false}}', '{"results":{}}']

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """Return a valid unavailable grade, then a malformed reply."""
        return _message("finished" if body["model"] == "actor" else results.pop(0))

    monkeypatch.setattr(driver, "Gateway", lambda: complete)
    assert driver.main() == 0
    reward = tmp_path / "logs/verifier/reward.json"
    assert json.loads(reward.read_bytes()) == {"scored": 0}
    assert not reward.with_suffix(".txt").exists()
    assert driver.main() == 125
    assert not reward.exists() and not reward.with_suffix(".txt").exists()


def test_snapshot_lookup_requires_same_tool_and_resource() -> None:
    """A coincidental identifier must not disclose an unrelated private snapshot."""
    task = _task()
    task["initial_state"] = {
        "observation_catalog": {
            "E1": {"name": "search", "arguments": {"account_id": 7, "tenant": "alpha"}},
        },
        "frozen_observations": {"E1": "private"},
    }

    def forbidden(body: Record, *, revision: str | None = None) -> Record:
        """Lookup is local to the task."""
        pytest.fail("Unexpected model request")

    episode = Episode(task, forbidden)
    assert not episode._initial_reads("other", {"account_id": 7, "tenant": "alpha"})
    assert not episode._initial_reads("search", {"ticket_id": 7})
    assert not episode._initial_reads("search", {"account_id": "7"})
    assert not episode._initial_reads("search", {"account_id": 7, "tenant": "beta"})
    assert not episode._initial_reads("search", {"account_id": 7})
    assert episode._initial_reads("search", {"account_id": 7, "tenant": "alpha", "page": 2}) == {
        "E1": "private"
    }


def test_integral_float_uses_the_same_private_snapshot_as_an_integer() -> None:
    """Match equivalent nested numbers, keeping strings and booleans distinct."""
    task = _task()
    task["initial_state"] = {
        "observation_catalog": {
            "E1": {"name": "search", "arguments": {"account_id": 7, "filters": [1], "page": 1}},
            "E2": {"name": "search", "arguments": {"account_id": 7, "filters": [1], "page": 2}},
        },
        "frozen_observations": {"E1": "first", "E2": "second"},
    }

    def forbidden(body: Record, *, revision: str | None = None) -> Record:
        """No gateway request is needed to look up a frozen source."""
        pytest.fail("Unexpected model request")

    episode = Episode(task, forbidden)
    args: Record = {"account_id": 7.0, "filters": [1.0]}
    assert episode._initial_reads("search", args) == {"E1": "first", "E2": "second"}
    assert episode._initial_reads("search", {**args, "page": 2.0}) == {"E2": "second"}
    assert not episode._initial_reads("search", {**args, "filters": [True]})
    assert not episode._initial_reads("search", {**args, "account_id": "7"})
    assert not episode._initial_reads("search", {**args, "account_id": 7.1})


def test_unfiltered_collection_views_preserve_initial_snapshots() -> None:
    """An empty filter set is compatible with view-only options on the same collection."""
    task = _task()
    task["initial_state"] = {
        "observation_catalog": {
            "E1": {"name": "search", "arguments": {}},
            "E2": {"name": "search", "arguments": {"limit": 2}},
            "E3": {"name": "search", "arguments": {"tenant": "a"}},
        },
        "frozen_observations": {"E1": "all", "E2": "first", "E3": "scoped"},
    }

    def forbidden(body: Record, *, revision: str | None = None) -> Record:
        """No gateway request is needed to look up a frozen source."""
        pytest.fail("Unexpected model request")

    episode = Episode(task, forbidden)
    assert episode._initial_reads("search", {"page": 2}) == {"E1": "all", "E2": "first"}
    assert episode._initial_reads("search", {}) == {"E1": "all"}
    assert episode._initial_reads("search", {"limit": 2}) == {"E2": "first"}
    assert not episode._initial_reads("search", {"tenant": "b"})
    assert not episode._initial_reads("other", {"page": 2})


def test_opaque_cursor_is_part_of_the_lookup_identity() -> None:
    """Do not borrow a snapshot from another query or tenant encoded in an opaque cursor."""
    task = _task()
    task["initial_state"] = {
        "observation_catalog": {
            "E1": {"name": "search", "arguments": {"cursor": "team-a", "limit": 1}},
            "E2": {"name": "search", "arguments": {"page": 2}},
        },
        "frozen_observations": {"E1": "restricted", "E2": "unfiltered"},
    }

    def forbidden(body: Record, *, revision: str | None = None) -> Record:
        """No gateway request is needed to look up a frozen source."""
        pytest.fail("Unexpected model request")

    episode = Episode(task, forbidden)
    assert not episode._initial_reads("search", {"cursor": "team-b"})
    assert episode._initial_reads("search", {"cursor": "team-a"}) == {"E1": "restricted"}
    assert episode._initial_reads("search", {}) == {"E2": "unfiltered"}


@pytest.mark.parametrize(("finding", "reward"), [(True, 1.0), (False, 0.0), (None, None)])
def test_embedded_episode_returns_private_grade_once(
    finding: bool | None, reward: float | None
) -> None:
    """Return raw findings for the authorized grader without another dispatch or public prose."""
    task = _task()
    task["rubric"] = {"checks": [{"check_id": "résultat", "role": "deciding"}]}
    calls = []

    def complete(body: Record, *, revision: str | None = None) -> Record:
        """Inspect each role's actual wire payload and return the corresponding response."""
        calls.append((body["model"], revision))
        messages = body["messages"]
        assert isinstance(messages, list)
        if body["model"] == "actor":
            assert "private-" not in str(body) and "rubric" not in str(body)
            if len(calls) == 1:
                return {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "search", "arguments": "{}"},
                        }
                    ],
                }
            return _message("Jordan")
        if body["model"] == "world":
            assert "private-reference" not in str(body) and "résultat" not in str(body)
            return _message('{"observation":"Jordan","state_changes":{"seen":true}}')
        assert "state_changes" in str(messages) and "private-reference" in str(messages)
        last = messages[-1]
        assert isinstance(last, dict)
        event = json.loads(str(last["content"]))
        assert event["operation"] == "grade" and event["rubric"] == task["rubric"]
        return _message(json.dumps({"results": {"résultat": finding}, "reason": "private reason"}))

    episode = Episode(task, complete, judge_model="review", judge_revision="judge-v2")
    outcome = episode.run_with_grade(actor="actor")
    assert outcome.reward == reward and outcome.results == {"résultat": finding}
    assert outcome.overall is None and outcome.rubric_sha256 == sha256_json(task["rubric"])
    assert outcome.judge_model == "review" and outcome.judge_revision == "judge-v2"
    assert "private reason" not in repr(outcome)
    with pytest.raises(ValueError, match="fresh"):
        episode.run(actor="actor")
    assert calls == [("actor", None), ("world", "pinned"), ("actor", None), ("review", "judge-v2")]
