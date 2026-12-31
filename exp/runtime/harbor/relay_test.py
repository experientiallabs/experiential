"""Exercise trial-local gateway admission through actual HTTP over loopback."""

import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from unittest.mock import Mock, patch

import httpx
import pytest

from exp.common.core.artifacts import sha256_json
from exp.common.project import ProjectStore
from exp.runtime.harbor import relay as relay_module
from exp.runtime.harbor import runner
from exp.runtime.harbor.contracts import Trial, TrialResult
from exp.runtime.harbor.relay import TrialRelay, serve_trial
from exp.runtime.harbor.runner import HarborExecutor, _attach
from exp.runtime.harbor.tasks import TaskIdentity, TaskSnapshot
from exp.runtime.models.gateway import GatewayModel, GatewaySession, GatewaySettings
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.scripted import ScriptedJsonTransport


def test_relay_issues_exactly_one_actor_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce both the scoped token and the frozen call ceiling."""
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
    wire = ScriptedJsonTransport(
        [
            JsonHttpResponse(
                200,
                {
                    "model": "actor",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "done"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 10},
                },
            )
        ]
    )
    trial = Trial(
        attempt_id="a" * 64,
        task=TaskIdentity(slug="task", task_id="x", revision="c" * 64, package_sha256="d" * 64),
        model="actor",
        repeat=0,
        agent="terminus-2",
        max_turns=1,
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
        relay = TrialRelay(trial, session, settings)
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


def _portable_relay() -> tuple[TrialRelay, Mock]:
    """Provide a scoped portable trial and its controlled upstream session."""
    model = GatewayModel(
        identity="pinned",
        kind="chat",
        context_tokens=65536,
        max_output_tokens=8192,
        input_usd_per_million=1,
        output_usd_per_million=1,
    )
    settings = GatewaySettings(models={"actor": model, "sim": model})
    trial = Trial(
        attempt_id="a" * 64,
        task=TaskIdentity(
            slug="test",
            task_id="x",
            revision="b" * 64,
            package_sha256="c" * 64,
            simulator="sim",
            actions=4,
            turns=3,
        ),
        model="actor",
        repeat=0,
        agent="portable",
        max_turns=3,
        timeout_seconds=60,
        maximum_cost_usd=1,
        gateway_revision=settings.fingerprint,
        simulator_revision="pinned",
    )
    session = Mock(spec=GatewaySession, fingerprint=settings.fingerprint, last_charge_usd=0.0)
    return TrialRelay(trial, session, settings), session


def test_supporting_checks_request_an_overall_verdict() -> None:
    """A diagnostic rubric needs a separate overall judgment, even when a check is unknown."""
    relay, session = _portable_relay()
    checks = [{"check_id": "one", "role": "supporting"}, {"check_id": "two", "role": "supporting"}]
    event = {"operation": "grade", "rubric": {"checks": checks}}
    raw = '{"results":{"one":null,"two":false},"overall":true,"reason":"private"}'
    session.complete_chat.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"content": raw}}]
    }
    relay.complete(
        {
            "model": "sim",
            "messages": [{"role": "user", "content": json.dumps(event)}],
            "response_format": {"type": "json_object"},
        }
    )
    schema = session.complete_chat.call_args.args[1]["response_format"]["json_schema"]["schema"]
    assert "overall" in schema["required"]
    assert schema["properties"]["results"]["required"] == ["one", "two"]
    assert relay.grade and relay.grade.overall is True
    assert relay.grade.results == {"one": None, "two": False}


def test_portable_history_matches_tool_turns_without_provider_metadata() -> None:
    """Preserve the visible actor exchange even when completions include private metadata."""
    relay, session = _portable_relay()
    messages = [{"role": "user", "content": "Look up the order"}]
    call = {"role": "assistant", "tool_calls": [{"id": "first"}]}
    session.complete_chat.return_value = {
        "choices": [
            {
                "message": {**call, "reasoning": "hidden", "refusal": None},
                "finish_reason": "tool_calls",
            }
        ]
    }
    relay.complete({"model": "actor", "messages": messages})
    visible = [
        *messages,
        {**call, "content": None},
        {"role": "tool", "tool_call_id": "first", "content": "ready"},
    ]
    session.complete_chat.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "Ready", "reasoning": "private"},
                "finish_reason": "stop",
            }
        ]
    }
    relay.complete({"model": "actor", "messages": visible})
    result = _attach(TrialResult(status="scored", reward=1), relay, 1.0)
    assert not relay.partial and result.final_answer == "Ready"
    assert list(result.messages) == [*visible, {"role": "assistant", "content": "Ready"}]
    relay.complete({"model": "actor", "messages": messages})
    assert relay.partial


@pytest.mark.parametrize(
    "reply",
    [
        '{"results":{"one":1}}',
        '{"results":{"one":true,"one":false}}',
        '{"results":{"one":"true"}}',
        '{"results":{"one":{"result":true,"reason":"nested"}}}',
        '{"results":{"one":true},"overall":1}',
        '{"observation":"unrelated"}',
    ],
)
def test_relay_rejects_malformed_grade_and_ignores_nonterminal_messages(reply: str) -> None:
    """Extract only final typed findings, with an explicit terminal operation."""
    relay, session = _portable_relay()

    def send(operation: str, content: str) -> None:
        """Perform a single simulated completion through the real scoped relay."""
        session.complete_chat.return_value = {
            "choices": [
                {"finish_reason": "stop", "message": {"role": "assistant", "content": content}}
            ]
        }
        command = {
            "operation": operation,
            "rubric": {"checks": [{"check_id": "one"}]},
            "reference": "private",
        }
        relay.complete(
            {
                "model": "sim",
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": json.dumps(command)}],
            }
        )

    valid = '{"results":{"one":true},"reason":"sensitive guidance"}'
    send("action", valid)
    assert session.complete_chat.call_args.args[1]["response_format"] == {"type": "json_object"}
    assert relay.grade is None and not relay.messages
    send("grade", reply)
    assert relay.error_code == "grader_invalid_response"
    requested = session.complete_chat.call_args.args[1]["response_format"]
    assert requested["type"] == "json_schema" and requested["json_schema"]["strict"]
    schema = requested["json_schema"]["schema"]
    assert set(schema["required"]) == {"results", "reason"}
    results = schema["properties"]["results"]
    assert results["additionalProperties"] is False and results["required"] == ["one"]
    assert results["properties"]["one"]["type"] == ["boolean", "null"]
    assert relay.grade is None and not relay.messages
    with pytest.raises(ValueError, match="already graded"):
        send("grade", valid)
    assert session.complete_chat.call_count == 2
    relay, session = _portable_relay()
    send("grade", valid)
    result = _attach(TrialResult(status="scored", reward=1), relay, 1.0)
    assert result.grade and result.grade.results == {"one": True}
    assert not result.messages and not result.final_answer
    assert "sensitive" not in result.model_dump_json() and "private" not in result.model_dump_json()
    with pytest.raises(ValueError, match="already graded"):
        relay.complete({"model": "actor", "messages": []})
    assert session.complete_chat.call_count == 1


@pytest.mark.parametrize("stop", ["maximum_turns", "maximum_actions"])
def test_limit_keeps_visible_history_and_episode_stop(stop: str) -> None:
    """A pending tool call is evidence even when the actor never saw its result."""
    relay, session = _portable_relay()
    messages = [{"role": "user", "content": "Look up the order"}]
    call = {"id": "pending", "function": {"name": "lookup", "arguments": "{}"}}
    session.complete_chat.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "tool_calls": [call], "reasoning": "private"},
                "finish_reason": "tool_calls",
            }
        ]
    }
    relay.complete({"model": "actor", "messages": messages})
    event = {"operation": "grade", "stop": stop, "rubric": {"checks": [{"check_id": "one"}]}}
    session.complete_chat.return_value = {
        "choices": [{"message": {"content": '{"results":{"one":false}}'}, "finish_reason": "stop"}]
    }
    relay.complete(
        {
            "model": "sim",
            "messages": [{"role": "user", "content": json.dumps(event)}],
            "response_format": {"type": "json_object"},
        }
    )
    result = _attach(TrialResult(status="scored", reward=0), relay, 1.0)
    assert result.stop_reason == stop
    assert result.unavailable == ("tools", "answer")
    assert list(result.messages) == [
        *messages,
        {"role": "assistant", "content": None, "tool_calls": [call]},
    ]
    assert result.final_answer is None and result.reward == 0


@pytest.mark.parametrize(
    ("role", "operation"), [("actor", None), ("simulator", "action"), ("grader", "grade")]
)
def test_truncation_reports_responsible_model(role: str, operation: str | None) -> None:
    """Identify output exhaustion independently of the Harbor reward-file failure."""
    relay, session = _portable_relay()
    session.complete_chat.return_value = {
        "choices": [
            {"message": {"role": "assistant", "content": "incomplete"}, "finish_reason": "length"}
        ]
    }
    event = {"operation": operation, "rubric": {"checks": [{"check_id": "one"}]}}
    relay.complete(
        {
            "model": "sim" if operation else "actor",
            "messages": [{"role": "user", "content": json.dumps(event)}],
            **({"response_format": {"type": "json_object"}} if operation else {}),
        }
    )
    result = _attach(TrialResult(status="error", error_code="sandbox_failure"), relay, 1.0)
    assert result.error_code == f"{role}_output_limit" and result.reward is None
    if role == "actor":
        assert len(result.messages) == 1 and result.messages[0]["role"] == "user"
        assert result.final_answer is None and result.unavailable == ("answer",)


@pytest.mark.parametrize(
    "content",
    ['{"action":{},"operation":"action"}', "oops", '{"observation":null,"observation":false}'],
)
def test_simulator_must_return_one_observation(content: str) -> None:
    """An echoed action or ambiguous tool result is a simulator protocol error."""
    relay, session = _portable_relay()
    session.complete_chat.return_value = {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]
    }
    relay.complete(
        {
            "model": "sim",
            "messages": [{"role": "user", "content": '{"operation":"action"}'}],
            "response_format": {"type": "json_object"},
        }
    )
    result = _attach(TrialResult(status="error", error_code="sandbox_failure"), relay, 1.0)
    assert result.error_code == "simulator_invalid_response"
    assert not result.messages and result.reward is None


def test_disconnected_verifier_keeps_settled_call(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A verifier can exit while its already dispatched completion settles."""
    relay, session = _portable_relay()
    session.complete_chat.return_value = {
        "choices": [{"message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]
    }
    session.last_charge_usd = 0.05

    def closed(handler: BaseHTTPRequestHandler) -> None:
        """Model a closed client while returning response headers."""
        raise BrokenPipeError

    monkeypatch.setattr(BaseHTTPRequestHandler, "end_headers", closed)
    with serve_trial(relay) as base, httpx.Client(trust_env=False) as client:
        with pytest.raises(httpx.RemoteProtocolError):
            client.post(
                base + "/chat/completions",
                headers={"Authorization": f"Bearer {relay.token}"},
                json={"model": "actor", "messages": [{"role": "user", "content": "act"}]},
            )
    assert relay.cost == 0.05 and session.complete_chat.call_count == 1
    assert "BrokenPipeError" not in capsys.readouterr().err


@pytest.mark.parametrize("code", ["trial_timeout", "verifier_timeout"])
def test_deadline_wins_over_a_late_actor_completion(code: str) -> None:
    """Completing the spend ledger after cancellation cannot change the cause of failure."""
    relay, session = _portable_relay()
    session.complete_chat.return_value = {
        "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "length"}]
    }
    relay.complete({"model": "actor", "messages": [{"role": "user", "content": "Act"}]})
    result = _attach(TrialResult(status="error", error_code=code), relay, 1.0)
    assert result.error_code == code and result.cost_usd == relay.cost
    assert result.stop_reason == "length" and len(result.messages) == 1


@pytest.mark.parametrize("reason", ["stop", "tool_calls"])
def test_grader_accepts_the_same_complete_finish_reasons_as_the_driver(reason: str) -> None:
    """A complete grade cannot disappear when the provider supplies a tool finish reason."""
    relay, session = _portable_relay()
    event = {"operation": "grade", "rubric": {"checks": [{"check_id": "one"}]}}
    session.complete_chat.return_value = {
        "choices": [
            {
                "finish_reason": reason,
                "message": {"role": "assistant", "content": '{"results":{"one":true}}'},
            }
        ]
    }
    relay.complete(
        {
            "model": "sim",
            "messages": [{"role": "user", "content": json.dumps(event)}],
            "response_format": {"type": "json_object"},
        }
    )
    assert relay.grade and relay.grade.results == {"one": True}
    assert not relay.error_code


def test_large_rubric_round_trips_through_relay_and_trial_receipt() -> None:
    """A portable grade preserves every check allowed by the task, including long names."""
    relay, session = _portable_relay()
    results = {("criterion" * 65 if not i else "check") + str(i): True for i in range(500)}
    event = {"operation": "grade", "rubric": {"checks": [{"check_id": k} for k in results]}}
    raw = json.dumps({"results": results, "reason": "complete"})
    session.complete_chat.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"content": raw}}]
    }
    relay.complete(
        {
            "model": "sim",
            "messages": [{"role": "user", "content": json.dumps(event)}],
            "response_format": {"type": "json_object"},
        }
    )
    assert session.complete_chat.call_args.args[1]["response_format"] == {"type": "json_object"}
    assert not relay.error_code and relay.grade and relay.grade.results == results
    result = _attach(TrialResult(status="scored", reward=1), relay, 1.0)
    loaded = TrialResult.model_validate_json(result.model_dump_json())
    assert loaded.grade and loaded.grade.results == results


def test_long_grade_labels_use_json_and_still_require_the_exact_check_set() -> None:
    """Keep verbose IDs out of provider schemas while checking every returned name locally."""
    relay, session = _portable_relay()
    event = {"operation": "grade", "rubric": {"checks": [{"check_id": "long-name" * 500}]}}
    session.complete_chat.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"content": '{"results":{"other":true}}'}}]
    }
    relay.complete(
        {
            "model": "sim",
            "messages": [{"role": "user", "content": json.dumps(event)}],
            "response_format": {"type": "json_object"},
        }
    )
    assert session.complete_chat.call_args.args[1]["response_format"] == {"type": "json_object"}
    assert relay.grade is None and relay.error_code == "grader_invalid_response"


@pytest.mark.parametrize(
    "case", ["context", "bytes", "rubric", "alias", "trial_timeout", "verifier_timeout"]
)
def test_runtime_grade_capacity_is_local_to_the_trial(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Keep paid actor evidence on a local refusal and propagate integrity mismatches."""
    fixture, session = _portable_relay()
    rubric = {"checks": [{"check_id": "ok"}]}
    trial = fixture.trial.model_copy(
        update={"rubric_sha256": sha256_json(rubric) if case != "rubric" else "f" * 64}
    )
    task = TaskSnapshot(trial.task, ())
    session.last_charge_usd = 0.1
    session.complete_chat.return_value = {
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "done"}}]
    }
    timed_out = case in ("trial_timeout", "verifier_timeout")
    if case == "bytes" or timed_out:
        # The submitted request fits, but adding the structured grade format crosses this cap.
        monkeypatch.setattr(relay_module, "_MAX_BYTES", 300)

    def launch(
        args: list[str], env: dict[str, str], root: Path, name: str, timeout: int
    ) -> TrialResult:
        """Send the actor and grade through the runner's real scoped relay."""
        base = next(
            v.split("=", 1)[1] for v in args if v.startswith("EXPLABS_EVALUATION_GATEWAY_URL=")
        )
        headers = {"Authorization": f"Bearer {env['EXP_TRIAL_TOKEN']}"}
        event = {"operation": "grade", "rubric": rubric}
        body = {
            "model": "actor" if case == "alias" else "sim",
            "messages": [
                {"role": "system", "content": " word" * 66000 if case == "context" else ""},
                {"role": "user", "content": json.dumps(event)},
            ],
            "response_format": {"type": "json_object"},
        }
        with httpx.Client(trust_env=False, headers=headers) as client:
            url = base + "/chat/completions"
            assert client.post(url, json={"model": "actor", "messages": []}).status_code == 200
            assert client.post(url, json=body).status_code == 502
        return TrialResult(status="error", error_code=case if timed_out else "sandbox_failure")

    with (
        patch.object(runner.shutil, "which", return_value="/bin/harbor"),
        patch.object(runner.subprocess, "run") as preflight,
        patch.object(runner, "serve_trial", side_effect=lambda relay, path: serve_trial(relay)),
        patch.object(runner, "_launch", side_effect=launch),
    ):
        preflight.return_value.stdout = runner.HARBOR_VERSION
        executor = HarborExecutor(session=session, settings=fixture.settings)
        if case in ("rubric", "alias"):
            with pytest.raises(ValueError, match="rubric differs|authorized judge"):
                executor.run(trial, task)
        else:
            result = executor.run(trial, task)
            assert result.status == "error"
            assert result.error_code == (case if timed_out else "grader_capacity")
            assert result.cost_usd == 0.1 and result.final_answer == "done"
            assert result.reward is None and result.grade is None
    assert session.complete_chat.call_count == 1


def test_portable_relay_disambiguates_cross_turn_tool_call_ids() -> None:
    """Keep relay history aligned when a portable actor reuses tool-call IDs across turns."""
    relay, session = _portable_relay()
    user = {"role": "user", "content": "Look up the order"}
    raw_call = {
        "id": "gemini-call-0",
        "type": "function",
        "function": {"name": "search", "arguments": "{}"},
    }
    session.complete_chat.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": None, "tool_calls": [raw_call]},
                "finish_reason": "tool_calls",
            }
        ]
    }
    relay.complete({"model": "actor", "messages": [user]})
    turn2_history = [
        user,
        {"role": "assistant", "content": None, "tool_calls": [raw_call]},
        {"role": "tool", "tool_call_id": "gemini-call-0", "content": "first-result"},
    ]
    relay.complete({"model": "actor", "messages": turn2_history})
    assert not relay.partial
    turn3_history = [
        *turn2_history,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{**raw_call, "id": "gemini-call-0#2"}],
        },
        {"role": "tool", "tool_call_id": "gemini-call-0#2", "content": "second-result"},
    ]
    session.complete_chat.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "All done"},
                "finish_reason": "stop",
            }
        ]
    }
    relay.complete({"model": "actor", "messages": turn3_history})
    assert not relay.partial
    assert raw_call["id"] == "gemini-call-0"
    attached = _attach(TrialResult(status="scored", reward=1), relay, 1.0)
    assert attached.final_answer == "All done"
    assert not attached.unavailable
    assistant_ids = [
        call["id"]
        for msg in attached.messages
        if msg.get("role") == "assistant" and isinstance(raw := msg.get("tool_calls"), list)
        for call in raw
        if isinstance(call, dict)
    ]
    assert assistant_ids == ["gemini-call-0", "gemini-call-0#2"]


def test_portable_relay_records_empty_final_answer_after_tool_null_stop() -> None:
    """Attach an empty final answer for a post-tool null-content stop, never for a failed run."""
    relay, session = _portable_relay()
    user = {"role": "user", "content": "Submit the report"}
    call = {
        "id": "submit-1",
        "type": "function",
        "function": {"name": "submit_report", "arguments": "{}"},
    }
    session.complete_chat.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                "finish_reason": "tool_calls",
            }
        ]
    }
    relay.complete({"model": "actor", "messages": [user]})
    visible = [
        user,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "submit-1", "content": "Task complete."},
    ]
    session.complete_chat.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": None, "refusal": None},
                "finish_reason": "stop",
            }
        ]
    }
    relay.complete({"model": "actor", "messages": visible})
    scored = _attach(TrialResult(status="scored", reward=1), relay, 1.0)
    assert not relay.partial
    assert scored.final_answer == ""
    assert not scored.unavailable
    assert list(scored.messages) == [*visible, {"role": "assistant", "content": None}]

    failed = _attach(TrialResult(status="error", error_code="sandbox_failure"), relay, 1.0)
    assert failed.final_answer is None


@pytest.mark.parametrize("tool_calls", ["omitted", None, []])
def test_portable_relay_rejects_post_tool_null_turn_with_tool_calls_finish(
    tool_calls: object,
) -> None:
    """Mark a missing-tool-calls turn invalid instead of attaching an empty answer."""
    relay, session = _portable_relay()
    user = {"role": "user", "content": "Submit the report"}
    call = {
        "id": "submit-1",
        "type": "function",
        "function": {"name": "submit_report", "arguments": "{}"},
    }
    session.complete_chat.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                "finish_reason": "tool_calls",
            }
        ]
    }
    relay.complete({"model": "actor", "messages": [user]})
    visible = [
        user,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "submit-1", "content": "Task complete."},
    ]
    broken: dict[str, object] = {"role": "assistant", "content": None, "refusal": None}
    if tool_calls != "omitted":
        broken["tool_calls"] = tool_calls
    session.complete_chat.return_value = {
        "choices": [{"message": broken, "finish_reason": "tool_calls"}]
    }
    relay.complete({"model": "actor", "messages": visible})
    assert relay.error_code == "actor_invalid_response"
    assert list(relay.messages) == visible

    attached = _attach(TrialResult(status="error", error_code="sandbox_failure"), relay, 1.0)
    assert attached.error_code == "actor_invalid_response"
    assert attached.final_answer is None
    assert attached.unavailable == ("answer",)


def test_non_portable_trial_does_not_coerce_null_stop_to_empty_final_answer() -> None:
    """Limit post-tool null-content empty final answers strictly to portable trials."""
    model = GatewayModel(
        identity="pinned",
        kind="chat",
        context_tokens=65536,
        max_output_tokens=8192,
        input_usd_per_million=1,
        output_usd_per_million=1,
    )
    settings = GatewaySettings(models={"actor": model})
    trial = Trial(
        attempt_id="a" * 64,
        task=TaskIdentity(slug="task", task_id="x", revision="b" * 64, package_sha256="c" * 64),
        model="actor",
        repeat=0,
        agent="terminus-2",
        max_turns=3,
        timeout_seconds=60,
        maximum_cost_usd=1,
        gateway_revision=settings.fingerprint,
    )
    session = Mock(spec=GatewaySession, fingerprint=settings.fingerprint, last_charge_usd=0.0)
    relay = TrialRelay(trial, session, settings)
    user = {"role": "user", "content": "Run a command"}
    call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "bash", "arguments": "{}"},
    }
    session.complete_chat.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": None, "tool_calls": [call]},
                "finish_reason": "tool_calls",
            }
        ]
    }
    relay.complete({"model": "actor", "messages": [user]})
    visible = [
        user,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call-1", "content": "ok"},
    ]
    session.complete_chat.return_value = {
        "choices": [
            {
                "message": {"role": "assistant", "content": None},
                "finish_reason": "stop",
            }
        ]
    }
    relay.complete({"model": "actor", "messages": visible})
    attached = _attach(TrialResult(status="scored", reward=1), relay, 1.0)
    assert not relay.partial
    assert attached.final_answer is None
    assert not attached.unavailable
