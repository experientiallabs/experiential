"""Model defaults reach the wire and token preflight only after authorization."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from exp.runtime.gateway.native_accounting import NativeBridgeError
from exp.runtime.gateway.native_bridge_test import (
    _admit,
    _admit_responses,
    _chat_body,
    _control_plane,
    _payload_messages,
    _responses_body,
)
from exp.runtime.openai_protocol.streaming import stable_public_id

_PROMPT = "  Write in the supplied author's voice.\n\nDo not invent facts.  "


def test_default_reaches_chat_wire_and_count_matches_explicit_system(tmp_path: Path) -> None:
    """The exact default is sent and counted, not only reflected by the UI."""
    source = Mock(return_value=_PROMPT)
    control, raw_key = _control_plane(tmp_path, system_prompt_defaults=source)
    counted = json.loads(
        control.count_tokens(json.dumps({"raw_key": raw_key, "body": _chat_body()}))
    )
    explicit = json.loads(_chat_body()) | {"system": _PROMPT}
    expected = json.loads(
        control.count_tokens(json.dumps({"raw_key": raw_key, "body": json.dumps(explicit)}))
    )
    assert counted == expected
    assert json.loads(control.usage_json("{}"))["totals"]["requests"] == 0
    admitted = _admit(control, raw_key, _chat_body())
    assert _payload_messages(admitted) == [
        {"role": "system", "content": _PROMPT},
        {"role": "user", "content": "hi"},
    ]
    authority = source.call_args.args[0]
    organization_id, _ = control._components.store.authenticated_identity(raw_key=raw_key)  # noqa: SLF001
    assert authority == (organization_id, "coding")


@pytest.mark.parametrize("role", ["system", "developer"])
def test_caller_instructions_override_the_default(tmp_path: Path, role: str) -> None:
    """Explicit caller instructions bypass the resolver even when it is unavailable."""
    source = Mock(side_effect=RuntimeError("source unavailable"))
    control, raw_key = _control_plane(tmp_path, system_prompt_defaults=source)
    body = json.loads(_chat_body())
    body["messages"].insert(0, {"role": role, "content": "Use my instructions."})
    admitted = _admit(control, raw_key, json.dumps(body))
    assert "Use my instructions." in json.dumps(_payload_messages(admitted))
    assert _PROMPT not in json.dumps(_payload_messages(admitted))
    source.assert_not_called()


@pytest.mark.parametrize("surface", ["chat", "messages", "responses", "generate_content"])
def test_all_generation_protocols_apply_the_model_default(tmp_path: Path, surface: str) -> None:
    """Protocol adapters converge on the same effective system message."""
    control, raw_key = _control_plane(tmp_path, system_prompt_defaults=lambda _: _PROMPT)
    if surface == "responses":
        admitted = _admit_responses(control, raw_key, _responses_body())
    elif surface == "messages":
        body = json.loads(_chat_body()) | {"max_tokens": 64}
        admitted = _admit(control, raw_key, json.dumps(body), surface="messages")
    elif surface == "generate_content":
        admitted = json.loads(
            control.admit(
                json.dumps(
                    {
                        "raw_key": raw_key,
                        "surface": surface,
                        "model": "coding",
                        "body": json.dumps(
                            {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
                        ),
                    }
                )
            )
        )
    else:
        admitted = _admit(control, raw_key, _chat_body())
    assert _payload_messages(admitted)[0] == {"role": "system", "content": _PROMPT}


def test_gemini_token_count_includes_default_and_honors_system_instruction(tmp_path: Path) -> None:
    """Gemini's free estimate uses the same default as generation."""
    control, raw_key = _control_plane(tmp_path, system_prompt_defaults=lambda _: _PROMPT)
    body = {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]}
    request = {"raw_key": raw_key, "surface": "generate_content", "model": "coding"}
    default = json.loads(control.count_tokens(json.dumps(request | {"body": json.dumps(body)})))
    explicit = {
        "generateContentRequest": body | {"systemInstruction": {"parts": [{"text": _PROMPT}]}}
    }
    counted = json.loads(control.count_tokens(json.dumps(request | {"body": json.dumps(explicit)})))
    assert default == counted


def test_ungranted_alias_never_resolves_a_private_prompt(tmp_path: Path) -> None:
    """A model name is insufficient to read a private default on either route."""
    source = Mock(return_value=_PROMPT)
    control, raw_key = _control_plane(tmp_path, system_prompt_defaults=source)
    for callback, status in ((control.admit, 403), (control.count_tokens, 404)):
        with pytest.raises(NativeBridgeError) as refused:
            callback(json.dumps({"raw_key": raw_key, "body": _chat_body(model="foreign")}))
        assert json.loads(refused.value.public_error_json)["status_code"] == status
    source.assert_not_called()


@pytest.mark.parametrize(
    "prompt",
    ["", " \n\t", "x" * 20_001, "\ud800", RuntimeError("private prompt canary")],
    ids=["empty", "blank", "too_long", "invalid_unicode", "source_error"],
)
def test_invalid_or_unavailable_default_fails_before_acceptance(
    tmp_path: Path, prompt: object
) -> None:
    """A broken configuration cannot silently serve an unprompted model or disclose text."""
    source = (
        Mock(side_effect=prompt) if isinstance(prompt, Exception) else Mock(return_value=prompt)
    )
    control, raw_key = _control_plane(tmp_path, system_prompt_defaults=source)
    for callback in (control.admit, control.count_tokens):
        with pytest.raises(NativeBridgeError) as refused:
            callback(json.dumps({"raw_key": raw_key, "body": _chat_body()}))
        error = json.loads(refused.value.public_error_json)
        assert error["status_code"] == 503
        assert error["code"] == "model_system_prompt_unavailable"
        assert "canary" not in refused.value.public_error_json
    assert json.loads(control.usage_json("{}"))["totals"]["requests"] == 0


@pytest.mark.parametrize("initial_prompt", [_PROMPT, None])
@pytest.mark.parametrize("next_prompt", [_PROMPT, "A changed default.", None])
@pytest.mark.parametrize("instructions", [None, "Use my explicit instructions."])
def test_continuation_resolves_current_default_without_retaining_injected_instructions(
    tmp_path: Path, initial_prompt: str | None, next_prompt: str | None, instructions: str | None
) -> None:
    """Only caller history persists; explicit instructions override even on later turns."""
    source = Mock(return_value=initial_prompt)
    control, raw_key = _control_plane(tmp_path, system_prompt_defaults=source)
    first = _admit_responses(control, raw_key, _responses_body())
    control.remember(
        json.dumps(
            {
                "request_id": first["request_id"],
                "text": "Answer",
                "refusal": False,
                "tool_calls": [],
            }
        )
    )
    source.return_value = next_prompt
    body = json.loads(
        _responses_body(previous_response_id=stable_public_id("resp", str(first["request_id"])))
    )
    if instructions is not None:
        body["instructions"] = instructions
    second = _admit_responses(control, raw_key, json.dumps(body))
    messages = _payload_messages(second)
    expected = instructions if instructions is not None else next_prompt
    assert [m["content"] for m in messages if m["role"] in {"system", "developer"}] == (
        [expected] if expected is not None else []
    )
    assert source.call_count == (1 if instructions is not None else 2)


def test_explicit_empty_system_freezes_no_default_during_preflight(tmp_path: Path) -> None:
    """A caller can pin the absence of default instructions across count and dispatch."""
    source = Mock(return_value=_PROMPT)
    control, raw_key = _control_plane(tmp_path, system_prompt_defaults=source)
    count_body = json.loads(_chat_body()) | {"system": ""}
    counted = json.loads(
        control.count_tokens(json.dumps({"raw_key": raw_key, "body": json.dumps(count_body)}))
    )
    source.return_value = "A much longer default " * 100
    body = json.loads(_chat_body())
    body["messages"].insert(0, {"role": "system", "content": ""})
    admitted = _admit(control, raw_key, json.dumps(body))
    assert _payload_messages(admitted) == [
        {"role": "system", "content": ""},
        {"role": "user", "content": "hi"},
    ]
    source.assert_not_called()
    assert counted["input_tokens"] < 20


def test_http_redaction_keeps_injected_default_provenance_without_exposing_it() -> None:
    """A serialized classifier replacement cannot turn a default into retained instructions."""
    from exp.runtime.gateway.contracts import GatewayMessage
    from exp.runtime.gateway.guardrails.redaction import restored_provider_authority

    original = (
        GatewayMessage(
            role="system", content="Default contains private data", model_system_prompt_default=True
        ),
        GatewayMessage(role="user", content="Write a post"),
    )
    wire = json.loads(json.dumps([message.model_dump(mode="json") for message in original]))
    assert "model_system_prompt_default" not in json.dumps(wire)
    wire[0]["content"] = "Default contains [redacted]"
    replacement = tuple(GatewayMessage.model_validate(message) for message in wire)
    restored = restored_provider_authority(original, replacement)
    assert restored is not None
    assert restored[0].model_system_prompt_default
    assert restored[0].content == "Default contains [redacted]"
    assert [message for message in restored if not message.model_system_prompt_default] == [
        original[1]
    ]
    assert restored_provider_authority(original, tuple(reversed(replacement))) is None


def test_http_redaction_cannot_forge_a_default_marker_on_caller_history() -> None:
    """A classifier cannot cause explicit caller messages to disappear on continuation."""
    from exp.runtime.gateway.contracts import GatewayMessage
    from exp.runtime.gateway.guardrails.redaction import restored_provider_authority

    original = (GatewayMessage(role="system", content="Caller instructions"),)
    replacement = (
        GatewayMessage.model_validate(
            {
                "role": "system",
                "content": "Redacted caller instructions",
                "model_system_prompt_default": True,
            }
        ),
    )
    restored = restored_provider_authority(original, replacement)
    assert restored is not None
    assert not restored[0].model_system_prompt_default
    assert restored[0].content == "Redacted caller instructions"


def test_no_default_preserves_wire_and_replay_stays_caller_scoped(tmp_path: Path) -> None:
    """Absent defaults do nothing; server defaults do not change caller idempotency."""
    source = Mock(return_value=None)
    control, raw_key = _control_plane(tmp_path, system_prompt_defaults=source)
    payload = json.dumps({"raw_key": raw_key, "body": _chat_body(), "idempotency_key": "retry-me"})
    original = json.loads(control.claim_scope(payload))
    assert _payload_messages(_admit(control, raw_key, _chat_body())) == [
        {"role": "user", "content": "hi"}
    ]
    source.return_value = _PROMPT
    assert json.loads(control.claim_scope(payload)) == original
