"""JSON-object requests on Chat Completions rungs that refuse the ``json_object`` spelling."""

import pytest

from exp.common.models import ModelCapabilities, ModelMessage, ModelRequest
from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
from exp.runtime.gateway.json_object import (
    JSON_OBJECT_SYSTEM_INSTRUCTION,
    JsonObjectFormat,
    json_object_format,
    permissive_json_object_schema,
)
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.dialect_dispatch import dialect_stream_payload
from exp.runtime.models.providers.openai_compatible import openai_compatible_request
from exp.runtime.models.providers.openai_payloads import openai_compatible_stream_payload

_PERMISSIVE = {
    "type": "json_schema",
    "json_schema": {
        "name": "json_object",
        "schema": {"type": "object", "additionalProperties": True},
        "strict": False,
    },
}


def _json_object_request(*, stream: bool = True) -> GatewayRequest:
    """One Chat request in schema-free JSON-object mode with a leading system turn."""
    return GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            GatewayMessage(role="system", content="You are terse."),
            GatewayMessage(role="user", content="hello"),
        ),
        json_object_output=True,
        stream=stream,
    )


def _profile(json_format: JsonObjectFormat) -> GatewayWireProfile:
    """A compatible rung profile carrying ``json_format``."""
    return GatewayWireProfile(
        dialect="openai_compatible",
        url="https://api.novita.ai/openai/v1/chat/completions",
        headers={},
        model_id="qwen/qwen4-35b-a3b",
        json_object_format=json_format,
    )


@pytest.mark.parametrize(
    ("declared", "structured", "expected"),
    [
        (None, False, "json_object"),
        (None, True, "json_object"),
        (True, False, "json_object"),
        (False, True, "json_schema"),
        (False, False, "instruction"),
    ],
)
def test_only_an_explicit_refusal_changes_the_spelling(
    declared: bool | None, structured: bool, expected: JsonObjectFormat
) -> None:
    """Unknown support keeps json_object; a refusal prefers json_schema when the lane serves it."""
    capabilities = ModelCapabilities(
        supports_json_object=declared, supports_structured_output=structured
    )
    assert json_object_format(capabilities) == expected


def test_the_declaration_stays_out_of_identity_and_unset_serialization() -> None:
    """Stamping the fact never re-digests a lane, and an undeclared lane serializes unchanged."""
    unset = ModelCapabilities()
    refusing = ModelCapabilities(supports_json_object=False)
    assert "supports_json_object" not in unset.model_dump(mode="json")
    assert refusing.model_dump(mode="json")["supports_json_object"] is False
    assert refusing.identity_sha256() == unset.identity_sha256()
    assert ModelCapabilities.model_validate(refusing.model_dump(mode="json")) == refusing


def test_a_schema_only_rung_receives_a_permissive_json_schema() -> None:
    """The Novita qwen4-35b-a3b shape: json_object becomes an open, non-strict object schema."""
    payload = dialect_stream_payload(_profile("json_schema"), _json_object_request())

    assert payload["response_format"] == _PERMISSIVE
    messages = payload["messages"]
    assert isinstance(messages, list)
    assert messages[0] == {
        "role": "system",
        "content": "You are terse.\n\n" + JSON_OBJECT_SYSTEM_INSTRUCTION,
    }


def test_a_rung_without_structured_output_keeps_only_the_instruction() -> None:
    """No response_format at all; the JSON-only instruction states the contract."""
    payload = dialect_stream_payload(_profile("instruction"), _json_object_request())

    assert "response_format" not in payload
    assert JSON_OBJECT_SYSTEM_INSTRUCTION in str(payload["messages"])


def test_an_undeclared_rung_still_sends_json_object() -> None:
    """Every other rung's wire is unchanged."""
    payload = dialect_stream_payload(_profile("json_object"), _json_object_request())

    assert payload["response_format"] == {"type": "json_object"}


def test_a_caller_schema_wins_over_the_json_object_stand_in() -> None:
    """A real structured-text request keeps its own schema on a schema-only rung."""
    request = _json_object_request().model_copy(update={"json_object_output": False})
    payload = openai_compatible_stream_payload(
        "qwen/qwen4-35b-a3b", request, json_object_format="json_schema"
    )
    assert "response_format" not in payload


def test_the_stand_in_schema_is_a_fresh_object_each_time() -> None:
    """Per-rung payload shaping may mutate its copy without touching another rung's."""
    first = permissive_json_object_schema()
    first["json_schema"] = {}
    assert permissive_json_object_schema() == _PERMISSIVE


@pytest.mark.parametrize(
    ("json_format", "response_format"),
    [("json_object", {"type": "json_object"}), ("json_schema", _PERMISSIVE), ("instruction", None)],
)
def test_the_buffered_builder_follows_the_same_spelling(
    json_format: JsonObjectFormat, response_format: dict[str, object] | None
) -> None:
    """The non-streaming compatible request matches the gateway wire on every spelling."""
    request = ModelRequest(
        messages=(ModelMessage(role="user", content="Return a JSON object."),),
        json_object_output=True,
    )
    payload = openai_compatible_request(
        "qwen/qwen4-35b-a3b", request, json_object_format=json_format
    )
    assert payload.get("response_format") == response_format
    instructed = JSON_OBJECT_SYSTEM_INSTRUCTION in str(payload["messages"])
    assert instructed is (json_format != "json_object")


def test_compatible_streams_ask_only_for_terminal_usage() -> None:
    """The gateway never adds vLLM's ``continuous_usage_stats`` to a compatible stream.

    Third-party relays (Novita's ``pa/`` OpenAI models) refuse that extension, and
    usage accounting needs only the final usage chunk ``include_usage`` asks for.
    When such a refusal names the field, a relay added it; ``unsent_parameter.rs``
    then fails the rung over as the lane's verdict.
    """
    request = _json_object_request().model_copy(update={"json_object_output": False})
    payload = dialect_stream_payload(_profile("json_object"), request)

    assert payload["stream_options"] == {"include_usage": True}
