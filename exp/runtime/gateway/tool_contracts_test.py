"""Tool ownership preserves public types and serialized request identity."""

from __future__ import annotations

import json

import pydantic.types
import pytest

from exp.runtime.gateway import contracts, tool_contracts
from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
from exp.runtime.gateway.native_decode import decode_native_body
from exp.runtime.gateway.replay_identity import canonical_request_sha256


def test_public_tool_exports_are_the_owned_contract_types() -> None:
    """Public imports retain the same class objects, not aliases with different validation."""
    assert contracts.GatewayToolDefinition is tool_contracts.GatewayToolDefinition
    assert contracts.GatewayProviderNativeTool is tool_contracts.GatewayProviderNativeTool
    assert contracts.GatewayNamedToolChoice is tool_contracts.GatewayNamedToolChoice


def test_tool_defaults_and_carrier_serialization_are_unchanged() -> None:
    """Provider carriers stay excluded from the tool document while retaining exact values."""
    tool = tool_contracts.GatewayToolDefinition(
        name="lookup",
        parameters={"type": "object"},
        cache_control={"type": "ephemeral"},
        eager_input_streaming=False,
        defer_loading=False,
        allowed_callers=("direct",),
        input_examples=({"id": "one"},),
    )
    assert tool.model_dump(mode="json") == {
        "name": "lookup",
        "description": None,
        "parameters": {"type": "object"},
        "strict": False,
    }
    assert tool.has_anthropic_tool_carriers()
    assert not tool_contracts.GatewayToolDefinition(
        name="lookup", parameters={}
    ).has_anthropic_tool_carriers()
    assert tool_contracts.GatewayProviderNativeTool(
        index=0, tool={"type": "web_search"}
    ).model_dump() == {
        "index": 0,
        "tool": {"type": "web_search"},
    }
    assert tool_contracts.GatewayNamedToolChoice(name="lookup").model_dump() == {"name": "lookup"}
    with pytest.raises(ValueError):
        tool_contracts.GatewayNamedToolChoice(name="")


def test_reexported_tools_produce_the_same_replay_identity() -> None:
    """Moving the owner cannot change canonical request identity or provider tool carriers."""
    values = {"name": "lookup", "parameters": {"type": "object"}, "input_examples": [{"id": "one"}]}
    owned = tool_contracts.GatewayToolDefinition.model_validate(values)
    exported = contracts.GatewayToolDefinition.model_validate(values)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="hi"),),
        tools=(owned,),
    )
    equivalent = request.model_copy(update={"tools": (exported,)})
    assert canonical_request_sha256(request) == canonical_request_sha256(equivalent)
    without_example = request.model_copy(
        update={"tools": (owned.model_copy(update={"input_examples": None}),)}
    )
    assert canonical_request_sha256(request) != canonical_request_sha256(without_example)


def _schema(depth: int) -> dict[str, object]:
    """Build a branching tool schema with a predictable number of JSON values."""
    if depth == 0:
        return {"type": "string", "enum": ["a", "b"], "maximum": 1.5, "nullable": None}
    return {
        "type": "object",
        "properties": {f"p{index}": _schema(depth - 1) for index in range(3)},
        "required": ["p0"],
        "additionalProperties": False,
    }


def test_checked_parameters_build_equals_the_plain_constructor() -> None:
    """The single-pass build is the same tool: fields, dump, and request identity."""
    fields: dict[str, object] = {
        "name": "lookup",
        "description": "Find a row.",
        "strict": True,
        "cache_control": {"type": "ephemeral"},
        "defer_loading": False,
        "allowed_callers": ("direct",),
        "input_examples": ({"id": "one"},),
    }
    parameters = _schema(3)
    plain = tool_contracts.GatewayToolDefinition.model_validate(
        {**fields, "parameters": parameters}
    )
    single = tool_contracts.GatewayToolDefinition.from_checked_parameters(
        parameters=plain.parameters, **fields
    )
    assert single == plain
    assert single.model_dump(mode="json", by_alias=True) == plain.model_dump(
        mode="json", by_alias=True
    )
    requests = [
        GatewayRequest(
            surface=GatewayApiSurface.MESSAGES,
            messages=(GatewayMessage(role="user", content="hi"),),
            tools=(tool,),
        )
        for tool in (plain, single)
    ]
    assert canonical_request_sha256(requests[0]) == canonical_request_sha256(requests[1])


def test_checked_parameters_build_still_validates_every_other_field() -> None:
    """Only the already-checked schema skips its walk; a bad name is refused as before."""
    with pytest.raises(ValueError, match="name"):
        tool_contracts.GatewayToolDefinition.from_checked_parameters(parameters={}, name="")
    with pytest.raises(ValueError, match="extra"):
        tool_contracts.GatewayToolDefinition.from_checked_parameters(
            parameters={}, name="a", bogus=1
        )


def test_decoding_a_tool_walks_its_schema_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decode validates each schema node once (the wire model), not again canonically."""
    parameters = _schema(3)

    def nodes(value: object) -> int:
        """Count containers and leaf values in a single schema traversal."""
        if isinstance(value, dict):
            return 1 + sum(nodes(item) for item in value.values())
        if isinstance(value, list):
            return 1 + sum(nodes(item) for item in value)
        return 1

    calls = 0
    real = pydantic.types._get_type_name

    def counting(value: object) -> str:
        """Count each JSON type check while preserving Pydantic's result."""
        nonlocal calls
        calls += 1
        return real(value)

    body = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": parameters}}],
    }
    monkeypatch.setattr(pydantic.types, "_get_type_name", counting)
    decode_native_body(json.dumps(body))
    assert calls < 2 * nodes(parameters)
