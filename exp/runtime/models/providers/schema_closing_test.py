"""Tests for closing JSON Schema object nodes."""

from __future__ import annotations

from typing import cast

from exp.common.core.artifacts import JsonObject
from exp.runtime.models.providers.schema_closing import close_schema_objects


def test_nested_objects_close_and_unchanged_schemas_are_returned_as_is() -> None:
    """Every object node closes once; an already closed schema is not copied."""
    schema: JsonObject = {
        "type": "object",
        "properties": {"inner": {"type": "object", "properties": {}}},
        "anyOf": [{"properties": {"x": {"type": "string"}}}],
    }
    closed, changed = close_schema_objects(schema)
    assert changed
    assert closed["additionalProperties"] is False
    properties = cast("JsonObject", closed["properties"])
    assert cast("JsonObject", properties["inner"])["additionalProperties"] is False
    members = cast("list[JsonObject]", closed["anyOf"])
    assert members[0]["additionalProperties"] is False
    again, changed_again = close_schema_objects(closed)
    assert again is closed
    assert not changed_again


def test_strict_request_schemas_close_with_disclosure_and_non_strict_stay_open() -> None:
    """Disclose closure of strict objects and preserve open schemas.

    Strict structured output and strict tools close and are disclosed; a
    non-strict schema stays open, and only a route with a Responses rung
    discloses the closing that rung's payload applies.
    """
    from exp.runtime.gateway.contracts import (
        GatewayApiSurface,
        GatewayMessage,
        GatewayRequest,
        GatewayToolDefinition,
        StructuredTextFormat,
    )
    from exp.runtime.models.providers.base import GatewayWireProfile
    from exp.runtime.models.providers.schema_closing import (
        close_strict_request_schemas,
        responses_schema_disclosures,
    )

    schema: JsonObject = {"type": "object", "properties": {"x": {"type": "string"}}}
    request = GatewayRequest(
        surface=GatewayApiSurface.RESPONSES,
        messages=(GatewayMessage(role="user", content="hi"),),
        structured_text=StructuredTextFormat(name="answer", json_schema=schema),
        tools=(
            GatewayToolDefinition(name="strict", parameters=schema, strict=True),
            GatewayToolDefinition(name="loose", parameters=schema),
        ),
        stream=True,
        include_usage=True,
    )
    closed, disclosures = close_strict_request_schemas(request)
    assert disclosures == (
        "json_schema.additionalProperties->false",
        "tools.parameters.additionalProperties->false",
    )
    assert closed.structured_text is not None
    assert closed.structured_text.json_schema["additionalProperties"] is False
    assert closed.tools[0].parameters["additionalProperties"] is False
    assert closed.tools[1] is request.tools[1]
    assert close_strict_request_schemas(closed) == (closed, ())

    loose = request.model_copy(
        update={
            "structured_text": StructuredTextFormat(
                name="answer", json_schema=schema, strict=False
            ),
            "tools": (),
        }
    )
    assert close_strict_request_schemas(loose) == (loose, ())

    responses = GatewayWireProfile(dialect="openai_responses", url="https://responses.test")
    compatible = GatewayWireProfile(dialect="openai_compatible", url="https://compatible.test")
    assert responses_schema_disclosures((compatible,), request) == ()
    assert responses_schema_disclosures((compatible, responses), request) == disclosures
