"""Close every object node of a JSON Schema with ``additionalProperties: false``.

Some strict validators reject open objects that OpenAI-compatible servers
accept. The Anthropic structured-output and strict-tool validators do, and
``capability_policy`` closes the canonical request for a route reaching such a
rung. OpenAI's strict mode on the Responses wire does too ("'additionalProperties'
is required to be supplied and to be false"), so the Responses payload builder
closes strict schemas in that rung's own payload only
(:func:`close_strict_request_schemas`); every other rung of the route keeps the
caller's schema, a typed ``additionalProperties`` map included.
"""

from __future__ import annotations

from collections.abc import Sequence

from exp.common.core.artifacts import JsonObject, JsonValue
from exp.runtime.gateway.contracts import GatewayRequest
from exp.runtime.models.providers.base import GatewayWireProfile

CLOSED_SCHEMA_DISCLOSURE = "json_schema.additionalProperties->false"
"""Disclosure recorded when an open structured-output schema is closed."""

STRICT_TOOL_SCHEMA_CLOSED_DISCLOSURE = "tools.parameters.additionalProperties->false"
"""Disclosure recorded when strict tool schemas have their objects closed for a
rung whose strict validator requires it."""

RESPONSES_DIALECT = "openai_responses"
"""Wire dialect whose strict validator requires closed objects per payload."""

_SCHEMA_CHILD_KEYS = ("properties", "$defs", "definitions", "patternProperties")
"""Schema keys whose values map names to subschemas."""

_SCHEMA_LIST_KEYS = ("anyOf", "oneOf", "allOf", "prefixItems")
"""Schema keys whose values list subschemas."""

_SCHEMA_SINGLE_KEYS = ("items", "not", "if", "then", "else")
"""Schema keys whose values are one subschema."""


def close_schema_objects(schema: JsonObject) -> tuple[JsonObject, bool]:
    """Return ``schema`` with ``additionalProperties: false`` on every object.

    An object is any node typed ``object`` or carrying ``properties``. The
    walk descends through the standard composition and container keywords
    and copies only the nodes it changes.

    Args:
        schema: One JSON Schema node.

    Returns:
        The closed node and whether any node changed.
    """
    changed = False
    closed: JsonObject = dict(schema)
    is_object = schema.get("type") == "object" or "properties" in schema
    if is_object and schema.get("additionalProperties") is not False:
        closed["additionalProperties"] = False
        changed = True
    for key in _SCHEMA_CHILD_KEYS:
        children = schema.get(key)
        if isinstance(children, dict):
            closed_children: dict[str, JsonValue] = {}
            for name, child in children.items():
                if isinstance(child, dict):
                    closed_child, child_changed = close_schema_objects(child)
                    changed = changed or child_changed
                    closed_children[name] = closed_child
                else:
                    closed_children[name] = child
            closed[key] = closed_children
    for key in _SCHEMA_LIST_KEYS:
        members = schema.get(key)
        if isinstance(members, list):
            closed_members: list[JsonValue] = []
            for member in members:
                if isinstance(member, dict):
                    closed_member, member_changed = close_schema_objects(member)
                    changed = changed or member_changed
                    closed_members.append(closed_member)
                else:
                    closed_members.append(member)
            closed[key] = closed_members
    for key in _SCHEMA_SINGLE_KEYS:
        single = schema.get(key)
        if isinstance(single, dict):
            closed_single, single_changed = close_schema_objects(single)
            changed = changed or single_changed
            closed[key] = closed_single
    return (closed if changed else schema), changed


def close_strict_request_schemas(request: GatewayRequest) -> tuple[GatewayRequest, tuple[str, ...]]:
    """Close the strict structured-output schema and every strict tool schema.

    Non-strict schemas are permissive by the caller's own declaration and stay
    open (closing would turn "any object" into "no properties allowed").

    Args:
        request: Canonical request about to be encoded for one rung.

    Returns:
        The request with strict schemas closed (the same object when nothing
        changed) and the disclosures naming what was closed.
    """
    disclosures: list[str] = []
    update: dict[str, object] = {}
    structured = request.structured_text
    if structured is not None and structured.strict:
        closed, changed = close_schema_objects(structured.json_schema)
        if changed:
            update["structured_text"] = structured.model_copy(update={"json_schema": closed})
            disclosures.append(CLOSED_SCHEMA_DISCLOSURE)
    closed_tools = [
        close_schema_objects(tool.parameters) if tool.strict else (tool.parameters, False)
        for tool in request.tools
    ]
    if any(changed for _schema, changed in closed_tools):
        tools = tuple(
            tool.model_copy(update={"parameters": schema}) if changed else tool
            for tool, (schema, changed) in zip(request.tools, closed_tools, strict=True)
        )
        update["tools"] = tools
        disclosures.append(STRICT_TOOL_SCHEMA_CLOSED_DISCLOSURE)
    if not update:
        return request, ()
    return request.model_copy(update=update), tuple(disclosures)


def responses_schema_disclosures(
    profiles: Sequence[GatewayWireProfile], request: GatewayRequest
) -> tuple[str, ...]:
    """Disclose the strict-schema closing a Responses rung of the route applies.

    The closing happens only in a Responses rung's payload, so the disclosure
    states what that rung receives; other rungs receive the schema verbatim.

    Args:
        profiles: Wire profiles of the rungs the request can reach.
        request: Admitted canonical request.

    Returns:
        The closing disclosures, empty when no rung speaks the Responses wire
        or every strict schema is already closed.
    """
    if not any(profile.dialect == RESPONSES_DIALECT for profile in profiles):
        return ()
    return close_strict_request_schemas(request)[1]
