"""Shared JSON-object output contract for provider wires and token reservations.

A caller's ``response_format: {"type": "json_object"}`` asks for any one JSON
object. Most Chat Completions servers accept that spelling, but some lanes
refuse it and accept only ``json_schema`` (Novita's qwen4-35b-a3b: "does not
support 'json_object' response format. Supported formats: json_schema."). A
lane declares that with ``ModelCapabilities.supports_json_object = False`` and
:func:`json_object_format` picks the spelling the lane accepts: a permissive
non-strict ``json_schema`` when the lane serves structured output, else no
``response_format`` at all, leaving the JSON-only system instruction every
compatible payload already carries to state the contract.
"""

from typing import Literal

from exp.common.core.artifacts import JsonObject
from exp.common.models import ModelCapabilities

JSON_OBJECT_SYSTEM_INSTRUCTION = (
    "Output format: the caller will pass your entire reply to a strict JSON "
    "parser, so it must be exactly one raw JSON object. Begin the reply with "
    "'{' as the very first character and end it with '}' as the very last. "
    "Do not begin with ```json or any code fence, do not use markdown, and do "
    "not add any words before or after the object. A reply that starts with "
    "anything other than '{' is a failure."
)
"""System instruction specifying the schema-free JSON-object response contract."""

JsonObjectFormat = Literal["json_object", "json_schema", "instruction"]
"""How a Chat Completions rung carries a caller's JSON-object request.

``json_object`` sends the caller's spelling, ``json_schema`` sends
:data:`PERMISSIVE_JSON_OBJECT_SCHEMA`, and ``instruction`` sends no
``response_format`` and relies on :data:`JSON_OBJECT_SYSTEM_INSTRUCTION`.
"""

PERMISSIVE_JSON_OBJECT_SCHEMA_NAME = "json_object"
"""Name of the schema that stands in for ``json_object`` on a schema-only lane."""


def permissive_json_object_schema() -> JsonObject:
    """Return the non-strict ``json_schema`` response format meaning "any JSON object".

    Returns:
        A fresh ``response_format`` value: an open object schema
        (``additionalProperties: true``) with ``strict: false``, so the
        provider constrains the reply to one object without restricting its
        keys, exactly what ``json_object`` asks for.
    """
    return {
        "type": "json_schema",
        "json_schema": {
            "name": PERMISSIVE_JSON_OBJECT_SCHEMA_NAME,
            "schema": {"type": "object", "additionalProperties": True},
            "strict": False,
        },
    }


def json_object_format(capabilities: ModelCapabilities) -> JsonObjectFormat:
    """Choose how one rung carries a JSON-object request from its catalog declarations.

    Args:
        capabilities: The rung's model capabilities.

    Returns:
        ``json_object`` unless the rung explicitly declares
        ``supports_json_object = False``; then ``json_schema`` when it declares
        ``supports_structured_output``, else ``instruction``.
    """
    if capabilities.supports_json_object is not False:
        return "json_object"
    return "json_schema" if capabilities.supports_structured_output else "instruction"


def json_object_response_format(json_format: JsonObjectFormat) -> JsonObject | None:
    """Return the ``response_format`` a JSON-object request carries on one rung.

    Args:
        json_format: The rung's :data:`JsonObjectFormat`.

    Returns:
        The wire value, or ``None`` when the rung takes the instruction alone.
    """
    if json_format == "json_object":
        return {"type": "json_object"}
    if json_format == "json_schema":
        return permissive_json_object_schema()
    return None
