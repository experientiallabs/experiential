"""Ensure public tool definitions preserve the recorded schema and reject conflicts."""

import pytest

from exp.build.ground.tools import normalize_tools, validation_shape


def test_tool_schema_and_conflicts() -> None:
    """Support normalized and chat input, including unused tools."""
    schema = {"type": "object", "properties": {"account": {"type": "string"}}}
    raw = {"name": "search", "description": "Lookup", "input_schema": schema}
    chat = {
        "type": "function",
        "function": {"name": "search", "description": "Lookup", "parameters": schema},
    }
    assert normalize_tools([raw, chat]) == (chat,)
    assert not normalize_tools(None)
    with pytest.raises(ValueError, match="conflicting"):
        normalize_tools([raw, dict(raw, input_schema={})])
    with pytest.raises(ValueError, match="Tool name"):
        normalize_tools([dict(raw, name="unsafe()")])


def test_validation_shape_preserves_instances_and_literal_property_names() -> None:
    """Only annotation keywords at schema positions may differ across aliases."""
    nested = {
        "properties": {
            "rows": {
                "items": {
                    "properties": {"description": {"type": "string", "description": "Spelling A"}}
                }
            }
        },
        "const": {"description": "literal"},
        "enum": [{"description": "literal"}],
    }
    shape = validation_shape(nested)
    assert shape == {
        "properties": {"rows": {"items": {"properties": {"description": {"type": "string"}}}}},
        "const": {"description": "literal"},
        "enum": [{"description": "literal"}],
    }
    assert shape != validation_shape({**nested, "required": ["description"]})
    assert shape != validation_shape({**nested, "const": {"description": "other"}})
