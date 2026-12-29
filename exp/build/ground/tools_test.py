"""Ensure public tool definitions preserve the recorded schema and reject conflicts."""

import pytest

from exp.build.ground.tools import normalize_tools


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
