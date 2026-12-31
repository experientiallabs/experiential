"""Tests for shared trace-extension readers; broader coverage lives in the source tests."""

from __future__ import annotations

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.traces.ingest.trace_extensions import collect_tools, consistent_text


class _FormatError(ValueError):
    """Source-specific validation error used by these tests."""


def test_consistent_text_rejects_a_declared_null_value() -> None:
    """An explicitly declared null excludes the trace instead of reading as undeclared."""
    with pytest.raises(_FormatError, match="exp.outcome.status must be non-empty text"):
        consistent_text(
            ({"exp.outcome.status": None},),
            ("exp.outcome.status",),
            error_type=_FormatError,
        )


def test_consistent_text_lenient_skips_invalid_values_and_falls_back() -> None:
    """Lenient reads skip non-text and blank values and fall through to the next key."""
    attributes_by_span: tuple[JsonObject, ...] = (
        {"exp.conversation.id": " ", "gen_ai.conversation.id": "conv-1"},
        {"exp.conversation.id": 42},
    )

    value = consistent_text(
        attributes_by_span,
        ("exp.conversation.id", "gen_ai.conversation.id"),
        error_type=_FormatError,
        lenient=True,
    )

    assert value == "conv-1"


def test_function_tool_without_parameters_takes_no_arguments() -> None:
    """An omitted schema on a chat function reads the same as an empty one."""
    function: JsonObject = {
        "name": "list_open_tickets",
        "description": "List open tickets.",
        "strict": False,
    }
    omitted: JsonObject = {"tools": [{"type": "function", "function": function}]}
    empty: JsonObject = {
        "tools": [{"type": "function", "function": {**function, "parameters": {}}}]
    }

    (tool,) = collect_tools((omitted, empty), keys=("tools",), error_type=_FormatError)

    assert tool.name == "list_open_tickets"
    assert tool.input_schema == {}


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "function", "function": {"name": "lookup", "parameters": None}},
        {"type": "function", "function": {"name": "lookup", "parameters": "{}"}},
        {"type": "function", "function": {"name": "lookup", "input_schema": None}},
        {"type": "function", "function": {"name": "lookup", "inputSchema": {"type": "object"}}},
        {"type": "function", "function": {"name": "lookup"}, "parameters": {"type": "object"}},
        {"type": "function", "function": {"name": "lookup"}, "schema": {"type": "object"}},
        {"type": "function", "function": {"name": "lookup"}, "input_schema": None},
        {"type": "function", "function": {"name": "lookup"}, "inputSchema": {"type": "object"}},
        {"type": "custom", "name": "lookup"},
        {"name": "lookup"},
    ],
)
def test_invalid_or_unspecified_tool_schema_is_rejected(tool: JsonObject) -> None:
    """Only an omitted chat function schema has a defined meaning."""
    attributes: JsonObject = {"tools": [tool]}
    with pytest.raises(_FormatError, match="'lookup' needs an object input schema"):
        collect_tools((attributes,), keys=("tools",), error_type=_FormatError)
