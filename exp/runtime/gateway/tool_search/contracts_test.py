"""Tests for the canonical gateway tool search contract."""

from __future__ import annotations

from exp.runtime.gateway.tool_search.contracts import gateway_tool_search_name


def test_gateway_tool_name_skips_every_taken_variant() -> None:
    """Choose an available tool name after successive collisions."""
    assert gateway_tool_search_name([]) == "tool_search"
    assert gateway_tool_search_name(["tool_search"]) == "gateway_tool_search"
    assert (
        gateway_tool_search_name(["tool_search", "gateway_tool_search"]) == "gateway_tool_search_2"
    )
