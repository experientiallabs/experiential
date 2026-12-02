"""Tests for JSON documents, tables and indented span trees."""

from __future__ import annotations

from rich.console import Console

from exp.cli.traces.client import Page
from exp.cli.traces.output import (
    page_document,
    print_page_table,
    print_tree,
    walk_depth_first,
)
from exp.common.core.artifacts import JsonObject


def _console() -> Console:
    """Return a wide, uncolored recording console."""
    return Console(record=True, width=200, color_system=None)


def test_page_document_keeps_rows_cursor_and_total() -> None:
    """A JSON page names its rows, its next cursor, and the total when known."""
    page = Page(items=[{"trace_id": "t"}], next_cursor="c2", total=3)
    assert page_document(page, "traces") == {
        "traces": [{"trace_id": "t"}],
        "next_cursor": "c2",
        "total": 3,
    }
    last = Page(items=[], next_cursor=None)
    assert page_document(last, "hits") == {"hits": [], "next_cursor": None}


def test_a_table_page_ends_with_its_next_cursor() -> None:
    """People see the rows and the cursor to continue."""
    console = _console()
    page = Page(
        items=[{"request_id": "req_1", "model": "gpt-6-luna", "status": "failed"}],
        next_cursor="NEXT",
        total=40,
    )
    print_page_table(console, page, "requests")
    text = console.export_text()
    assert "req_1" in text
    assert "1 rows of 40" in text
    assert "Next cursor: NEXT" in text


def test_search_hits_show_their_first_snippet() -> None:
    """A hit row shows its request and where the text matched."""
    console = _console()
    hit: JsonObject = {
        "request": {"request_id": "req_9", "model": "m", "status": "failed"},
        "snippets": [{"field": "error", "text": "upstream timeout"}],
    }
    print_page_table(console, Page(items=[hit], next_cursor=None), "hits")
    assert "error: upstream timeout" in console.export_text()


def test_a_tree_prints_indented_by_depth() -> None:
    """Children print below and indented under their parent; a request's id is its label."""
    tree: JsonObject = {
        "session_id": "run-42",
        "node_count": 2,
        "truncated": False,
        "roots": [
            {
                "id": "a1",
                "kind": "agent",
                "name": "agent",
                "status": "completed",
                "duration_ms": 10,
                "children": [
                    {
                        "id": "req_1",
                        "kind": "request",
                        "status": "failed",
                        "duration_ms": 5,
                        "credits": 0.5,
                        "flattened": True,
                    }
                ],
            }
        ],
    }
    console = _console()
    print_tree(console, tree)
    lines = console.export_text().splitlines()
    assert lines[0] == "run-42  2 spans"
    assert lines[1] == "agent  agent  10 ms  a1"
    assert lines[2] == "  request  req_1  failed  5 ms  0.5 credits  (flattened)"


def test_walk_handles_deep_trees_without_recursion() -> None:
    """A chain deeper than the recursion limit walks in order."""
    root: JsonObject = {"id": "0", "kind": "span"}
    node = root
    for index in range(1, 5000):
        child: JsonObject = {"id": str(index), "kind": "span"}
        node["children"] = [child]
        node = child
    depths = [depth for depth, _ in walk_depth_first([root])]
    assert depths == list(range(5000))
