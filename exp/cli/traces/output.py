"""Print command answers: JSON documents for programs, tables and indented trees for people.

JSON is the default because agents read it. It is indented when standard output is a
terminal and compact otherwise. ``--format table`` renders lists as rich tables and span
trees as indented lines, and always ends a page with its next cursor.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from typing import Final

import typer
from pydantic import JsonValue
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from exp.cli.traces.client import Page
from exp.common.core.artifacts import JsonObject

_LIST_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "traces": (
        "trace_id",
        "name",
        "started_at",
        "duration_ms",
        "span_count",
        "request_count",
        "error_count",
        "credits",
    ),
    "sessions": (
        "session_id",
        "name",
        "last_at",
        "duration_ms",
        "request_count",
        "error_count",
        "trace_count",
        "credits",
    ),
    "requests": (
        "request_id",
        "created_at",
        "model",
        "status",
        "latency_ms",
        "input_tokens",
        "output_tokens",
        "credits",
        "session_id",
    ),
}
_HIT_COLUMNS: Final = ("request_id", "model", "status", "match")
_MAX_CELL: Final = 80


def emit_json(value: JsonValue) -> None:
    """Write one JSON document to standard output, indented on a terminal."""
    indent = 2 if sys.stdout.isatty() else None
    separators = None if indent is not None else (",", ":")
    typer.echo(json.dumps(value, indent=indent, separators=separators, ensure_ascii=False))


def page_document(page: Page, items_key: str) -> JsonObject:
    """Return a page as ``{items_key: [...], "next_cursor": ..., "total"?: ...}``."""
    document: JsonObject = {items_key: list(page.items), "next_cursor": page.next_cursor}
    if page.total is not None:
        document["total"] = page.total
    return document


def _cell(value: JsonValue) -> str:
    """Render one value as a short table cell."""
    match value:
        case None:
            text = "-"
        case list():
            text = ", ".join(str(item) for item in value)
        case dict():
            text = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
        case _:
            text = str(value)
    return escape(text if len(text) <= _MAX_CELL else text[: _MAX_CELL - 3] + "...")


def _snippet(hit: JsonObject) -> str:
    """Return the first snippet of a search hit as ``field: text``."""
    snippets = hit.get("snippets")
    if isinstance(snippets, list) and snippets and isinstance(snippets[0], dict):
        first = snippets[0]
        return f"{first.get('field', '')}: {first.get('text', '')}"
    return ""


def print_page_table(console: Console, page: Page, items_key: str) -> None:
    """Print one page as a table followed by its paging line.

    Args:
        console: Terminal receiving the table.
        page: The page to show.
        items_key: ``traces``, ``sessions``, ``requests`` or ``hits``.
    """
    table = Table(show_edge=False, header_style="bold")
    if items_key == "hits":
        for column in _HIT_COLUMNS:
            table.add_column(column)
        for hit in page.items:
            request = hit.get("request")
            row = request if isinstance(request, dict) else {}
            table.add_row(*(_cell(row.get(c)) for c in _HIT_COLUMNS[:-1]), _cell(_snippet(hit)))
    else:
        columns = _LIST_COLUMNS[items_key]
        for column in columns:
            table.add_column(column)
        for item in page.items:
            table.add_row(*(_cell(item.get(column)) for column in columns))
    console.print(table)
    _print_paging(console, page)


def _print_paging(console: Console, page: Page) -> None:
    """Print the row count, total and next cursor of a page."""
    total = f" of {page.total}" if page.total is not None else ""
    console.print(f"[dim]{len(page.items)} rows{total}[/dim]")
    if page.next_cursor is not None:
        console.print(f"Next cursor: {escape(page.next_cursor)}")


def _span_line(span: JsonObject) -> str:
    """Return one span's summary: kind, name or model, status, duration and cost."""
    label = span.get("name") or span.get("model") or span.get("id")
    parts = [f"[bold]{escape(str(span.get('kind')))}[/bold]", escape(str(label))]
    status = span.get("status")
    if status != "completed":
        parts.append(f"[red]{escape(str(status))}[/red]")
    duration = span.get("duration_ms")
    if isinstance(duration, int | float):
        parts.append(f"{duration} ms")
    credits = span.get("credits")
    if isinstance(credits, int | float) and credits:
        parts.append(f"{credits} credits")
    if span.get("inferred"):
        parts.append("[dim](inferred)[/dim]")
    if span.get("flattened"):
        parts.append("[dim](flattened)[/dim]")
    if label != span.get("id"):
        parts.append(f"[dim]{escape(str(span.get('id')))}[/dim]")
    return "  ".join(parts)


def walk_depth_first(spans: list[JsonObject]) -> Iterator[tuple[int, JsonObject]]:
    """Yield ``(depth, span)`` for every span in display order, parents before children.

    Args:
        spans: Root spans whose ``children`` lists nest the rest.

    Yields:
        Each span with its nesting depth.
    """
    stack: list[tuple[int, JsonObject]] = [(0, span) for span in reversed(spans)]
    while stack:
        depth, span = stack.pop()
        yield depth, span
        kids = span.get("children")
        if isinstance(kids, list):
            stack.extend((depth + 1, kid) for kid in reversed(kids) if isinstance(kid, dict))


def print_tree(console: Console, tree: JsonObject) -> None:
    """Print a span tree as indented lines, parents before children.

    Args:
        console: Terminal receiving the tree.
        tree: A ``SpanTree`` document, possibly with session totals beside it.
    """
    scope = tree.get("trace_id") or tree.get("session_id")
    console.print(f"[bold]{escape(str(scope))}[/bold]  {tree.get('node_count')} spans")
    if tree.get("truncated"):
        console.print("[yellow]The tree was cut at the API's node limit.[/yellow]")
    nodes = tree.get("roots")
    roots = [node for node in nodes if isinstance(node, dict)] if isinstance(nodes, list) else []
    for depth, span in walk_depth_first(roots):
        console.print("  " * depth + _span_line(span), soft_wrap=True)


def print_object_table(console: Console, value: JsonObject) -> None:
    """Print one object as a two-column field and value table.

    Args:
        console: Terminal receiving the table.
        value: The object; nested values are shown as compact JSON.
    """
    table = Table(show_header=False, show_edge=False)
    table.add_column("field", style="bold")
    table.add_column("value")
    for key, item in value.items():
        table.add_row(escape(key), _cell(item))
    console.print(table)
