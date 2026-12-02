"""``exp traces``: list, open and search hosted traces, sessions and requests.

Every command is one or two reads of the public organization API with the key ``exp login``
saved. Output is JSON by default: a trace or session prints the API's span tree (``roots``,
each with nested ``children``), lists print their rows plus ``next_cursor``, and a request
prints flat. Errors go to standard error with the API's sentence and a non-zero exit status
an agent can branch on: 2 a bad request or invalid usage (400, 422), 3 not found (404),
4 not signed in or refused (401, 403), 5 still rate limited after the retry (429), 1 anything
else.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from enum import StrEnum
from typing import Final

import typer
from rich.console import Console

from exp.cli.shared.theme import EXP_THEME
from exp.cli.traces.access import NotSignedInError, resolve_access
from exp.cli.traces.client import Page, PlatformApiError, Query, QueryValue, TracesApiClient
from exp.cli.traces.filters import (
    COST_MAX_OPTION,
    COST_MIN_OPTION,
    COUNTRY_OPTION,
    CURSOR_OPTION,
    DIR_OPTION,
    END_OPTION,
    END_USER_OPTION,
    EXCLUDE_OPTION,
    FAILURE_CLASS_OPTION,
    FORMAT_OPTION,
    KEY_OPTION,
    LANE_OPTION,
    LATENCY_MAX_OPTION,
    LATENCY_MIN_OPTION,
    LIMIT_OPTION,
    MODEL_OPTION,
    PARAM_OPTION,
    PATH_OPTION,
    PROVIDER_OPTION,
    SEARCH_LIMIT_OPTION,
    SESSION_FILTER_OPTION,
    START_OPTION,
    STATUS_OPTION,
    TAG_FIRED_OPTION,
    TAG_LABEL_OPTION,
    TAG_OPTION,
    TAG_SCORE_OPTION,
    TOKENS_MAX_OPTION,
    TOKENS_MIN_OPTION,
    TOOL_OPTION,
    TRACE_FILTER_OPTION,
    TTFT_MAX_OPTION,
    TTFT_MIN_OPTION,
    WINDOW_OPTION,
    Direction,
    Lane,
    OutputFormat,
    RangeOptions,
    RequestFilters,
    Window,
    page_query,
)
from exp.cli.traces.output import (
    emit_json,
    page_document,
    print_object_table,
    print_page_table,
    print_tree,
)
from exp.common.core.artifacts import JsonObject

TRACES_HELP = (
    "List, open and search hosted traces, sessions and requests (JSON by default; "
    "uses the `exp login` key)."
)

TRACES_EPILOG = (
    "Examples: `exp traces list --window 7d --status failed`; `exp traces get TRACE_ID`; "
    "`exp traces sessions get SESSION_ID --format table`; "
    "`exp traces requests search timeout --model gpt-6-luna`; "
    "next page: repeat the command with `--cursor NEXT_CURSOR`."
)

traces_app = typer.Typer(help=TRACES_HELP, epilog=TRACES_EPILOG, no_args_is_help=True)
sessions_app = typer.Typer(help="List, open and search sessions.", no_args_is_help=True)
requests_app = typer.Typer(help="List, open and search requests.", no_args_is_help=True)
traces_app.add_typer(sessions_app, name="sessions")
traces_app.add_typer(requests_app, name="requests")


class TraceSort(StrEnum):
    """Orders the trace list accepts."""

    TIME = "time"
    COST = "cost"
    DURATION = "duration"
    SPANS = "spans"
    ERRORS = "errors"


class SessionSort(StrEnum):
    """Orders the session list accepts."""

    ACTIVITY = "activity"
    COST = "cost"
    DURATION = "duration"
    REQUESTS = "requests"
    ERRORS = "errors"


class RequestSort(StrEnum):
    """Orders the request list accepts."""

    TIME = "time"
    COST = "cost"
    LATENCY = "latency"
    TTFT = "ttft"
    TOKENS = "tokens"


TRACE_SORT_OPTION = typer.Option(
    None, "--sort", help="time (default), cost, duration, spans or errors."
)
SESSION_SORT_OPTION = typer.Option(
    None, "--sort", help="activity (default), cost, duration, requests or errors."
)
REQUEST_SORT_OPTION = typer.Option(
    None, "--sort", help="time (default), cost, latency, ttft or tokens."
)


def make_client(environment: Mapping[str, str]) -> TracesApiClient:
    """Build the API client from the ``exp login`` credential.

    Args:
        environment: Process environment (``EXPLABS_API_KEY``, ``EXP_GATEWAY_URL``).

    Returns:
        A client bound to the API origin and organization key.

    Raises:
        NotSignedInError: No usable key exists.
    """
    access = resolve_access(environment)
    return TracesApiClient(access.api_base_url, access.api_key)


EXIT_API_ERROR: Final = 1
EXIT_BAD_REQUEST: Final = 2
EXIT_NOT_FOUND: Final = 3
EXIT_AUTH: Final = 4
EXIT_RATE_LIMITED: Final = 5


def exit_status(error: PlatformApiError) -> int:
    """Return the exit status for one API refusal.

    Args:
        error: The refusal.

    Returns:
        2 for 400 or 422, 3 for 404, 4 for 401 or 403, 5 for 429, otherwise 1.
    """
    match error.status:
        case 400 | 422:
            return EXIT_BAD_REQUEST
        case 404:
            return EXIT_NOT_FOUND
        case 401 | 403:
            return EXIT_AUTH
        case 429:
            return EXIT_RATE_LIMITED
        case _:
            return EXIT_API_ERROR


@contextmanager
def _session() -> Iterator[TracesApiClient]:
    """Open a client and turn every read failure into a clear message and exit status.

    Yields:
        The API client for the command body.

    Raises:
        typer.Exit: The login is missing or the API refused or failed the read.
    """
    try:
        with make_client(os.environ) as client:
            yield client
    except NotSignedInError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(EXIT_AUTH) from None
    except PlatformApiError as exc:
        typer.echo(f"Error: {exc.describe()}", err=True)
        if exc.status == 401:
            typer.echo("The API key was refused. Run `exp login` to sign in again.", err=True)
        raise typer.Exit(exit_status(exc)) from None


def _console() -> Console:
    """Return the terminal console that owns table output."""
    return Console(theme=EXP_THEME)


def _show_page(page: Page, items_key: str, output: OutputFormat) -> None:
    """Print one page in the selected format."""
    match output:
        case OutputFormat.JSON:
            emit_json(page_document(page, items_key))
        case OutputFormat.TABLE:
            print_page_table(_console(), page, items_key)


def _show_tree(document: JsonObject, output: OutputFormat) -> None:
    """Print a span tree document in the selected format."""
    match output:
        case OutputFormat.JSON:
            emit_json(document)
        case OutputFormat.TABLE:
            print_tree(_console(), document)


def _merged(*queries: Query) -> Query:
    """Merge query mappings left to right."""
    merged: dict[str, QueryValue | None] = {}
    for query in queries:
        merged.update(query)
    return merged


def _list_command(
    fetch: Callable[[TracesApiClient, Query], Page],
    items_key: str,
    query: Query,
    output: OutputFormat,
) -> None:
    """Run one list or search read and print its page.

    Args:
        fetch: The client method to call.
        items_key: Name of the row list in the printed document.
        query: Complete query parameters.
        output: Output format.
    """
    with _session() as client:
        page = fetch(client, query)
    _show_page(page, items_key, output)


@traces_app.command("list")
def list_traces(
    window: Window | None = WINDOW_OPTION,
    start: str | None = START_OPTION,
    end: str | None = END_OPTION,
    model: list[str] | None = MODEL_OPTION,
    provider: list[str] | None = PROVIDER_OPTION,
    key: list[str] | None = KEY_OPTION,
    end_user: list[str] | None = END_USER_OPTION,
    status: list[str] | None = STATUS_OPTION,
    failure_class: list[str] | None = FAILURE_CLASS_OPTION,
    session: str | None = SESSION_FILTER_OPTION,
    path: str | None = PATH_OPTION,
    lane: Lane | None = LANE_OPTION,
    tag: list[str] | None = TAG_OPTION,
    check: str | None = TAG_FIRED_OPTION,
    check_label: str | None = TAG_LABEL_OPTION,
    check_score: list[str] | None = TAG_SCORE_OPTION,
    tool: list[str] | None = TOOL_OPTION,
    country: list[str] | None = COUNTRY_OPTION,
    exclude: list[str] | None = EXCLUDE_OPTION,
    cost_min: int | None = COST_MIN_OPTION,
    cost_max: int | None = COST_MAX_OPTION,
    latency_min: int | None = LATENCY_MIN_OPTION,
    latency_max: int | None = LATENCY_MAX_OPTION,
    ttft_min: int | None = TTFT_MIN_OPTION,
    ttft_max: int | None = TTFT_MAX_OPTION,
    tokens_min: int | None = TOKENS_MIN_OPTION,
    tokens_max: int | None = TOKENS_MAX_OPTION,
    param: list[str] | None = PARAM_OPTION,
    sort: TraceSort | None = TRACE_SORT_OPTION,
    direction: Direction | None = DIR_OPTION,
    limit: int | None = LIMIT_OPTION,
    cursor: str | None = CURSOR_OPTION,
    output: OutputFormat = FORMAT_OPTION,
) -> None:
    """List traces in a time range (default the last 24 hours), newest first."""
    filters = RequestFilters(
        models=model or [],
        providers=provider or [],
        keys=key or [],
        end_users=end_user or [],
        statuses=status or [],
        failure_classes=failure_class or [],
        session=session,
        path=path,
        lane=lane,
        tags=tag or [],
        check=check,
        check_label=check_label,
        check_scores=check_score or [],
        tools=tool or [],
        countries=country or [],
        excludes=exclude or [],
        cost_min=cost_min,
        cost_max=cost_max,
        latency_min=latency_min,
        latency_max=latency_max,
        ttft_min=ttft_min,
        ttft_max=ttft_max,
        tokens_min=tokens_min,
        tokens_max=tokens_max,
        params=param or [],
    )
    query = _merged(
        RangeOptions(window=window, start=start, end=end).query(),
        filters.query(),
        page_query(
            limit=limit,
            cursor=cursor,
            sort=sort.value if sort is not None else None,
            direction=direction,
        ),
    )
    _list_command(TracesApiClient.list_traces, "traces", query, output)


@traces_app.command("get")
def get_trace(
    trace_id: str = typer.Argument(..., help="Trace id: 32 lower-case hex characters."),
    window: Window | None = WINDOW_OPTION,
    start: str | None = START_OPTION,
    end: str | None = END_OPTION,
    output: OutputFormat = FORMAT_OPTION,
) -> None:
    """Print one trace's span tree, nested by parent (default range: the last 30 days).

    Nodes carry no bodies; open a request with `exp traces requests get ID --body`.
    """
    query = RangeOptions(window=window, start=start, end=end).query()
    with _session() as client:
        document = client.trace_tree(trace_id, query)
    _show_tree(document, output)


@traces_app.command("search")
def search_trace(
    trace_id: str = typer.Argument(..., help="Trace id: 32 lower-case hex characters."),
    text: str = typer.Argument(..., help="The words to find (at most 500 characters)."),
    window: Window | None = WINDOW_OPTION,
    start: str | None = START_OPTION,
    end: str | None = END_OPTION,
    limit: int | None = SEARCH_LIMIT_OPTION,
    cursor: str | None = CURSOR_OPTION,
    output: OutputFormat = FORMAT_OPTION,
) -> None:
    """Find text inside one trace. To search across traces, use `exp traces requests search`."""
    query = _merged(
        {"q": text},
        RangeOptions(window=window, start=start, end=end).query(),
        page_query(limit=limit, cursor=cursor, direction=None),
    )
    _list_command(lambda client, q: client.search_trace(trace_id, q), "hits", query, output)


@sessions_app.command("list")
def list_sessions(
    window: Window | None = WINDOW_OPTION,
    start: str | None = START_OPTION,
    end: str | None = END_OPTION,
    model: list[str] | None = MODEL_OPTION,
    provider: list[str] | None = PROVIDER_OPTION,
    key: list[str] | None = KEY_OPTION,
    end_user: list[str] | None = END_USER_OPTION,
    status: list[str] | None = STATUS_OPTION,
    failure_class: list[str] | None = FAILURE_CLASS_OPTION,
    trace_id: str | None = TRACE_FILTER_OPTION,
    path: str | None = PATH_OPTION,
    lane: Lane | None = LANE_OPTION,
    tag: list[str] | None = TAG_OPTION,
    check: str | None = TAG_FIRED_OPTION,
    check_label: str | None = TAG_LABEL_OPTION,
    check_score: list[str] | None = TAG_SCORE_OPTION,
    tool: list[str] | None = TOOL_OPTION,
    country: list[str] | None = COUNTRY_OPTION,
    exclude: list[str] | None = EXCLUDE_OPTION,
    cost_min: int | None = COST_MIN_OPTION,
    cost_max: int | None = COST_MAX_OPTION,
    latency_min: int | None = LATENCY_MIN_OPTION,
    latency_max: int | None = LATENCY_MAX_OPTION,
    ttft_min: int | None = TTFT_MIN_OPTION,
    ttft_max: int | None = TTFT_MAX_OPTION,
    tokens_min: int | None = TOKENS_MIN_OPTION,
    tokens_max: int | None = TOKENS_MAX_OPTION,
    param: list[str] | None = PARAM_OPTION,
    sort: SessionSort | None = SESSION_SORT_OPTION,
    direction: Direction | None = DIR_OPTION,
    limit: int | None = LIMIT_OPTION,
    cursor: str | None = CURSOR_OPTION,
    output: OutputFormat = FORMAT_OPTION,
) -> None:
    """List sessions with totals; a session matches when any of its requests match.

    Session-total bounds (requests_min, errors_max, duration_min, session_cost_max, ...) go
    through --param.
    """
    filters = RequestFilters(
        models=model or [],
        providers=provider or [],
        keys=key or [],
        end_users=end_user or [],
        statuses=status or [],
        failure_classes=failure_class or [],
        trace_id=trace_id,
        path=path,
        lane=lane,
        tags=tag or [],
        check=check,
        check_label=check_label,
        check_scores=check_score or [],
        tools=tool or [],
        countries=country or [],
        excludes=exclude or [],
        cost_min=cost_min,
        cost_max=cost_max,
        latency_min=latency_min,
        latency_max=latency_max,
        ttft_min=ttft_min,
        ttft_max=ttft_max,
        tokens_min=tokens_min,
        tokens_max=tokens_max,
        params=param or [],
    )
    query = _merged(
        RangeOptions(window=window, start=start, end=end).query(),
        filters.query(),
        page_query(
            limit=limit,
            cursor=cursor,
            sort=sort.value if sort is not None else None,
            direction=direction,
        ),
    )
    _list_command(TracesApiClient.list_sessions, "sessions", query, output)


@sessions_app.command("get")
def get_session(
    session_id: str = typer.Argument(..., help="The session id your agent sent (or the trace id)."),
    output: OutputFormat = FORMAT_OPTION,
) -> None:
    """Print one session's span tree nested by parent, then its totals and neighbors."""
    with _session() as client:
        detail = client.get_session(session_id)
        document = client.session_tree(session_id)
    totals = detail.get("session")
    document["session"] = totals if isinstance(totals, dict) else None
    document["prev_session_id"] = detail.get("prev_session_id")
    document["next_session_id"] = detail.get("next_session_id")
    _show_tree(document, output)


@sessions_app.command("search")
def search_session(
    session_id: str = typer.Argument(..., help="The session id."),
    text: str = typer.Argument(..., help="The words to find (at most 500 characters)."),
    limit: int | None = SEARCH_LIMIT_OPTION,
    cursor: str | None = CURSOR_OPTION,
    output: OutputFormat = FORMAT_OPTION,
) -> None:
    """Find text inside one session."""
    query = _merged({"q": text}, page_query(limit=limit, cursor=cursor, direction=None))
    _list_command(lambda client, q: client.search_session(session_id, q), "hits", query, output)


@sessions_app.command("requests")
def list_session_requests(
    session_id: str = typer.Argument(..., help="The session id."),
    limit: int | None = LIMIT_OPTION,
    cursor: str | None = CURSOR_OPTION,
    output: OutputFormat = FORMAT_OPTION,
) -> None:
    """List one session's requests as flat rows, in start order."""
    query = page_query(limit=limit, cursor=cursor, direction=None)
    _list_command(
        lambda client, q: client.list_session_requests(session_id, q), "requests", query, output
    )


@requests_app.command("list")
def list_requests(
    window: Window | None = WINDOW_OPTION,
    start: str | None = START_OPTION,
    end: str | None = END_OPTION,
    model: list[str] | None = MODEL_OPTION,
    provider: list[str] | None = PROVIDER_OPTION,
    key: list[str] | None = KEY_OPTION,
    end_user: list[str] | None = END_USER_OPTION,
    status: list[str] | None = STATUS_OPTION,
    failure_class: list[str] | None = FAILURE_CLASS_OPTION,
    session: str | None = SESSION_FILTER_OPTION,
    trace_id: str | None = TRACE_FILTER_OPTION,
    path: str | None = PATH_OPTION,
    lane: Lane | None = LANE_OPTION,
    tag: list[str] | None = TAG_OPTION,
    check: str | None = TAG_FIRED_OPTION,
    check_label: str | None = TAG_LABEL_OPTION,
    check_score: list[str] | None = TAG_SCORE_OPTION,
    tool: list[str] | None = TOOL_OPTION,
    country: list[str] | None = COUNTRY_OPTION,
    exclude: list[str] | None = EXCLUDE_OPTION,
    cost_min: int | None = COST_MIN_OPTION,
    cost_max: int | None = COST_MAX_OPTION,
    latency_min: int | None = LATENCY_MIN_OPTION,
    latency_max: int | None = LATENCY_MAX_OPTION,
    ttft_min: int | None = TTFT_MIN_OPTION,
    ttft_max: int | None = TTFT_MAX_OPTION,
    tokens_min: int | None = TOKENS_MIN_OPTION,
    tokens_max: int | None = TOKENS_MAX_OPTION,
    param: list[str] | None = PARAM_OPTION,
    sort: RequestSort | None = REQUEST_SORT_OPTION,
    direction: Direction | None = DIR_OPTION,
    preview: bool = typer.Option(
        False, "--preview", help="Add the opening of each stored prompt and response."
    ),
    limit: int | None = LIMIT_OPTION,
    cursor: str | None = CURSOR_OPTION,
    output: OutputFormat = FORMAT_OPTION,
) -> None:
    """List requests, newest first, as flat rows."""
    filters = RequestFilters(
        models=model or [],
        providers=provider or [],
        keys=key or [],
        end_users=end_user or [],
        statuses=status or [],
        failure_classes=failure_class or [],
        session=session,
        trace_id=trace_id,
        path=path,
        lane=lane,
        tags=tag or [],
        check=check,
        check_label=check_label,
        check_scores=check_score or [],
        tools=tool or [],
        countries=country or [],
        excludes=exclude or [],
        cost_min=cost_min,
        cost_max=cost_max,
        latency_min=latency_min,
        latency_max=latency_max,
        ttft_min=ttft_min,
        ttft_max=ttft_max,
        tokens_min=tokens_min,
        tokens_max=tokens_max,
        params=param or [],
    )
    query = _merged(
        RangeOptions(window=window, start=start, end=end).query(),
        filters.query(),
        {"preview": "1" if preview else None},
        page_query(
            limit=limit,
            cursor=cursor,
            sort=sort.value if sort is not None else None,
            # The request log always gets an explicit direction: that selects its current
            # query grammar (string cursors) rather than the deprecated object cursor.
            direction=direction if direction is not None else Direction.DESC,
        ),
    )
    _list_command(TracesApiClient.list_requests, "requests", query, output)


@requests_app.command("get")
def get_request(
    request_id: str = typer.Argument(..., help="The request id (a completion's x-request-id)."),
    body: bool = typer.Option(
        False, "--body", help="Include the stored prompt and response, when stored."
    ),
    output: OutputFormat = FORMAT_OPTION,
) -> None:
    """Print one request as a flat object, with cost breakdown and delivery facts."""
    with _session() as client:
        request = client.get_request(request_id, include_body=body)
    match output:
        case OutputFormat.JSON:
            emit_json(request)
        case OutputFormat.TABLE:
            print_object_table(_console(), request)


@requests_app.command("search")
def search_requests(
    text: str = typer.Argument(..., help="The words to find (at most 500 characters)."),
    window: Window | None = WINDOW_OPTION,
    start: str | None = START_OPTION,
    end: str | None = END_OPTION,
    model: list[str] | None = MODEL_OPTION,
    provider: list[str] | None = PROVIDER_OPTION,
    key: list[str] | None = KEY_OPTION,
    end_user: list[str] | None = END_USER_OPTION,
    status: list[str] | None = STATUS_OPTION,
    failure_class: list[str] | None = FAILURE_CLASS_OPTION,
    session: str | None = SESSION_FILTER_OPTION,
    trace_id: str | None = TRACE_FILTER_OPTION,
    path: str | None = PATH_OPTION,
    lane: Lane | None = LANE_OPTION,
    tag: list[str] | None = TAG_OPTION,
    check: str | None = TAG_FIRED_OPTION,
    check_label: str | None = TAG_LABEL_OPTION,
    check_score: list[str] | None = TAG_SCORE_OPTION,
    tool: list[str] | None = TOOL_OPTION,
    country: list[str] | None = COUNTRY_OPTION,
    exclude: list[str] | None = EXCLUDE_OPTION,
    cost_min: int | None = COST_MIN_OPTION,
    cost_max: int | None = COST_MAX_OPTION,
    latency_min: int | None = LATENCY_MIN_OPTION,
    latency_max: int | None = LATENCY_MAX_OPTION,
    ttft_min: int | None = TTFT_MIN_OPTION,
    ttft_max: int | None = TTFT_MAX_OPTION,
    tokens_min: int | None = TOKENS_MIN_OPTION,
    tokens_max: int | None = TOKENS_MAX_OPTION,
    param: list[str] | None = PARAM_OPTION,
    limit: int | None = SEARCH_LIMIT_OPTION,
    cursor: str | None = CURSOR_OPTION,
    output: OutputFormat = FORMAT_OPTION,
) -> None:
    """Find stored request text across the organization (default the last 24 hours, max 30 days).

    Each hit carries its request (with trace_id and session_id) and highlighted snippets.
    """
    filters = RequestFilters(
        models=model or [],
        providers=provider or [],
        keys=key or [],
        end_users=end_user or [],
        statuses=status or [],
        failure_classes=failure_class or [],
        session=session,
        trace_id=trace_id,
        path=path,
        lane=lane,
        tags=tag or [],
        check=check,
        check_label=check_label,
        check_scores=check_score or [],
        tools=tool or [],
        countries=country or [],
        excludes=exclude or [],
        cost_min=cost_min,
        cost_max=cost_max,
        latency_min=latency_min,
        latency_max=latency_max,
        ttft_min=ttft_min,
        ttft_max=ttft_max,
        tokens_min=tokens_min,
        tokens_max=tokens_max,
        params=param or [],
    )
    query = _merged(
        {"q": text},
        RangeOptions(window=window, start=start, end=end).query(),
        filters.query(),
        page_query(limit=limit, cursor=cursor, direction=None),
    )
    _list_command(TracesApiClient.search_requests, "hits", query, output)
