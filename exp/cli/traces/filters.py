"""Command options that map one to one onto the API's documented query parameters.

Every list and search command shares the request filters of the API (time range, model,
provider, key, end user, status, error class, session, trace, step path, lane, tags, checks,
paid tools, country, exclusions, and cost, latency, time-to-first-token and token bounds).
Multi-value options repeat on the command line and are sent comma-separated where the API takes
a list, or repeated where the API takes a repeatable parameter. ``--param NAME=VALUE`` reaches
any other documented parameter without a dedicated option, so the CLI never lags the API.
"""

from __future__ import annotations

from enum import StrEnum

import typer
from pydantic import BaseModel, ConfigDict

from exp.cli.traces.client import Query, QueryValue


class Window(StrEnum):
    """The API's relative time windows, each ending now."""

    DAY = "24h"
    WEEK = "7d"
    MONTH = "30d"


class Lane(StrEnum):
    """Who paid for a request: platform credits or the organization's own provider key."""

    PLATFORM = "platform"
    BYOK = "byok"


class Direction(StrEnum):
    """Sort direction."""

    DESC = "desc"
    ASC = "asc"


class OutputFormat(StrEnum):
    """How a command prints its answer: JSON for programs, a table for people."""

    JSON = "json"
    TABLE = "table"


WINDOW_OPTION = typer.Option(None, "--window", help="Relative range ending now: 24h, 7d or 30d.")
START_OPTION = typer.Option(
    None, "--start", help="Exact range start (RFC 3339 with a zone), inclusive. Use with --end."
)
END_OPTION = typer.Option(None, "--end", help="Exact range end (RFC 3339 with a zone), exclusive.")
MODEL_OPTION = typer.Option(None, "--model", help="Model slug. Repeat to match any of several.")
PROVIDER_OPTION = typer.Option(None, "--provider", help="Serving provider. Repeatable.")
KEY_OPTION = typer.Option(None, "--key", help="API key id (uuid). Repeatable.")
END_USER_OPTION = typer.Option(None, "--end-user", help="End-user label your requests sent.")
STATUS_OPTION = typer.Option(
    None, "--status", help="completed, failed, incomplete or cancelled. Repeatable."
)
FAILURE_CLASS_OPTION = typer.Option(
    None, "--failure-class", help="Error class, such as throttled. Repeatable."
)
SESSION_FILTER_OPTION = typer.Option(None, "--session", help="Only this session id.")
TRACE_FILTER_OPTION = typer.Option(None, "--trace-id", help="Only this trace id (32 hex chars).")
PATH_OPTION = typer.Option(None, "--path", help="Step path prefix, such as /plan/research.")
LANE_OPTION = typer.Option(None, "--lane", help="platform (credits) or byok (your own key).")
TAG_OPTION = typer.Option(
    None, "--tag", help="Request tag as key:value, or key:* for any value. Repeatable."
)
TAG_FIRED_OPTION = typer.Option(None, "--check", help="Only requests this check (uuid) flagged.")
TAG_LABEL_OPTION = typer.Option(
    None, "--check-label", help="Only requests a check labeled, as <check id>:<label>."
)
TAG_SCORE_OPTION = typer.Option(
    None, "--check-score", help="Check score range as <check id>:<min>:<max>. Repeatable."
)
TOOL_OPTION = typer.Option(None, "--tool", help="Paid tool key, such as web_search. Repeatable.")
COUNTRY_OPTION = typer.Option(None, "--country", help="ISO country code. Repeatable.")
EXCLUDE_OPTION = typer.Option(
    None, "--exclude", help="Leave rows out, as field:value (e.g. status:failed). Repeatable."
)
COST_MIN_OPTION = typer.Option(None, "--cost-min", min=0, help="Minimum all-in cost, nano-USD.")
COST_MAX_OPTION = typer.Option(None, "--cost-max", min=0, help="Maximum all-in cost, nano-USD.")
LATENCY_MIN_OPTION = typer.Option(None, "--latency-min", min=0, help="Minimum latency, ms.")
LATENCY_MAX_OPTION = typer.Option(None, "--latency-max", min=0, help="Maximum latency, ms.")
TTFT_MIN_OPTION = typer.Option(None, "--ttft-min", min=0, help="Minimum time to first token, ms.")
TTFT_MAX_OPTION = typer.Option(None, "--ttft-max", min=0, help="Maximum time to first token, ms.")
TOKENS_MIN_OPTION = typer.Option(
    None, "--tokens-min", min=0, help="Minimum input plus output tokens."
)
TOKENS_MAX_OPTION = typer.Option(
    None, "--tokens-max", min=0, help="Maximum input plus output tokens."
)
PARAM_OPTION = typer.Option(
    None,
    "--param",
    help="Any other documented query parameter as NAME=VALUE (e.g. ttft_min=500). Repeatable.",
)
DIR_OPTION = typer.Option(None, "--dir", help="Sort direction: desc (default) or asc.")
LIMIT_OPTION = typer.Option(None, "--limit", min=1, max=200, help="Rows per page (1 to 200).")
SEARCH_LIMIT_OPTION = typer.Option(None, "--limit", min=1, max=100, help="Hits per page (1-100).")
CURSOR_OPTION = typer.Option(
    None, "--cursor", help="The next_cursor of the previous page; repeat the same filters."
)
FORMAT_OPTION = typer.Option(
    OutputFormat.JSON, "--format", help="json (default, for programs) or table (for people)."
)


class RangeOptions(BaseModel):
    """A time range: a relative window or an exact start and end.

    Attributes:
        window: Relative window ending now, or ``None`` for the route's default.
        start: Exact inclusive start (RFC 3339 with a zone).
        end: Exact exclusive end (RFC 3339 with a zone).
    """

    model_config = ConfigDict(frozen=True)

    window: Window | None = None
    start: str | None = None
    end: str | None = None

    def query(self) -> dict[str, QueryValue | None]:
        """Return the range as API query parameters.

        Raises:
            typer.BadParameter: ``--window`` is combined with an exact range, or only one
                exact bound is given.
        """
        if self.window is not None and (self.start or self.end):
            raise typer.BadParameter("use either --window or --start/--end, not both")
        if bool(self.start) != bool(self.end):
            raise typer.BadParameter("--start and --end go together")
        return {
            "window": self.window.value if self.window is not None else None,
            "start": self.start,
            "end": self.end,
        }


class RequestFilters(BaseModel):
    """The API's request filters, shared by every org-wide list and search.

    Attributes:
        models: Model slugs, matched as any of them.
        providers: Serving providers, matched as any of them.
        keys: API key ids, matched as any of them.
        end_users: End-user labels, matched as any of them.
        statuses: Request statuses, matched as any of them.
        failure_classes: Error classes, matched as any of them.
        session: One session id.
        trace_id: One trace id.
        path: Step path prefix.
        lane: Paying lane.
        tags: Request tags as ``key:value``; each is its own parameter.
        check: Check (trace tag) id that flagged the request.
        check_label: ``<check id>:<label>`` a check applied.
        check_scores: ``<check id>:<min>:<max>`` score ranges; each is its own parameter.
        tools: Paid tool keys, matched as any of them.
        countries: ISO country codes, matched as any of them.
        excludes: ``field:value`` exclusions; each is its own parameter.
        cost_min: Minimum all-in cost in nano-USD.
        cost_max: Maximum all-in cost in nano-USD.
        latency_min: Minimum latency in milliseconds.
        latency_max: Maximum latency in milliseconds.
        ttft_min: Minimum time to first token in milliseconds.
        ttft_max: Maximum time to first token in milliseconds.
        tokens_min: Minimum input plus output tokens.
        tokens_max: Maximum input plus output tokens.
        params: Extra ``NAME=VALUE`` parameters passed through unchanged.
    """

    model_config = ConfigDict(frozen=True)

    models: list[str] = []
    providers: list[str] = []
    keys: list[str] = []
    end_users: list[str] = []
    statuses: list[str] = []
    failure_classes: list[str] = []
    session: str | None = None
    trace_id: str | None = None
    path: str | None = None
    lane: Lane | None = None
    tags: list[str] = []
    check: str | None = None
    check_label: str | None = None
    check_scores: list[str] = []
    tools: list[str] = []
    countries: list[str] = []
    excludes: list[str] = []
    cost_min: int | None = None
    cost_max: int | None = None
    latency_min: int | None = None
    latency_max: int | None = None
    ttft_min: int | None = None
    ttft_max: int | None = None
    tokens_min: int | None = None
    tokens_max: int | None = None
    params: list[str] = []

    def query(self) -> dict[str, QueryValue | None]:
        """Return the filters as API query parameters.

        Raises:
            typer.BadParameter: A ``--param`` value is not ``NAME=VALUE``.
        """

        def joined(values: list[str]) -> str | None:
            """Join a multi-value option the way the API reads a list."""
            return ",".join(values) if values else None

        query: dict[str, QueryValue | None] = {
            "model": joined(self.models),
            "provider": joined(self.providers),
            "api_key_id": joined(self.keys),
            "end_user": joined(self.end_users),
            "status": joined(self.statuses),
            "failure_class": joined(self.failure_classes),
            "session": self.session,
            "trace_id": self.trace_id,
            "path": self.path,
            "lane": self.lane.value if self.lane is not None else None,
            "tag": self.tags or None,
            "tag_fired": self.check,
            "tag_label": self.check_label,
            "tag_score": self.check_scores or None,
            "tool": joined(self.tools),
            "country": joined(self.countries),
            "exclude": self.excludes or None,
            "cost_min": self.cost_min,
            "cost_max": self.cost_max,
            "latency_min": self.latency_min,
            "latency_max": self.latency_max,
            "ttft_min": self.ttft_min,
            "ttft_max": self.ttft_max,
            "tokens_min": self.tokens_min,
            "tokens_max": self.tokens_max,
        }
        for raw in self.params:
            name, separator, value = raw.partition("=")
            if not separator or not name.strip():
                raise typer.BadParameter(f"--param {raw!r} must be NAME=VALUE")
            existing = query.get(name.strip())
            match existing:
                case None:
                    query[name.strip()] = value
                case str() | int():
                    query[name.strip()] = [str(existing), value]
                case _:
                    query[name.strip()] = [*existing, value]
        return query


def page_query(
    *, limit: int | None, cursor: str | None, sort: str | None = None, direction: Direction | None
) -> Query:
    """Return paging and sort parameters, leaving unset ones to the API's defaults.

    Args:
        limit: Rows per page.
        cursor: ``next_cursor`` of the previous page.
        sort: Sort key the route accepts.
        direction: Sort direction.

    Returns:
        Query parameters; ``None`` values are not sent.
    """
    return {
        "limit": limit,
        "cursor": cursor,
        "sort": sort,
        "dir": direction.value if direction is not None else None,
    }
