"""Tests for the public trace API client: auth, paging, NDJSON, errors and retries."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime

import httpx
import pytest

from exp.cli.traces.client import (
    MAX_RETRY_WAIT_SECONDS,
    PlatformApiError,
    TracesApiClient,
    retry_after_seconds,
)

ORG = "3f6c2a1e-8b7d-4c2a-9e51-6a0d4b2f7c10"

type Handler = Callable[[httpx.Request], httpx.Response]


def _client(handler: Handler, sleeps: list[float], *, max_retries: int = 4) -> TracesApiClient:
    """Return a client whose transport answers from ``handler`` and records waits."""
    return TracesApiClient(
        "https://api.example.test/",
        "xpl_test",
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        max_retries=max_retries,
    )


def _whoami_then(handler: Handler) -> Handler:
    """Answer ``/api/whoami`` with the test org and delegate every other path."""

    def respond(request: httpx.Request) -> httpx.Response:
        """Serve whoami or delegate."""
        if request.url.path == "/api/whoami":
            return httpx.Response(200, json={"org_id": ORG, "org_slug": "acme"})
        return handler(request)

    return respond


def test_every_read_sends_the_bearer_key_and_resolves_the_org_once() -> None:
    """The key goes as a bearer token and whoami runs once per client."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the request and answer an empty trace page."""
        seen.append(request)
        if request.url.path == "/api/whoami":
            return httpx.Response(200, json={"org_id": ORG})
        return httpx.Response(200, json={"traces": [], "next_cursor": None})

    client = _client(handler, [])
    client.list_traces({})
    client.list_traces({})
    assert [r.url.path for r in seen] == [
        "/api/whoami",
        f"/api/orgs/{ORG}/traces",
        f"/api/orgs/{ORG}/traces",
    ]
    assert all(r.headers["Authorization"] == "Bearer xpl_test" for r in seen)


def test_query_lists_repeat_and_none_values_are_not_sent() -> None:
    """Repeatable parameters go once per value; unset ones are omitted."""
    captured: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Capture the URL."""
        captured.append(request.url)
        return httpx.Response(200, json={"requests": [], "next_cursor": None})

    _client(_whoami_then(handler), []).list_requests(
        {"model": "a,b", "tag": ["env:prod", "team:*"], "cursor": None, "limit": 5}
    )
    params = captured[0].params
    assert params.get_list("tag") == ["env:prod", "team:*"]
    assert params["model"] == "a,b"
    assert params["limit"] == "5"
    assert "cursor" not in params


def test_a_page_lifts_rows_cursor_and_total() -> None:
    """A page carries its rows, a non-empty next cursor, and the total."""

    def handler(_request: httpx.Request) -> httpx.Response:
        """Answer one session page."""
        return httpx.Response(
            200, json={"sessions": [{"session_id": "run-42"}], "next_cursor": "c2", "total": 9}
        )

    page = _client(_whoami_then(handler), []).list_sessions({})
    assert page.items == [{"session_id": "run-42"}]
    assert page.next_cursor == "c2"
    assert page.total == 9


def test_a_page_without_its_row_list_is_an_error() -> None:
    """A body missing the documented list fails loudly instead of printing nothing."""

    def handler(_request: httpx.Request) -> httpx.Response:
        """Answer a body without ``traces``."""
        return httpx.Response(200, json={"next_cursor": None})

    with pytest.raises(PlatformApiError, match="'traces'"):
        _client(_whoami_then(handler), []).list_traces({})


def test_path_segments_are_percent_encoded() -> None:
    """A session id with a slash cannot escape its path segment."""
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the raw path."""
        paths.append(request.url.raw_path.decode())
        return httpx.Response(200, json={"session": {}})

    _client(_whoami_then(handler), []).get_session("a/b c")
    assert paths == [f"/api/orgs/{ORG}/sessions/a%2Fb%20c"]


def test_tree_routes_return_the_span_tree_and_reject_other_shapes() -> None:
    """``.../tree`` answers one SpanTree; a body without ``roots`` is refused."""
    paths: list[str] = []
    tree = {"trace_id": "t", "node_count": 0, "truncated": False, "roots": []}

    def handler(request: httpx.Request) -> httpx.Response:
        """Answer a span tree and record the path."""
        paths.append(request.url.path)
        return httpx.Response(200, json=tree)

    client = _client(_whoami_then(handler), [])
    assert client.trace_tree("t", {"window": "7d"}) == tree
    assert client.session_tree("run-42") == tree
    assert paths == [f"/api/orgs/{ORG}/traces/t/tree", f"/api/orgs/{ORG}/sessions/run-42/tree"]

    def bad(_request: httpx.Request) -> httpx.Response:
        """Answer an object without roots."""
        return httpx.Response(200, json={"trace_id": "t"})

    with pytest.raises(PlatformApiError, match="'roots'"):
        _client(_whoami_then(bad), []).trace_tree("t", {})


def test_get_request_asks_for_the_body_only_when_requested() -> None:
    """``include_body=true`` is sent only for ``include_body=True``."""
    urls: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the URL and answer one request."""
        urls.append(request.url)
        return httpx.Response(200, json={"request_id": "req_1"})

    client = _client(_whoami_then(handler), [])
    client.get_request("req_1")
    client.get_request("req_1", include_body=True)
    assert "include_body" not in urls[0].params
    assert urls[1].params["include_body"] == "true"


def test_rate_limit_waits_for_retry_after_then_succeeds() -> None:
    """A 429 is retried after exactly the server's Retry-After."""
    answers = iter(
        [
            httpx.Response(
                429,
                json={"error": "Too many reads", "code": "rate_limited"},
                headers={"Retry-After": "2"},
            ),
            httpx.Response(200, json={"traces": [{"trace_id": "t"}], "next_cursor": None}),
        ]
    )
    sleeps: list[float] = []
    page = _client(_whoami_then(lambda _r: next(answers)), sleeps).list_traces({})
    assert sleeps == [2.0]
    assert page.items == [{"trace_id": "t"}]


def test_unavailable_without_retry_after_backs_off_exponentially() -> None:
    """A 503 without Retry-After waits about 1 s, then about 2 s."""
    answers = iter(
        [
            httpx.Response(503, json={"error": "busy", "code": "trace_store_error"}),
            httpx.Response(503, json={"error": "busy", "code": "trace_store_error"}),
            httpx.Response(200, json={"traces": [], "next_cursor": None}),
        ]
    )
    sleeps: list[float] = []
    _client(_whoami_then(lambda _r: next(answers)), sleeps).list_traces({})
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] <= 1.5
    assert 2.0 <= sleeps[1] <= 3.0


def test_a_rate_limit_is_retried_once_then_surfaces() -> None:
    """The API's contract: wait Retry-After, retry once, then fail with the refusal."""
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        """Always rate limit."""
        calls.append(1)
        return httpx.Response(
            429,
            json={"error": "Too many reads", "code": "rate_limited"},
            headers={"Retry-After": "0"},
        )

    sleeps: list[float] = []
    with pytest.raises(PlatformApiError) as raised:
        _client(_whoami_then(handler), sleeps).list_requests({})
    assert len(calls) == 2
    assert sleeps == [0.0]
    assert raised.value.status == 429
    assert raised.value.code == "rate_limited"
    assert raised.value.describe() == "Too many reads (HTTP 429, code rate_limited)"


def test_permanent_unavailability_and_long_waits_are_not_retried() -> None:
    """``search_unavailable`` and a Retry-After past the cap fail at once."""
    sleeps: list[float] = []

    def unavailable(_request: httpx.Request) -> httpx.Response:
        """Search is not deployed."""
        return httpx.Response(
            503, json={"error": "Search is not available", "code": "search_unavailable"}
        )

    with pytest.raises(PlatformApiError, match="Search is not available"):
        _client(_whoami_then(unavailable), sleeps).search_requests({"q": "x"})

    def long_wait(_request: httpx.Request) -> httpx.Response:
        """Ask for a wait past the client's cap."""
        wait = str(int(MAX_RETRY_WAIT_SECONDS) + 1)
        return httpx.Response(429, json={"error": "slow down"}, headers={"Retry-After": wait})

    with pytest.raises(PlatformApiError, match="slow down"):
        _client(_whoami_then(long_wait), sleeps).list_traces({})
    assert sleeps == []


def test_unavailability_retries_stop_at_their_budget() -> None:
    """Transient 503s are retried up to ``max_retries`` and then surface."""
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        """Always answer the store as unavailable."""
        calls.append(1)
        return httpx.Response(503, json={"error": "busy", "code": "trace_store_error"})

    sleeps: list[float] = []
    with pytest.raises(PlatformApiError, match="busy"):
        _client(_whoami_then(handler), sleeps, max_retries=2).list_traces({})
    assert len(calls) == 3
    assert len(sleeps) == 2


def test_client_errors_are_not_retried_and_keep_the_envelope() -> None:
    """A 404 surfaces at once with the envelope's message and code."""
    sleeps: list[float] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        """Answer an unknown trace."""
        return httpx.Response(
            404, json={"error": "Trace not found: abc", "code": "trace_not_found"}
        )

    with pytest.raises(PlatformApiError) as raised:
        _client(_whoami_then(handler), sleeps).trace_tree("abc", {})
    assert sleeps == []
    assert (raised.value.status, raised.value.code) == (404, "trace_not_found")


def test_a_non_json_error_body_still_explains_itself() -> None:
    """An HTML or empty error body becomes a message with the status."""

    def handler(_request: httpx.Request) -> httpx.Response:
        """Answer a gateway HTML error."""
        return httpx.Response(502, text="<html>Bad gateway</html>")

    with pytest.raises(PlatformApiError) as raised:
        _client(handler, []).whoami()
    assert raised.value.status == 502
    assert "Bad gateway" in raised.value.message


def test_connection_failures_retry_then_report_the_origin() -> None:
    """A transport error is retried; the final error names the API origin."""
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Refuse every connection."""
        calls.append(1)
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(PlatformApiError, match="could not reach https://api.example.test"):
        _client(handler, [], max_retries=1).whoami()
    assert len(calls) == 2


def test_whoami_without_org_id_is_an_error() -> None:
    """A whoami answer without ``org_id`` cannot scope any read."""

    def handler(_request: httpx.Request) -> httpx.Response:
        """Answer whoami without an org."""
        return httpx.Response(200, json={"org_slug": "acme"})

    with pytest.raises(PlatformApiError, match="org_id"):
        _client(handler, []).list_traces({})


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        (None, None),
        ("", None),
        ("3", 3.0),
        ("1.5", 1.5),
        ("-4", 0.0),
        ("Wed, 02 Dec 2026 10:00:05 GMT", 5.0),
        ("Wed, 02 Dec 2026 09:59:00 GMT", 0.0),
        ("soon", None),
    ],
)
def test_retry_after_reads_seconds_and_http_dates(
    header: str | None, expected: float | None
) -> None:
    """Retry-After is read as delay seconds or an HTTP date, never negative."""
    now = datetime(2026, 12, 2, 10, 0, 0, tzinfo=UTC)
    assert retry_after_seconds(header, now=now) == expected


def test_json_body_that_is_not_an_object_is_refused() -> None:
    """A JSON array body is not a page."""

    def handler(_request: httpx.Request) -> httpx.Response:
        """Answer a list."""
        return httpx.Response(200, content=json.dumps([1]).encode())

    with pytest.raises(PlatformApiError, match="not an object"):
        _client(handler, []).whoami()
