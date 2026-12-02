"""End-to-end tests of ``exp traces`` against a fake Platform API on loopback.

The fake server speaks the documented routes and records every request, so these tests
cover the whole path: credential reuse, the org lookup, query parameters, cursors, the
nested tree output, retries, and exit statuses.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from typer.testing import CliRunner

from exp.cli.app import app
from exp.cli.providers.experiential_cloud import SETUP_PICKER_NAME, hosted_credential_binding
from exp.cli.traces import client as client_module
from exp.common.auth import ProviderAuthStore

ORG = "3f6c2a1e-8b7d-4c2a-9e51-6a0d4b2f7c10"
TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"
TREE = {
    "trace_id": TRACE,
    "session_id": "run-42",
    "t0": "2026-11-18T14:20:01Z",
    "node_count": 3,
    "truncated": False,
    "roots": [
        {
            "id": "agent-1",
            "kind": "agent",
            "name": "support-agent",
            "status": "completed",
            "start_ms": 0,
            "duration_ms": 900,
            "children": [
                {
                    "id": "req_1",
                    "kind": "request",
                    "status": "completed",
                    "model": "gpt-6-luna",
                    "start_ms": 5,
                    "duration_ms": 400,
                    "credits": 0.12,
                    "children": [
                        {
                            "id": "t-1",
                            "kind": "tool",
                            "name": "lookup_order",
                            "status": "completed",
                            "start_ms": 410,
                            "duration_ms": 30,
                            "inferred": True,
                        }
                    ],
                }
            ],
        }
    ],
}
REQUEST_ROW: dict[str, object] = {
    "request_id": "req_1",
    "model": "gpt-6-luna",
    "status": "completed",
}


@dataclass
class FakePlatform:
    """A loopback Platform API answering the routes ``exp traces`` reads.

    Attributes:
        url: Gateway-style ``/v1`` URL to put in ``EXP_GATEWAY_URL``.
        seen: ``(path, query, authorization)`` for every request, in order.
        throttle_next: How many upcoming org-scoped reads answer 429 first.
    """

    url: str = ""
    seen: list[tuple[str, dict[str, list[str]], str]] = field(default_factory=list)
    throttle_next: int = 0

    def answer(
        self, path: str, query: dict[str, list[str]], authorization: str
    ) -> tuple[int, str, str]:
        """Return ``(status, content type, body)`` for one request."""
        json_type = "application/json"
        if authorization not in {"Bearer xpl_saved", "Bearer xpl_env"}:
            body = {"error": "Invalid API key", "code": "invalid_api_key"}
            return 401, json_type, json.dumps(body)
        if path == "/api/whoami":
            return 200, json_type, json.dumps({"org_id": ORG, "org_slug": "acme"})
        if self.throttle_next:
            self.throttle_next -= 1
            body = {"error": "Too many reads", "code": "rate_limited"}
            return 429, json_type, json.dumps(body)
        base = f"/api/orgs/{ORG}"
        if path == f"{base}/traces":
            if query.get("cursor") == ["page-2"]:
                page = {"traces": [{"trace_id": "t2"}], "next_cursor": None}
            else:
                page = {"traces": [{"trace_id": TRACE, "name": "x"}], "next_cursor": "page-2"}
            return 200, json_type, json.dumps(page)
        if path == f"{base}/traces/{TRACE}/tree":
            return 200, json_type, json.dumps(TREE)
        if path.startswith(f"{base}/traces/"):
            body = {"error": "Trace not found: nope", "code": "trace_not_found"}
            return 404, json_type, json.dumps(body)
        if path == f"{base}/sessions/run-42":
            detail = {
                "session": {"session_id": "run-42", "request_count": 1},
                "prev_session_id": "run-41",
                "next_session_id": None,
            }
            return 200, json_type, json.dumps(detail)
        if path == f"{base}/sessions/run-42/tree":
            session_tree = {key: value for key, value in TREE.items() if key != "trace_id"}
            return 200, json_type, json.dumps(session_tree)
        if path == f"{base}/sessions/run-42/requests":
            return 200, json_type, json.dumps({"requests": [REQUEST_ROW], "next_cursor": "s2"})
        if path == f"{base}/usage/requests":
            page = {"requests": [REQUEST_ROW], "next_cursor": None, "total": 1}
            return 200, json_type, json.dumps(page)
        if path == f"{base}/usage/requests/req_1":
            row = dict(REQUEST_ROW)
            if query.get("include_body") == ["true"]:
                row["body"] = {"messages": [{"role": "user", "content": "hi"}]}
            return 200, json_type, json.dumps(row)
        if path == f"{base}/requests/search":
            hit = {"request": REQUEST_ROW, "snippets": [{"field": "error", "text": "timeout"}]}
            return 200, json_type, json.dumps({"hits": [hit], "next_cursor": None})
        return 404, json_type, json.dumps({"error": f"no route {path}"})


@pytest.fixture
def platform() -> Iterator[FakePlatform]:
    """Serve one fake Platform API on an ephemeral loopback port."""
    fake = FakePlatform()

    class Handler(BaseHTTPRequestHandler):
        """Route each GET to the fake platform."""

        def do_GET(self) -> None:  # noqa: N802 - http.server contract
            """Answer one GET and record it."""
            parsed = urlparse(self.path)
            query = parse_qs(parsed.query)
            authorization = self.headers.get("Authorization", "")
            fake.seen.append((parsed.path, query, authorization))
            status, content_type, body = fake.answer(parsed.path, query, authorization)
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            if status == 429:
                self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            """Keep test output quiet."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fake.url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        yield fake
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def signed_in(
    platform: FakePlatform, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> FakePlatform:
    """Save an ``exp login`` credential for the fake origin in an isolated data directory."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("EXP_GATEWAY_URL", platform.url)
    monkeypatch.delenv("EXPLABS_API_KEY", raising=False)
    environment = {"EXP_GATEWAY_URL": platform.url}
    ProviderAuthStore().put(
        SETUP_PICKER_NAME, "xpl_saved", binding=hosted_credential_binding(environment)
    )
    monkeypatch.setattr(client_module.time, "sleep", lambda _seconds: None)
    return platform


def _run(*argv: str) -> tuple[int, str, str]:
    """Invoke ``exp traces ...`` and return the exit code, stdout and stderr."""
    result = CliRunner().invoke(app, ["traces", *argv])
    return result.exit_code, result.stdout, result.stderr


def test_list_uses_the_saved_login_and_prints_the_next_cursor(signed_in: FakePlatform) -> None:
    """The ``exp login`` key reaches the API, and the page names its next cursor."""
    code, out, _ = _run("list", "--window", "7d", "--model", "a", "--model", "b", "--limit", "1")
    assert code == 0
    assert json.loads(out) == {
        "traces": [{"trace_id": TRACE, "name": "x"}],
        "next_cursor": "page-2",
    }
    whoami, listing = signed_in.seen
    assert whoami[0] == "/api/whoami"
    assert listing[1] == {"window": ["7d"], "model": ["a,b"], "limit": ["1"]}
    assert listing[2] == "Bearer xpl_saved"


def test_cursor_reads_the_next_page(signed_in: FakePlatform) -> None:
    """Sending the printed cursor returns the following page and a null cursor."""
    code, out, _ = _run("list", "--cursor", "page-2")
    assert code == 0
    assert json.loads(out) == {"traces": [{"trace_id": "t2"}], "next_cursor": None}


def test_get_prints_the_span_tree_nested(signed_in: FakePlatform) -> None:
    """A trace prints the API's nested span tree unchanged, read from the tree route."""
    code, out, _ = _run("get", TRACE, "--window", "7d")
    assert code == 0
    assert json.loads(out) == TREE
    assert signed_in.seen[-1][:2] == (f"/api/orgs/{ORG}/traces/{TRACE}/tree", {"window": ["7d"]})


def test_session_get_prints_its_tree_then_totals(signed_in: FakePlatform) -> None:
    """A session prints its nested tree plus totals and neighbors."""
    code, out, _ = _run("sessions", "get", "run-42")
    assert code == 0
    document = json.loads(out)
    assert document["session_id"] == "run-42"
    assert document["roots"][0]["children"][0]["id"] == "req_1"
    assert document["session"] == {"session_id": "run-42", "request_count": 1}
    assert document["prev_session_id"] == "run-41"


def test_requests_print_flat_and_the_body_on_request(signed_in: FakePlatform) -> None:
    """Request rows are flat; ``--body`` asks for the stored content."""
    code, out, _ = _run("requests", "list", "--status", "failed", "--preview")
    assert code == 0
    assert json.loads(out)["requests"] == [REQUEST_ROW]
    assert signed_in.seen[-1][1] == {"status": ["failed"], "preview": ["1"], "dir": ["desc"]}
    code, out, _ = _run("requests", "get", "req_1", "--body")
    assert code == 0
    assert json.loads(out)["body"]["messages"][0]["content"] == "hi"


def test_session_requests_print_flat_rows_with_a_cursor(signed_in: FakePlatform) -> None:
    """A session's requests are flat rows plus the next cursor."""
    code, out, _ = _run("sessions", "requests", "run-42", "--limit", "10")
    assert code == 0
    assert json.loads(out) == {"requests": [REQUEST_ROW], "next_cursor": "s2"}
    assert signed_in.seen[-1][1] == {"limit": ["10"]}


def test_requests_search_sends_the_text_and_filters(signed_in: FakePlatform) -> None:
    """Search sends ``q`` with the request filters and prints hits."""
    code, out, _ = _run("requests", "search", "timeout", "--tag", "env:prod", "--tag", "team:a")
    assert code == 0
    assert json.loads(out)["hits"][0]["snippets"][0]["text"] == "timeout"
    assert signed_in.seen[-1][1] == {"q": ["timeout"], "tag": ["env:prod", "team:a"]}


def test_a_rate_limited_read_is_retried_once(signed_in: FakePlatform) -> None:
    """One 429 is waited out; a second in a row exits 5 with the API's sentence."""
    signed_in.throttle_next = 1
    code, out, _ = _run("requests", "list")
    assert code == 0
    assert json.loads(out)["total"] == 1
    signed_in.throttle_next = 2
    code, out, err = _run("requests", "list")
    assert code == 5
    assert out == ""
    assert "Too many reads (HTTP 429, code rate_limited)" in err


def test_an_api_refusal_exits_one_with_its_message(signed_in: FakePlatform) -> None:
    """A 404 prints the API's message and code to stderr and exits 3."""
    code, out, err = _run("get", "nope")
    assert code == 3
    assert out == ""
    assert "Trace not found: nope (HTTP 404, code trace_not_found)" in err


def test_without_a_login_the_command_says_how_to_sign_in(
    platform: FakePlatform, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No saved key and no environment key exits 4 naming ``exp login``."""
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "empty"))
    monkeypatch.setenv("EXP_GATEWAY_URL", platform.url)
    monkeypatch.delenv("EXPLABS_API_KEY", raising=False)
    code, _, err = _run("list")
    assert code == 4
    assert "Run `exp login`" in err
    assert platform.seen == []


def test_invalid_usage_exits_two_before_any_read(signed_in: FakePlatform) -> None:
    """Combining a window with an exact range is a usage error."""
    code, _, err = _run("list", "--window", "7d", "--start", "2026-11-01T00:00:00Z")
    assert code == 2
    assert "either --window or --start/--end" in err
    assert signed_in.seen == []


def test_table_format_renders_rows_and_the_tree(signed_in: FakePlatform) -> None:
    """``--format table`` prints people-readable rows and an indented tree."""
    code, out, _ = _run("list", "--format", "table")
    assert code == 0
    assert "Next cursor: page-2" in out
    code, out, _ = _run("get", TRACE, "--format", "table")
    assert code == 0
    assert "    tool  lookup_order" in out


def test_the_environment_key_wins_and_a_refused_key_exits_four(
    signed_in: FakePlatform, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``EXPLABS_API_KEY`` overrides the saved login; a refused key exits 4 with a hint."""
    monkeypatch.setenv("EXPLABS_API_KEY", "xpl_env")
    code, _, _ = _run("list")
    assert code == 0
    assert signed_in.seen[-1][2] == "Bearer xpl_env"
    monkeypatch.setenv("EXPLABS_API_KEY", "xpl_revoked")
    code, _, err = _run("list")
    assert code == 4
    assert "Invalid API key (HTTP 401, code invalid_api_key)" in err
    assert "Run `exp login`" in err
