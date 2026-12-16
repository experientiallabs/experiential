"""Exercise the full command through the real native gateway with loopback providers."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from exp.build.analyze import service
from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.tests.support import chat_response
from exp.build.prepare import service as preparation
from exp.cli.app import app
from exp.common.core.artifacts import ArtifactInput
from exp.common.project import ProjectStore
from exp.runtime.gateway.lifecycle import load_gateway_components
from exp.runtime.gateway.native_bridge import NativeControlPlane
from exp.runtime.gateway.tests.mandatory_guardrails_paths_test import _serving
from exp.runtime.gateway.tests.native_json_object_test import _frame
from exp.runtime.models.gateway_local_test import _configure
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.typesafe import TypeSafeClient


@contextmanager
def native_models(
    root: Path, patch: pytest.MonkeyPatch, actions: list[str]
) -> Iterator[tuple[str, str]]:
    """Run two real gateway aliases serving controlled, local upstream responses."""

    class Provider(BaseHTTPRequestHandler):
        """Record native gateway dispatches and supply bounded evidence."""

        def do_POST(self) -> None:  # noqa: N802
            """Serve JSON SystemOne answers or the provider's chat event stream."""
            data = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if self.path == "/v1/systemone":
                actions.append("decision")
                probability = 0.95 if "refund" in str(data["state"]).lower() else 0.05
                raw = json.dumps(
                    {
                        "model": "decision-model",
                        "answers": {
                            q: {"type": "noul", "noul": probability} for q in data["questions"]
                        },
                        "usage": {"input_tokens": 160, "output_tokens": 2},
                    }
                ).encode()
                media = "application/json"
            elif self.path == "/v1/chat/completions":
                body = json.loads(data["messages"][-1]["content"])
                actions.append(body.get("operation", body.get("purpose", "deduplicate")))
                answer = json.dumps(chat_response(body))
                raw = (
                    _frame(
                        {
                            "choices": [
                                {"index": 0, "delta": {"content": answer}, "finish_reason": "stop"}
                            ]
                        }
                    )
                    + _frame(
                        {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 60}}
                    )
                    + b"data: [DONE]\n\n"
                )
                media = "text/event-stream"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", media)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            """Keep fixture wire logs private."""

    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            _, key = _configure(root, port=port)
            original = TypeSafeClient.gateway_wire_profile

            def profile(self: TypeSafeClient) -> GatewayWireProfile:
                """Adapt the local fixture server to plain HTTP for this test only."""
                existing = original(self)
                assert existing.url == f"https://127.0.0.1:{port}/v1/systemone"
                url = f"http://127.0.0.1:{port}/v1/systemone"
                return replace(existing, url=url, decisions_url=url)

            patch.setattr(TypeSafeClient, "gateway_wire_profile", profile)
            components = load_gateway_components(
                root, environment={"TEST_PROVIDER_KEY": "fake-local"}
            )
            with closing(NativeControlPlane(components)) as control, _serving(control) as url:
                yield url, key
        finally:
            server.shutdown()
            thread.join()


def _reference(output: str) -> ArtifactInput:
    """Read the exact issued completion marker even when Rich wraps its digest."""
    match = re.search(r"Checkpoint:\s*([\w-]+)\s+sha256:\s*([a-f0-9\s]{64,67})", output)
    assert match, output
    return ArtifactInput(artifact_id=match[1], sha256="".join(match[2].split())[:64])


def test_prepare_analyze_restore_through_native_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify consent, all discovery roles, typed evidence, gateway accounting and portability."""
    monkeypatch.setattr(service, "installed_execution_revision", lambda: "test-producer")
    monkeypatch.setattr(preparation, "installed_execution_revision", lambda: "test-producer")
    monkeypatch.delenv("EXP_GATEWAY_KEY", raising=False)
    runner = CliRunner()
    root = tmp_path / "root"
    source = tmp_path / "chat.jsonl"
    source.write_text(
        "".join(
            json.dumps(
                {
                    "id": f"r{i}",
                    "messages": [
                        {
                            "role": "user",
                            "content": f"{'Refund order' if i % 2 else 'Book room'} number {i}.",
                        }
                    ],
                }
            )
            + "\n"
            for i in range(8)
        )
    )
    prepared = runner.invoke(
        app,
        [
            "build",
            "prepare",
            "demo",
            "--root",
            str(root),
            "--source",
            "chat-json",
            "--traces",
            str(source),
        ],
    )
    assert prepared.exit_code == 0, prepared.output
    upstream = _reference(prepared.output)
    source.unlink()
    calls: list[str] = []
    config = tmp_path / "analysis.toml"
    bundle = tmp_path / "transfer.json"
    args = [
        "build",
        "analyze",
        "demo",
        "--root",
        str(root),
        "--input",
        upstream.artifact_id + "@" + upstream.sha256,
        "--config",
        str(config),
        "--bundle-out",
        str(bundle),
    ]
    with native_models(root, monkeypatch, calls) as (url, key):
        config.write_text(f"""llm_model = "coding"
decision_model = "decision"
[gateway]
base_url = "{url}/v1"
[tagging]
author_size = 8
pilot_size = 8
environment_limit = 4
shared_error_limit = 4
family_error_limit = 4
[review]
batch_size = 3
""")
        before = ProjectStore(root, "demo").artifacts.list_ids()
        dry = runner.invoke(app, [*args, "--dry-run"])
        assert dry.exit_code == 0, dry.output
        assert "discovery.author" in dry.output and "Requests: 8" in dry.output
        assert not calls and not bundle.exists()
        assert before == ProjectStore(root, "demo").artifacts.list_ids()
        monkeypatch.setenv("EXP_GATEWAY_KEY", key)
        result = runner.invoke(app, [*args, "--yes"])
        assert result.exit_code == 0, (result.output, repr(result.exception), calls)
        ref = _reference(result.output)
        assert {
            "decision",
            "environment",
            "error",
            "draft",
            "review",
            "reconcile",
            "deduplicate",
        } <= set(calls)
        assert calls.count("review") == 3
        complete = load_analyzed_corpus(ProjectStore(root, "demo"), ref)
        assert complete.report.requests == complete.report.assigned == 8
        assert complete.report.shared_questions == 1
        assert list(complete.report.family_questions.values()) == [1]
        assert complete.report.spent_usd > 0
        assert sum(complete.report.spend_by_alias.values()) == pytest.approx(
            complete.report.spent_usd
        )
        assert complete.report.family_revisions == {
            family.family_id: family.revision for family in complete.result.review.families
        }
        assert complete.report.selection_reasons["kept"] >= 3
        assert complete.binding.upstream == upstream
        assert key not in bundle.read_text()
        assert "Refund order" not in result.output
        done = calls.copy()
        monkeypatch.delenv("EXP_GATEWAY_KEY")
        again = runner.invoke(app, args)
        assert again.exit_code == 0, again.output
        assert "exact completed checkpoint" in again.output and _reference(again.output) == ref
        assert done == calls
    config.unlink()
    root.rename(tmp_path / "unavailable")
    restored = tmp_path / "fresh"
    restore_args = ["build", "analyze", "copy", "--root", str(restored), "--restore", str(bundle)]
    preview = runner.invoke(app, [*restore_args, "--dry-run"])
    assert preview.exit_code == 0 and not restored.exists()
    outcome = runner.invoke(app, restore_args)
    assert outcome.exit_code == 0, outcome.output
    assert _reference(outcome.output) == ref
    assert load_analyzed_corpus(ProjectStore(restored, "copy"), ref) == complete
