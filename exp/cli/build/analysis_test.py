"""Exercise the full command through the real native gateway with loopback providers."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from typer.testing import CliRunner

from exp.build.analyze import service
from exp.build.analyze.artifacts import load_analyzed_corpus
from exp.build.analyze.tests.support import tool
from exp.build.prepare import service as preparation
from exp.build.sample.authoring.contracts_test import proposal
from exp.cli.app import app
from exp.common.core.artifacts import ArtifactInput
from exp.common.models import GatewayDeploymentCapabilities, GatewayTokenPrices, ModelCapabilities
from exp.common.project import ProjectStore
from exp.runtime.gateway.catalog_authority import upsert_singleton_deployment
from exp.runtime.gateway.lifecycle import load_gateway_components
from exp.runtime.gateway.lifecycle_test import _configured_gateway
from exp.runtime.gateway.native_bridge import NativeControlPlane
from exp.runtime.gateway.tests.mandatory_guardrails_paths_test import _serving


@contextmanager
def native_models(root: Path, actions: list[str]) -> Iterator[tuple[str, str]]:
    """Run a native gateway with controlled embedding and authoring responses."""

    class Provider(BaseHTTPRequestHandler):
        """Record native gateway dispatches and supply bounded evidence."""

        def do_POST(self) -> None:  # noqa: N802
            """Serve local vectors and schema-constrained Sample decisions."""
            data = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if self.path == "/v1/embeddings":
                actions.append("embed")
                assert "lookup" in str(data["input"])
                assert "number" not in str(data["input"])
                raw = json.dumps(
                    {
                        "model": data["model"],
                        "object": "list",
                        "data": [{"index": 0, "object": "embedding", "embedding": [1.0, 0.0]}],
                        "usage": {"prompt_tokens": 20, "total_tokens": 20},
                    }
                ).encode()
                media = "application/json"
            elif self.path == "/v1/chat/completions":
                actions.append("author")
                assert data["response_format"]["json_schema"]["strict"] is True
                base = {
                    "id": "chatcmpl-author",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": data["model"],
                }
                frames = [
                    {
                        **base,
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": None,
                                "delta": {
                                    "role": "assistant",
                                    "content": proposal().model_dump_json(),
                                },
                            }
                        ],
                    },
                    {**base, "choices": [{"index": 0, "finish_reason": "stop", "delta": {}}]},
                    {
                        **base,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 30,
                            "total_tokens": 130,
                        },
                    },
                ]
                raw = b"".join(f"data: {json.dumps(frame)}\n\n".encode() for frame in frames)
                raw += b"data: [DONE]\n\n"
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
            manager, key = _configured_gateway(
                root,
                base_url=f"http://127.0.0.1:{port}/v1",
                capabilities=ModelCapabilities(
                    context_window_tokens=65536,
                    maximum_output_tokens=8192,
                    supports_structured_output=True,
                ),
                gateway_capabilities=GatewayDeploymentCapabilities(
                    supports_structured_text=True, supports_streaming=True
                ),
                prices=GatewayTokenPrices(
                    input_nano_usd_per_million_tokens=1_000_000_000,
                    cached_input_nano_usd_per_million_tokens=750_000_000,
                    cache_creation_input_nano_usd_per_million_tokens=2_000_000_000,
                    cache_creation_1h_input_nano_usd_per_million_tokens=3_000_000_000,
                    reasoning_nano_usd_per_million_tokens=4_000_000_000,
                    output_nano_usd_per_million_tokens=2_000_000_000,
                ),
            )
            normalized, snapshot, _changed = upsert_singleton_deployment(
                root,
                deployment_alias="embedder",
                connection_name="provider-main",
                provider_model="embedder-model-exact",
                exact_model_id="embedder-revision-exact",
                revision=None,
                capabilities=ModelCapabilities(
                    context_window_tokens=8192, supports_embeddings=True
                ),
                gateway_capabilities=GatewayDeploymentCapabilities(),
                prices=GatewayTokenPrices(input_nano_usd_per_million_tokens=20_000_000),
                pricing_source=None,
                replace=False,
            )
            manager.activate_direct_alias(
                alias_id="embedder",
                alias_name="embedder",
                revision_id="revision-embedder",
                pool_id="embedder",
                snapshot_ref=f"catalog-snapshots/{snapshot.name}",
                catalog_sha256=normalized.identity_sha256(),
            )
            manager.add_grant(identity_id="default", alias_id="embedder")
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
    """Verify consent, local checks, typed evidence, gateway accounting and portability."""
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
                    "tools": [tool()],
                    "messages": [
                        {
                            "role": "user",
                            "content": f"{'Refund order' if i % 2 else 'Book room'} number {i}.",
                        },
                        {"role": "assistant", "content": "Completed."},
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
    with native_models(root, calls) as (url, key):
        config.write_text(f"""[tools]
model = "embedder"
clustering="complete_link"
[state]
enabled=false
[errors]
mode="local"
[families]
clustering="dbscan"
min_neighbors=3
min_observations=0
[gateway]
base_url = "{url}/v1"
""")
        before = ProjectStore(root, "demo").artifacts.list_ids()
        dry = runner.invoke(app, [*args, "--dry-run"])
        assert dry.exit_code == 0, dry.output
        assert "tools.embed" in dry.output and "Requests: 8" in dry.output
        assert not calls and not bundle.exists()
        assert before == ProjectStore(root, "demo").artifacts.list_ids()
        monkeypatch.setenv("EXP_GATEWAY_KEY", key)
        result = runner.invoke(app, [*args, "--yes"])
        assert result.exit_code == 0, (result.output, repr(result.exception), calls)
        ref = _reference(result.output)
        assert calls == ["embed"]
        assert "Patterns" not in result.output
        complete = load_analyzed_corpus(ProjectStore(root, "demo"), ref)
        assert complete.binding.policy.tool_clustering == "complete_link"
        assert complete.binding.policy.family_clustering == "dbscan"
        assert complete.binding.policy.family_min_neighbors == 3
        assert complete.report.requests == complete.report.assigned == 8
        assert complete.report.dimensions == 1
        assert list(complete.report.families.values()) == [8]
        assert complete.report.spent_usd > 0
        assert sum(complete.report.spend_by_alias.values()) == pytest.approx(
            complete.report.spent_usd
        )
        assert complete.report.family_revisions == {
            family.family_id: family.revision for family in complete.result.families
        }
        assert complete.report.assessments == {"local": 8}
        assert complete.report.calls == {"tools.embed": 1}
        assert set(complete.binding.models) == {"tools.embed"}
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
