"""Validate credential-free authority lookup and both live native gateway surfaces."""

from __future__ import annotations

import json
import threading
from contextlib import closing
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from exp.common.models import (
    ConnectionConfig,
    GatewayDeploymentCapabilities,
    GatewayTokenPrices,
    ModelCapabilities,
)
from exp.common.models.catalog_prices import GatewayLongContextTier
from exp.common.project import ProjectConfig, ProjectStore
from exp.common.sqlite.connection import close_idle_connections
from exp.runtime.gateway.catalog_authority import upsert_connection, upsert_singleton_deployment
from exp.runtime.gateway.lifecycle import load_gateway_components
from exp.runtime.gateway.lifecycle_test import _configured_gateway
from exp.runtime.gateway.management import GatewayManagement
from exp.runtime.gateway.native_bridge import NativeControlPlane
from exp.runtime.gateway.tests.mandatory_guardrails_paths_test import _serving
from exp.runtime.gateway.tests.native_json_object_test import _provider_response
from exp.runtime.models.gateway import GatewaySession, GatewaySettings, ModelKind
from exp.runtime.models.gateway_local import local_gateway_settings
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.typesafe import TypeSafeClient

_ALIASES: dict[str, ModelKind] = {"coding": "chat", "decision": "decision"}
_CODING: dict[str, ModelKind] = {"coding": "chat"}


def _configure(root: Path, *, port: int = 9) -> tuple[GatewayManagement, str]:
    """Set up two direct aliases with distinct prices and capabilities."""
    manager, key = _configured_gateway(
        root,
        base_url=f"http://127.0.0.1:{port}/v1",
        capabilities=ModelCapabilities(context_window_tokens=65536, maximum_output_tokens=8192),
        prices=GatewayTokenPrices(
            input_nano_usd_per_million_tokens=1_000_000_000,
            cached_input_nano_usd_per_million_tokens=750_000_000,
            cache_creation_input_nano_usd_per_million_tokens=2_000_000_000,
            cache_creation_1h_input_nano_usd_per_million_tokens=3_000_000_000,
            output_nano_usd_per_million_tokens=3_500_000_000,
            reasoning_nano_usd_per_million_tokens=4_000_000_000,
        ),
    )
    upsert_connection(
        root,
        name="fixture-decision",
        connection=ConnectionConfig(
            provider="typesafe",
            base_url=f"https://127.0.0.1:{port}/v1",
            trusted_custom_origin=True,
            api_key_env="TEST_PROVIDER_KEY",
        ),
        replace=False,
    )
    catalog, snapshot, _ = upsert_singleton_deployment(
        root,
        deployment_alias="decision",
        connection_name="fixture-decision",
        provider_model="decision-model",
        exact_model_id="decision-exact",
        revision=None,
        capabilities=ModelCapabilities(context_window_tokens=65536),
        gateway_capabilities=GatewayDeploymentCapabilities(supports_decisions=True),
        prices=GatewayTokenPrices(
            input_nano_usd_per_million_tokens=42_000_000, output_nano_usd_per_million_tokens=0
        ),
        pricing_source=None,
        replace=False,
    )
    manager.activate_direct_alias(
        alias_id="decision",
        alias_name="decision",
        revision_id="revision-decision",
        pool_id="decision",
        snapshot_ref=f"catalog-snapshots/{snapshot.name}",
        catalog_sha256=catalog.identity_sha256(),
    )
    manager.add_grant(identity_id="default", alias_id="decision")
    return manager, key


def test_preflight_local_gateway_is_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve all local state and recover exact tariffs without reading gateway credentials."""
    monkeypatch.delenv("EXP_GATEWAY_KEY", raising=False)
    monkeypatch.delenv("TEST_PROVIDER_KEY", raising=False)
    _configure(tmp_path)
    close_idle_connections()
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    settings = local_gateway_settings(tmp_path, GatewaySettings(), _ALIASES)
    assert settings.require("coding", "chat").identity == "revision-one"
    assert settings.require("coding", "chat").context_tokens == 65536
    assert settings.models["coding"].input_usd_per_million == 3.0
    assert settings.models["coding"].output_usd_per_million == 4.0
    assert settings.models["decision"].identity == "revision-decision"
    assert settings.models["decision"].input_usd_per_million == 0.042
    assert settings.models["decision"].output_usd_per_million == 0.0
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before
    wrong: dict[str, ModelKind] = {"coding": "decision", "decision": "chat"}
    for alias, kind in wrong.items():
        with pytest.raises(ValueError, match="Select"):
            mismatched: dict[str, ModelKind] = {alias: kind}
            local_gateway_settings(tmp_path, GatewaySettings(), mismatched)


def test_no_implicit_remote_or_missing_model_authority(tmp_path: Path) -> None:
    """Never send credentials or fabricate missing local capabilities and prices."""
    root = tmp_path / "missing"
    with pytest.raises(ValueError, match="Missing local gateway alias"):
        local_gateway_settings(root, GatewaySettings(), _CODING)
    assert not root.exists()
    with pytest.raises(ValueError, match="loopback"):
        local_gateway_settings(root, GatewaySettings(base_url="https://remote.example/v1"), _CODING)
    _configured_gateway(
        tmp_path,
        capabilities=ModelCapabilities(context_window_tokens=10000, maximum_output_tokens=500),
    )
    with pytest.raises(ValueError, match="pricing"):
        local_gateway_settings(tmp_path, GatewaySettings(), _CODING)


def test_tampered_alias_content_is_rejected_before_execution(tmp_path: Path) -> None:
    """An active but altered local snapshot cannot silently change prices."""
    manager, _ = _configure(tmp_path)
    alias = next(item for item in manager.aliases() if item.alias_name == "coding")
    assert alias.snapshot_ref
    path = manager.state_dir / alias.snapshot_ref
    path.write_bytes(path.read_bytes().replace(b"1000000000", b"1000000001"))
    with pytest.raises(ValueError, match="digest"):
        local_gateway_settings(tmp_path, GatewaySettings(), _CODING)


def test_pinned_calls_through_real_native_gateway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run chat and decision protocols through the native gateway with loopback upstreams."""
    paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        """Emit a native chat stream or a typed SystemOne response."""

        def do_POST(self) -> None:  # noqa: N802
            """Serve a deterministic provider response and check the supported body."""
            payload = json.loads(self.rfile.read(int(self.headers["content-length"])))
            paths.append(self.path)
            if self.path == "/v1/chat/completions":
                assert payload["model"] == "provider-model-exact"
                content = _provider_response("openai-compatible")
                content_type = "text/event-stream"
            elif self.path == "/v1/systemone":
                assert payload["model"] == "decision-model"
                assert (
                    payload["questions"]["q"]["instructions"] == "Can the service issue a refund?"
                )
                content = json.dumps(
                    {
                        "model": "decision-model",
                        "answers": {"q": {"type": "noul", "noul": 0.92}},
                        "usage": {"input_tokens": 91, "output_tokens": 2},
                    }
                ).encode()
                content_type = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            """Avoid synthetic request logs in test output."""

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        port = server.server_address[1]
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            _, key = _configure(tmp_path, port=port)
            monkeypatch.setenv("EXP_GATEWAY_KEY", key)
            original = TypeSafeClient.gateway_wire_profile

            def loopback_profile(self: TypeSafeClient) -> GatewayWireProfile:
                """Change only the fixture's already-validated local upstream to plain HTTP."""
                profile = original(self)
                assert profile.url == f"https://127.0.0.1:{port}/v1/systemone"
                url = f"http://127.0.0.1:{port}/v1/systemone"
                return replace(profile, url=url, decisions_url=url)

            monkeypatch.setattr(TypeSafeClient, "gateway_wire_profile", loopback_profile)
            components = load_gateway_components(
                tmp_path, environment={"TEST_PROVIDER_KEY": "fixture-provider"}
            )
            project = ProjectStore(tmp_path, "metered")
            project.initialize(ProjectConfig(project_id="metered"))
            with closing(NativeControlPlane(components)) as control, _serving(control) as url:
                settings = local_gateway_settings(
                    tmp_path,
                    GatewaySettings(base_url=f"{url}/v1"),
                    _ALIASES,
                )
                with GatewaySession(
                    settings, ledger=tmp_path / "spend.db", max_usd=1, artifacts=project.artifacts
                ) as session:
                    assert (
                        session.chat("coding", "Return JSON", {"request": "hello"})
                        == '{"answer":"ready"}'
                    )
                    assert session.decide(
                        "decision", "Refund", {"q": "Can the service issue a refund?"}
                    ) == {"q": 0.92}
                    assert session.summary().settled_usd == pytest.approx(
                        (100 * 3 + 5 * 4 + 91 * 0.042) / 1e6
                    )
                    assert session.summary().unknown_usd == 0
                    assert paths == ["/v1/chat/completions", "/v1/systemone"]
        finally:
            server.shutdown()
            worker.join()


@pytest.mark.parametrize(("threshold", "bound"), [(65536, 7.0), (65537, 5.0)])
def test_embedding_pin_bounds_reachable_input_prices(
    tmp_path: Path, threshold: int, bound: float
) -> None:
    """Include cache-write and reachable long-input rates without requiring output prices."""
    _configured_gateway(
        tmp_path,
        capabilities=ModelCapabilities(context_window_tokens=65536, supports_embeddings=True),
        prices=GatewayTokenPrices(
            input_nano_usd_per_million_tokens=1_000_000_000,
            cached_input_nano_usd_per_million_tokens=3_000_000_000,
            cache_creation_input_nano_usd_per_million_tokens=5_000_000_000,
            long_context=GatewayLongContextTier(
                input_threshold_tokens=threshold,
                input_nano_usd_per_million_tokens=7_000_000_000,
            ),
        ),
    )
    aliases: dict[str, ModelKind] = {"coding": "embedding"}
    settings = local_gateway_settings(tmp_path, GatewaySettings(), aliases)
    model = settings.require("coding", "embedding")
    assert model.input_usd_per_million == bound
    assert model.output_usd_per_million == 0
