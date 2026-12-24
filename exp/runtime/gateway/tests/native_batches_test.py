"""Wire-level batch route certification against the real native data plane.

One real native server binds a loopback socket over real gateway components;
the batch lane runs over in-memory seams with a scripted provider client, so
every assertion crosses actual HTTP bytes through the Rust routes, the
bridge, the control plane, and the engine, with no provider network access.
"""

from __future__ import annotations

import asyncio
import base64
import threading
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import httpx
import pytest

from exp.common.models import (
    GatewayDeploymentCapabilities,
    GatewayTokenPrices,
    ModelCapabilities,
)
from exp.runtime.gateway.batch import BatchControlPlane, BatchEngine, BatchStatus
from exp.runtime.gateway.batch.contracts import BatchLineResult
from exp.runtime.gateway.batch.engine_test import (
    MemoryCatalog,
    MemoryFiles,
    MemoryLedger,
    MemorySecrets,
    MemoryStore,
    ScriptedClient,
    _chat_line,
)
from exp.runtime.gateway.batch.openrouter import OpenRouterBatchClient
from exp.runtime.gateway.batch.providers import ProviderBatchSnapshot
from exp.runtime.gateway.batch.registry import default_batch_clients
from exp.runtime.gateway.catalog_authority import upsert_singleton_deployment
from exp.runtime.gateway.lifecycle import LocalGatewayComponents, load_gateway_components
from exp.runtime.gateway.management import GatewayManagement
from exp.runtime.gateway.native_bridge import NativeControlPlane
from exp.runtime.gateway.native_components import BatchPlane
from exp.runtime.gateway.native_server import serve_native_gateway
from exp.runtime.gateway.tests.launch_test import _configure_gateway, _unused_port, _wait_ready

exp_gateway_native = pytest.importorskip("exp_gateway_native")

if TYPE_CHECKING:
    from exp_gateway_native import ShutdownHandle


def _grant_aliases(root: Path, manager: GatewayManagement, *aliases: str) -> None:
    """Activate and grant additional model aliases on the real control store."""
    for alias in aliases:
        normalized, snapshot, _changed = upsert_singleton_deployment(
            root,
            deployment_alias=alias,
            connection_name="provider-main",
            provider_model=f"{alias}-model",
            exact_model_id=f"{alias}-exact",
            revision=None,
            capabilities=ModelCapabilities(maximum_output_tokens=128_000),
            gateway_capabilities=GatewayDeploymentCapabilities(supports_streaming=True),
            prices=GatewayTokenPrices(
                input_nano_usd_per_million_tokens=1_000_000,
                output_nano_usd_per_million_tokens=2_000_000,
            ),
            pricing_source="loopback-test",
            replace=False,
        )
        manager.activate_direct_alias(
            alias_id=alias,
            alias_name=alias,
            revision_id=f"revision-{alias}",
            pool_id=alias,
            snapshot_ref=f"catalog-snapshots/{snapshot.name}",
            catalog_sha256=normalized.identity_sha256(),
        )
        manager.add_grant(identity_id="default", alias_id=alias)


def test_batch_routes_serve_the_full_job_lifecycle_over_real_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upload, submit, poll, settle, download, refusal: all across the wire."""
    monkeypatch.setenv("LOOPBACK_PROVIDER_KEY", "provider-secret")
    manager, raw_key = _configure_gateway(tmp_path, base_url="http://127.0.0.1:9/v1")
    _grant_aliases(tmp_path, manager, "gpt-oss-120b-batch")
    provider = ScriptedClient(
        [
            ProviderBatchSnapshot(status=BatchStatus.IN_PROGRESS),
            ProviderBatchSnapshot(status=BatchStatus.COMPLETED, results_ready=True),
        ],
        [
            BatchLineResult(
                custom_id="wire-0",
                status_code=200,
                response={"usage": {"prompt_tokens": 2, "completion_tokens": 3}},
                input_tokens=2,
                output_tokens=3,
            )
        ],
    )
    store = MemoryStore()
    ledger = MemoryLedger()
    engine = BatchEngine(
        store=store,
        files=MemoryFiles(),
        catalog=MemoryCatalog(),
        ledger=ledger,
        secrets_resolver=MemorySecrets(),
        clients={provider.provider: provider},
    )
    port = _unused_port()
    inner = load_gateway_components(tmp_path)
    batches = BatchControlPlane(engine=engine, control=inner.store)
    thread, shutdown, _plane, _ = _serve_with(tmp_path, port, batches, inner)
    try:
        base = f"http://127.0.0.1:{port}"
        auth = {"Authorization": f"Bearer {raw_key}"}
        with httpx.Client(timeout=10.0) as client:
            content = _chat_line("wire-0").encode("utf-8")
            uploaded = client.post(
                f"{base}/v1/files",
                headers=auth,
                data={"purpose": "batch"},
                files={"file": ("input.jsonl", content, "application/jsonl")},
            )
            assert uploaded.status_code == 200, uploaded.text
            file_id = uploaded.json()["id"]

            created = client.post(
                f"{base}/v1/batches",
                headers=auth,
                json={"input_file_id": file_id, "endpoint": "/v1/chat/completions"},
            )
            assert created.status_code == 200, created.text
            batch = created.json()
            assert batch["object"] == "batch"
            assert batch["status"] == "validating"
            batch_id = batch["id"]

            listing = client.get(f"{base}/v1/batches", headers=auth)
            assert listing.status_code == 200
            assert [item["id"] for item in listing.json()["data"]] == [batch_id]

            asyncio.run(engine.poll_once())
            asyncio.run(engine.poll_once())
            asyncio.run(engine.poll_once())

            finished = client.get(f"{base}/v1/batches/{batch_id}", headers=auth)
            assert finished.status_code == 200
            final = finished.json()
            assert final["status"] == "completed"
            assert final["request_counts"] == {"total": 1, "completed": 1, "failed": 0}
            output_file_id = final["output_file_id"]
            assert output_file_id

            downloaded = client.get(f"{base}/v1/files/{output_file_id}/content", headers=auth)
            assert downloaded.status_code == 200
            assert downloaded.headers["content-type"].startswith("application/jsonl")
            assert b'"custom_id": "wire-0"' in downloaded.content
            assert ledger.settled == [("wire-0", 3)]

            unknown = client.get(f"{base}/v1/batches/batch_missing", headers=auth)
            assert unknown.status_code == 404

            unauthorized = client.get(
                f"{base}/v1/batches", headers={"Authorization": "Bearer xpl_wrong"}
            )
            assert unauthorized.status_code == 401
            assert unauthorized.json()["error"]["code"] == "invalid_key"
    finally:
        shutdown.request_shutdown()
        thread.join(timeout=10)
        inner.write_ledger.close()
    assert not thread.is_alive()


def _serve_with(
    root: Path, port: int, batches: BatchPlane, inner: LocalGatewayComponents
) -> tuple[threading.Thread, ShutdownHandle, NativeControlPlane, LocalGatewayComponents]:
    """Serve one native gateway over already-loaded components."""
    plane = NativeControlPlane(
        replace(inner, batches=batches),
        data_plane_metrics=exp_gateway_native.metrics_snapshot_json,
    )
    shutdown = cast("ShutdownHandle", exp_gateway_native.shutdown_handle())
    failures: list[BaseException] = []

    def run() -> None:
        """Run the blocking server, retaining any failure."""
        try:
            serve_native_gateway(plane, host="127.0.0.1", port=port, shutdown=shutdown)
        except BaseException as error:  # noqa: BLE001 - surfaced by the caller.
            failures.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    _wait_ready(port, thread)
    return thread, shutdown, plane, inner


def test_sync_route_refuses_a_batch_model_with_the_batches_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A batch-only model on /v1/chat/completions 404s pointing at /v1/batches."""
    monkeypatch.setenv("LOOPBACK_PROVIDER_KEY", "provider-secret")
    _manager, raw_key = _configure_gateway(tmp_path, base_url="http://127.0.0.1:9/v1")
    engine = BatchEngine(
        store=MemoryStore(),
        files=MemoryFiles(),
        catalog=MemoryCatalog(),
        ledger=MemoryLedger(),
        secrets_resolver=MemorySecrets(),
        clients=default_batch_clients(),
    )
    port = _unused_port()
    inner = load_gateway_components(tmp_path)
    batches = BatchControlPlane(engine=engine, control=inner.store)
    thread, shutdown, _plane, _ = _serve_with(tmp_path, port, batches, inner)
    try:
        with httpx.Client(timeout=10.0) as client:
            refused = client.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                headers={"Authorization": f"Bearer {raw_key}"},
                json={
                    "model": "gpt-oss-120b-batch",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert refused.status_code == 404, refused.text
            message = refused.json()["error"]["message"]
            assert "/v1/batches" in message
            assert "gpt-oss-120b-batch" in message
    finally:
        shutdown.request_shutdown()
        thread.join(timeout=10)
        inner.write_ledger.close()
    assert not thread.is_alive()


def test_batch_routes_answer_not_enabled_without_the_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gateway composed without a batch plane refuses batch routes uniformly."""
    monkeypatch.setenv("LOOPBACK_PROVIDER_KEY", "provider-secret")
    _manager, raw_key = _configure_gateway(tmp_path, base_url="http://127.0.0.1:9/v1")
    port = _unused_port()
    inner = load_gateway_components(tmp_path)
    plane = NativeControlPlane(inner, data_plane_metrics=exp_gateway_native.metrics_snapshot_json)
    shutdown = cast("ShutdownHandle", exp_gateway_native.shutdown_handle())

    def run() -> None:
        """Run the blocking server for the duration of the test."""
        serve_native_gateway(plane, host="127.0.0.1", port=port, shutdown=shutdown)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    _wait_ready(port, thread)
    try:
        with httpx.Client(timeout=10.0) as client:
            refused = client.get(
                f"http://127.0.0.1:{port}/v1/batches",
                headers={"Authorization": f"Bearer {raw_key}"},
            )
            assert refused.status_code == 404
            assert "not enabled" in refused.json()["error"]["message"]
    finally:
        shutdown.request_shutdown()
        thread.join(timeout=10)
        inner.write_ledger.close()
    assert not thread.is_alive()


def test_file_content_roundtrips_exact_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uploaded JSONL bytes download identically through the content route."""
    monkeypatch.setenv("LOOPBACK_PROVIDER_KEY", "provider-secret")
    _manager, raw_key = _configure_gateway(tmp_path, base_url="http://127.0.0.1:9/v1")
    engine = BatchEngine(
        store=MemoryStore(),
        files=MemoryFiles(),
        catalog=MemoryCatalog(),
        ledger=MemoryLedger(),
        secrets_resolver=MemorySecrets(),
        clients=default_batch_clients(),
    )
    port = _unused_port()
    inner = load_gateway_components(tmp_path)
    batches = BatchControlPlane(engine=engine, control=inner.store)
    thread, shutdown, _plane, _ = _serve_with(tmp_path, port, batches, inner)
    try:
        base = f"http://127.0.0.1:{port}"
        auth = {"Authorization": f"Bearer {raw_key}"}
        content = (_chat_line("r-0") + "\n" + _chat_line("r-1")).encode("utf-8")
        with httpx.Client(timeout=10.0) as client:
            uploaded = client.post(
                f"{base}/v1/files",
                headers=auth,
                data={"purpose": "batch"},
                files={"file": ("input.jsonl", content, "application/jsonl")},
            )
            assert uploaded.status_code == 200
            file_id = uploaded.json()["id"]
            fetched = client.get(f"{base}/v1/files/{file_id}", headers=auth)
            assert fetched.status_code == 200
            assert fetched.json()["bytes"] == len(content)
            downloaded = client.get(f"{base}/v1/files/{file_id}/content", headers=auth)
            assert downloaded.content == content
            assert base64.b64encode(downloaded.content) == base64.b64encode(content)
    finally:
        shutdown.request_shutdown()
        thread.join(timeout=10)
        inner.write_ledger.close()
    assert not thread.is_alive()


def test_invalid_keys_never_learn_that_a_model_is_batch_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unauthenticated caller gets the generic 401, not the batch pointer."""
    monkeypatch.setenv("LOOPBACK_PROVIDER_KEY", "provider-secret")
    _configure_gateway(tmp_path, base_url="http://127.0.0.1:9/v1")
    engine = BatchEngine(
        store=MemoryStore(),
        files=MemoryFiles(),
        catalog=MemoryCatalog(),
        ledger=MemoryLedger(),
        secrets_resolver=MemorySecrets(),
        clients=default_batch_clients(),
    )
    port = _unused_port()
    inner = load_gateway_components(tmp_path)
    batches = BatchControlPlane(engine=engine, control=inner.store)
    thread, shutdown, _plane, _ = _serve_with(tmp_path, port, batches, inner)
    try:
        with httpx.Client(timeout=10.0) as client:
            refused = client.post(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                headers={"Authorization": "Bearer xpl_invalid"},
                json={
                    "model": "gpt-oss-120b-batch",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert refused.status_code == 401, refused.text
            assert "/v1/batches" not in refused.text

            upload = client.post(
                f"http://127.0.0.1:{port}/v1/files",
                headers={"Authorization": "Bearer xpl_invalid"},
                data={"purpose": "batch"},
                files={"file": ("input.jsonl", b"{}", "application/jsonl")},
            )
            assert upload.status_code == 401
    finally:
        shutdown.request_shutdown()
        thread.join(timeout=10)
        inner.write_ledger.close()
    assert not thread.is_alive()


def test_caller_visible_error_messages_meet_the_quality_bar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every refusal a customer can hit states what happened and what to do."""
    monkeypatch.setenv("LOOPBACK_PROVIDER_KEY", "provider-secret")
    manager, raw_key = _configure_gateway(tmp_path, base_url="http://127.0.0.1:9/v1")

    def create_batch(request: httpx.Request) -> httpx.Response:
        """Accept only the real OpenRouter client's create request."""
        assert request.method == "POST" and request.url.path == "/api/beta/batches"
        return httpx.Response(202, json={"id": "prov_batch_1"})

    provider = OpenRouterBatchClient(transport=httpx.MockTransport(create_batch))
    engine = BatchEngine(
        store=MemoryStore(),
        files=MemoryFiles(),
        catalog=MemoryCatalog(),
        ledger=MemoryLedger(),
        secrets_resolver=MemorySecrets(),
        clients={provider.provider: provider},
    )
    port = _unused_port()
    inner = load_gateway_components(tmp_path)
    batches = BatchControlPlane(engine=engine, control=inner.store)
    thread, shutdown, _plane, _ = _serve_with(tmp_path, port, batches, inner)
    try:
        base = f"http://127.0.0.1:{port}"
        auth = {"Authorization": f"Bearer {raw_key}"}
        with httpx.Client(timeout=10.0) as client:
            refused = client.post(
                f"{base}/v1/chat/completions",
                headers=auth,
                json={
                    "model": "gpt-oss-120b-batch",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            message = refused.json()["error"]["message"]
            assert "only available through the Batch API" in message
            assert "Submit it explicitly via /v1/batches" in message

            malformed = client.post(
                f"{base}/v1/files",
                headers=auth,
                data={"purpose": "batch"},
                files={"file": ("bad.jsonl", b'{"custom_id": "a"}\n{nope}\n', "application/jsonl")},
            )
            assert malformed.status_code == 400
            assert "line 2" in malformed.json()["error"]["message"]

            too_many = "\n".join(f'{{"custom_id": "x{index}"}}' for index in range(50_001))
            oversized = client.post(
                f"{base}/v1/files",
                headers=auth,
                data={"purpose": "batch"},
                files={"file": ("big.jsonl", too_many.encode("utf-8"), "application/jsonl")},
            )
            assert oversized.status_code == 400
            oversize_message = oversized.json()["error"]["message"]
            assert "50001 lines" in oversize_message
            assert "limit is 50000" in oversize_message

            _grant_aliases(tmp_path, manager, "gpt-oss-120b-batch", "gpt-oss-120b")
            mixed = "\n".join(
                [
                    _chat_line("good-0"),
                    _chat_line("sync-0", model="gpt-oss-120b"),
                    _chat_line("denied-0", model="kimi-k3-batch"),
                ]
            )
            uploaded = client.post(
                f"{base}/v1/files",
                headers=auth,
                data={"purpose": "batch"},
                files={"file": ("mixed.jsonl", mixed.encode("utf-8"), "application/jsonl")},
            )
            created = client.post(
                f"{base}/v1/batches",
                headers=auth,
                json={"input_file_id": uploaded.json()["id"], "endpoint": "/v1/chat/completions"},
            )
            batch = created.json()
            line_errors = batch["errors"]["data"]
            assert len(line_errors) == 2
            assert "'gpt-oss-120b'" in line_errors[0]["message"]
            assert "batch jobs accept only explicit batch models" in line_errors[0]["message"]
            assert "'kimi-k3-batch' is not granted to this key" in line_errors[1]["message"]
            assert "ask the gateway operator to grant" in line_errors[1]["message"]

            asyncio.run(engine.poll_once())
            cancel = client.post(f"{base}/v1/batches/{batch['id']}/cancel", headers=auth)
            assert cancel.status_code == 409
            cancel_message = cancel.json()["error"]["message"]
            assert "cannot be cancelled" in cancel_message
            assert "runs to completion" in cancel_message

            unknown_batch = client.get(f"{base}/v1/batches/batch_missing", headers=auth)
            assert unknown_batch.status_code == 404
            assert "does not exist" in unknown_batch.json()["error"]["message"]
            unknown_file = client.get(f"{base}/v1/files/file_missing", headers=auth)
            assert unknown_file.status_code == 404
            assert "does not exist" in unknown_file.json()["error"]["message"]
    finally:
        shutdown.request_shutdown()
        thread.join(timeout=10)
        inner.write_ledger.close()
    assert not thread.is_alive()
