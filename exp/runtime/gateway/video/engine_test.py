"""In-process tests for the video engine over real authority, ledger, and job store.

A seeded root serves a certified two-rung Veo pool (``veo``) and an xAI alias
(``grok-video``); the engine runs in process with an injected clock and
``httpx.MockTransport`` providers, so failover, the settlement bound, a lost
dispatch, and racing settlements are driven deterministically and read back
from the SQLite ledger.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from exp_gateway_native import ExecutionBindings, ExecutionHandle

from exp.common.core.artifacts import sha256_json
from exp.common.models import (
    BilledUnitKind,
    ConnectionConfig,
    GatewayDeploymentCapabilities,
    GatewayEquivalenceCertification,
    GatewayTokenPrices,
    GatewayUnitPrices,
    ModelCapabilities,
    NormalizedGatewayCatalog,
)
from exp.runtime.gateway.budgets import BudgetScope, BudgetScopeKind, SQLiteBudgetStore
from exp.runtime.gateway.catalog_authority import upsert_connection, upsert_singleton_deployment
from exp.runtime.gateway.ledger import GatewayLedgerError, SQLiteAttemptLedger
from exp.runtime.gateway.ledger_test import FakeLedgerClock
from exp.runtime.gateway.lifecycle import LocalGatewayComponents, load_gateway_components
from exp.runtime.gateway.management import GatewayManagement
from exp.runtime.gateway.native_accounting_errors import NativeBridgeError
from exp.runtime.gateway.native_bridge import NativeControlPlane
from exp.runtime.gateway.stream_contracts import (
    BilledUnits,
    GatewayEvent,
    GatewayEventKind,
    GatewayFailure,
    GatewayFailureClass,
    GatewayUsage,
)
from exp.runtime.gateway.tests.certified_pool_fixture_test import upsert_certified_pool
from exp.runtime.gateway.video.contracts import (
    VIDEO_JOB_SETTLEMENT_SECONDS,
    VideoJob,
    VideoRequest,
    VideoStatus,
)
from exp.runtime.gateway.video.engine import (
    DISPATCH_GRACE_SECONDS,
    POLL_INTERVAL_SECONDS,
    VideoEngine,
)
from exp.runtime.gateway.video.memory_output import InMemoryVideoOutputStore
from exp.runtime.gateway.video.output import VideoOutputStore, VideoUploadTarget
from exp.runtime.gateway.video.providers import VideoProviderClient, VideoProviderSnapshot
from exp.runtime.gateway.video.registry import default_video_clients
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.openai_protocol.errors import OpenAIProtocolError

_KEY = "provider-secret-canary"
_VEO_RATE = 100_000_000
_XAI_RATE = 50_000_000
_CERTIFIED = GatewayEquivalenceCertification(
    certification_id="video-fixture",
    provenance="test-only same-model fixture",
    evidence_sha256=sha256_json({"fixture": "veo"}),
    certified_at=datetime(2026, 10, 18, tzinfo=UTC),
)


@dataclass
class _Provider:
    """Scripted provider answers shared by both mock transports.

    Attributes:
        submits: Submit outcomes consumed in order; an int is an HTTP status,
            an exception class is raised, and ``None`` accepts.
        done: Whether operation polls report completion.
        failed: Whether xAI reports an authoritative failed render.
        poll_status: HTTP status for polls.
        poll_payload: Optional replacement xAI poll body for malformed/expired responses.
        xai_duration: The rendered duration xAI reports, in seconds.
        posts: Every submit URL received.
        polls: Every provider read URL received.
        bodies: Every submit body received, decoded.
    """

    submits: list[int | type[Exception] | None] = field(default_factory=list)
    done: bool = True
    failed: bool = False
    poll_status: int = 200
    poll_payload: dict[str, object] | None = None
    xai_duration: int = 5
    posts: list[str] = field(default_factory=list)
    polls: list[str] = field(default_factory=list)
    bodies: list[dict[str, object]] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        """Answer one provider request from the script."""
        if request.method == "POST":
            self.posts.append(str(request.url))
            self.bodies.append(json.loads(request.content))
            outcome = self.submits.pop(0) if self.submits else None
            if isinstance(outcome, type):
                raise outcome("scripted transport failure")
            if isinstance(outcome, int):
                return httpx.Response(outcome, json={"error": {"message": f"scripted {outcome}"}})
            if request.url.host == "api.x.ai":
                return httpx.Response(200, json={"request_id": f"xai-{len(self.posts)}"})
            model = request.url.path.split("/models/")[1].split(":")[0]
            return httpx.Response(
                200, json={"name": f"models/{model}/operations/op-{len(self.posts)}"}
            )
        self.polls.append(str(request.url))
        if self.poll_status != 200:
            return httpx.Response(self.poll_status, json={"error": {"message": "busy"}})
        if request.url.host == "api.x.ai":
            if self.poll_payload is not None:
                return httpx.Response(200, json=self.poll_payload)
            if not self.done:
                return httpx.Response(200, json={"status": "pending"})
            if self.failed:
                return httpx.Response(200, json={"status": "failed", "error": "render failed"})
            video = {"url": "https://vidgen.x.ai/v.mp4", "duration": self.xai_duration}
            return httpx.Response(200, json={"status": "done", "video": video})
        if not self.done:
            return httpx.Response(200, json={"done": False})
        samples = [{"video": {"uri": "https://generativelanguage.googleapis.com/v1beta/files/x"}}]
        response = {"generateVideoResponse": {"generatedSamples": samples}}
        return httpx.Response(200, json={"done": True, "response": response})


@dataclass
class _Clock:
    """A settable wall clock.

    Attributes:
        now: Current value of the controlled clock.
    """

    now: datetime = field(default_factory=lambda: datetime(2026, 10, 18, 12, tzinfo=UTC))

    def __call__(self) -> datetime:
        """Return the current fake time."""
        return self.now


@dataclass(frozen=True)
class _Setup:
    """The seeded components, key, engine, and its scripted provider.

    Attributes:
        components: Gateway services used by the test.
        raw_key: One-time key material to deliver to the authorized caller.
        engine: Video job engine under test.
        provider: Upstream service simulated by the fixture.
        clock: Clock controlling the timing of test events.
        database: Test database holding job state.
    """

    components: LocalGatewayComponents
    raw_key: str
    engine: VideoEngine
    provider: _Provider
    clock: _Clock
    database: Path


def _seed_deployment(
    root: Path,
    alias: str,
    *,
    connection: str,
    model: str,
    prices: GatewayTokenPrices,
    supports_video: bool = True,
) -> tuple[NormalizedGatewayCatalog, Path]:
    """Register one deployment and return its normalized catalog and snapshot."""
    normalized, snapshot, _changed = upsert_singleton_deployment(
        root,
        deployment_alias=alias,
        connection_name=connection,
        provider_model=model,
        exact_model_id=f"{model}-exact",
        revision=None,
        capabilities=ModelCapabilities(),
        gateway_capabilities=GatewayDeploymentCapabilities(
            supports_video_generation=supports_video
        ),
        prices=prices,
        pricing_source="test-fixture",
        replace=False,
    )
    return normalized, snapshot


def _activate(
    manager: GatewayManagement,
    alias: str,
    pool: str,
    normalized: NormalizedGatewayCatalog,
    snapshot: Path,
) -> None:
    """Activate one alias over a pool and grant it to the default identity."""
    manager.activate_direct_alias(
        alias_id=alias,
        alias_name=alias,
        revision_id=f"revision-{alias}",
        pool_id=pool,
        snapshot_ref=f"catalog-snapshots/{snapshot.name}",
        catalog_sha256=normalized.identity_sha256(),
    )
    manager.add_grant(identity_id="default", alias_id=alias)


@pytest.fixture(name="setup")
def _setup(tmp_path: Path) -> Iterator[_Setup]:
    """Seed a two-rung Veo pool, an xAI alias, and an unpriced video claim."""
    root = tmp_path / "root"
    manager = GatewayManagement(root)
    manager.initialize()
    manager.create_identity(identity_id="default", display_name="Default")
    upsert_connection(
        root,
        name="gemini-main",
        connection=ConnectionConfig(provider="gemini", api_key_env="TEST_PROVIDER_KEY"),
        replace=False,
    )
    upsert_connection(
        root,
        name="xai-main",
        connection=ConnectionConfig(
            provider="openai-compatible",
            base_url="https://api.x.ai/v1",
            api_key_env="TEST_PROVIDER_KEY",
        ),
        replace=False,
    )
    veo_card = GatewayTokenPrices(
        units=GatewayUnitPrices(kind=BilledUnitKind.VIDEO_SECOND, rates={"720p": _VEO_RATE})
    )
    for index in range(2):
        normalized, snapshot = _seed_deployment(
            root,
            f"veo-{index}",
            connection="gemini-main",
            model="veo-3.1-fast-generate-preview",
            prices=veo_card,
        )
    normalized, snapshot, _changed = upsert_certified_pool(
        root,
        pool_id="veo-pool",
        exact_model_id="veo-3.1-fast-generate-preview-exact",
        deployment_aliases=("veo-0", "veo-1"),
        certification=_CERTIFIED,
        expected_catalog_sha256=normalized.identity_sha256(),
        replace=False,
    )
    _activate(manager, "veo", "veo-pool", normalized, snapshot)
    normalized, snapshot = _seed_deployment(
        root,
        "grok-video",
        connection="xai-main",
        model="grok-imagine-video",
        prices=GatewayTokenPrices(
            units=GatewayUnitPrices(kind=BilledUnitKind.VIDEO_SECOND, rates={"": _XAI_RATE})
        ),
    )
    _activate(manager, "grok-video", "grok-video", normalized, snapshot)
    normalized, snapshot = _seed_deployment(
        root,
        "veo-unpriced",
        connection="gemini-main",
        model="veo-3.1-generate-preview",
        prices=GatewayTokenPrices(
            units=GatewayUnitPrices(kind=BilledUnitKind.CHARACTER, rates={"": 1})
        ),
    )
    _activate(manager, "veo-unpriced", "veo-unpriced", normalized, snapshot)
    raw_key = manager.issue_key(identity_id="default", key_id="key-one").raw_key
    components = load_gateway_components(root, environment={"TEST_PROVIDER_KEY": _KEY})
    provider = _Provider()
    clock = _Clock()

    def http() -> httpx.Client:
        """Build one client over the scripted transport."""
        return httpx.Client(transport=httpx.MockTransport(provider.handle))

    assert components.video_jobs is not None
    engine = VideoEngine(
        components=components,
        ledger=components.ledger,
        jobs=components.video_jobs,
        clients=default_video_clients(http=http),
        clock=clock,
        poll_interval_seconds=0,
    )
    try:
        yield _Setup(components, raw_key, engine, provider, clock, manager.database_path)
    finally:
        assert engine.close(5)
        components.write_ledger.close()


def _create(setup: _Setup, alias: str = "veo", seconds: int = 8) -> VideoJob:
    """Create one 720p landscape job on an alias."""
    return setup.engine.create(
        raw_key=setup.raw_key,
        alias=alias,
        request=VideoRequest(prompt="a test clip", seconds=seconds, size="1280x720"),
        reference_image=None,
        client_headers={},
    )


def _video_control(setup: _Setup) -> NativeControlPlane:
    """Use the real control-plane lifecycle with the fixture's real ledger and provider client."""

    def bind(control: NativeControlPlane, *, start_poller: bool = True) -> None:
        """Install the fixture engine; the constructor owns starting its poller."""
        del start_poller
        control._videos = setup.engine

    with patch.object(NativeControlPlane, "_bind_videos", bind):
        return NativeControlPlane(setup.components, background_recovery=False)


def test_open_video_keeps_its_control_plane_nonidle_after_the_execution_lease_ends(
    setup: _Setup,
) -> None:
    """A returned video response releases request capacity, not its asynchronous job owner."""
    setup.provider.done = False
    control = _video_control(setup)
    bindings = ExecutionBindings(capacity=1)
    handle = ExecutionHandle(
        control,
        max_active_requests=1,
        callback_permits=1,
        settlement_permits=1,
        guardrail_detectors=control.guardrail_detectors,
        capture=control.capture_collector,
    )
    token = "video-lifetime-fixture-token" * 2
    try:
        assert control.accounting_drained
        bindings.register(token, handle)
        assert handle.in_use
        response = json.loads(
            control.video_create(
                json.dumps(
                    {
                        "bearer_key": setup.raw_key,
                        "fields": {
                            "model": "grok-video",
                            "prompt": "a test clip",
                            "seconds": "6",
                            "size": "1280x720",
                        },
                    }
                )
            )
        )
        bindings.remove(token)
        assert not handle.in_use
        assert not control.accounting_drained
        jobs = setup.components.video_jobs
        assert jobs is not None
        job = jobs.load_any(video_id=response["id"])
        assert job is not None and not job.settled
        setup.provider.done = True
        assert setup.engine.refresh(job).settled
        assert control.accounting_drained
        assert len(setup.provider.posts) == 1
    finally:
        bindings.remove(token)
        assert control.close(5)


def test_process_close_preserves_open_video_for_a_fresh_polling_owner(setup: _Setup) -> None:
    """Idle retirement is fenced, but explicit bounded shutdown can preserve durable work."""
    setup.provider.done = False
    control = _video_control(setup)
    job = _create(setup, alias="grok-video", seconds=6)
    before = dict(_attempts(setup)[0])
    assert not control.accounting_drained
    assert control.close(5)
    assert dict(_attempts(setup)[0]) == before
    jobs = setup.components.video_jobs
    assert jobs is not None
    current = jobs.load_any(video_id=job.video_id)
    assert current is not None and not current.settled
    other = _stored_engine(setup, InMemoryVideoOutputStore())
    try:
        assert not other.idle
        setup.provider.done = True
        assert other.refresh(current).settled
        assert other.idle
        assert len(setup.provider.posts) == 1
        assert _attempts(setup)[0]["budget_settled_nano_usd"] == 5 * _XAI_RATE
    finally:
        assert other.close(5)


def _attempts(setup: _Setup) -> list[sqlite3.Row]:
    """Read every ledger attempt in dispatch order."""
    with sqlite3.connect(setup.database) as connection:
        connection.row_factory = sqlite3.Row
        return connection.execute(
            """
            SELECT state, budget_reserved_nano_usd, budget_settled_nano_usd,
                   estimated_cost_nano_usd, billed_quantity_milli, usage_source, deployment_id,
                   failure_class, accounting_recovery
            FROM gateway_attempts ORDER BY rowid
            """
        ).fetchall()


def _status_of(error: NativeBridgeError) -> int:
    """Read the public status code a bridge error carries."""
    status = json.loads(error.public_error_json)["status_code"]
    assert isinstance(status, int)
    return status


def test_a_throttled_rung_fails_over_before_acceptance(setup: _Setup) -> None:
    """A 429 at submit settles that rung at zero and the next rung accepts the job."""
    setup.provider.submits = [429, None]
    job = _create(setup)
    first, second = _attempts(setup)
    assert first["state"] == "failed"
    assert first["budget_reserved_nano_usd"] == 8 * _VEO_RATE
    assert first["budget_settled_nano_usd"] == 0
    assert first["billed_quantity_milli"] == 0
    assert second["state"] == "dispatched"
    assert second["budget_reserved_nano_usd"] == 8 * _VEO_RATE
    assert job.deployment.deployment_id == second["deployment_id"]
    assert len(setup.provider.posts) == 2
    page, has_more = setup.engine.list_jobs(
        organization_id=job.organization_id,
        identity_id=job.identity_id,
        limit=10,
        after=None,
        order="desc",
    )
    assert [listed.video_id for listed in page] == [job.video_id]
    assert not has_more


def test_a_request_rejection_is_the_callers_and_never_fails_over(setup: _Setup) -> None:
    """A provider 400 is answered to the caller at once; the second rung is not tried."""
    setup.provider.submits = [400, None]
    with pytest.raises(NativeBridgeError) as refused:
        _create(setup)
    assert _status_of(refused.value) == 400
    assert "scripted 400" in refused.value.public_error_json
    (attempt,) = _attempts(setup)
    assert attempt["budget_settled_nano_usd"] == 0
    assert len(setup.provider.posts) == 1


def test_a_team_budget_refusal_is_the_hosts_quota_answer_not_a_500(setup: _Setup) -> None:
    """Return the host or gateway quota error before submitting an over-budget video."""
    budgets = SQLiteBudgetStore(setup.database)
    budgets.set_limit(
        organization_id=setup.components.organization_id,
        period=datetime.now(UTC).strftime("%Y-%m"),
        scope=BudgetScope(kind=BudgetScopeKind.TEAM),
        limit_nano_usd=1,
    )
    with pytest.raises(NativeBridgeError) as refused:
        _create(setup)
    assert _status_of(refused.value) in {402, 429}
    assert "internal_error" not in refused.value.public_error_json
    assert setup.provider.posts == []

    mapped = NativeBridgeError(
        OpenAIProtocolError(status_code=402, code="insufficient_credits", message="Add credits.")
    )
    keys: list[str] = []

    def factory(raw_key: str) -> NativeBridgeError:
        """Record the key used to select the host's quota error."""
        keys.append(raw_key)
        return mapped

    assert setup.components.video_jobs is not None
    hosted = VideoEngine(
        components=setup.components,
        ledger=setup.components.ledger,
        jobs=setup.components.video_jobs,
        clients=setup.engine._clients,  # noqa: SLF001 - the fixture's scripted clients
        clock=setup.clock,
        poll_interval_seconds=0,
        budget_error_factory=factory,
    )
    try:
        with pytest.raises(NativeBridgeError) as refused:
            _create_on(hosted, setup, "veo", 8)
    finally:
        assert hosted.close(5)
    assert refused.value is mapped
    assert keys == [setup.raw_key]
    assert setup.provider.posts == []


def test_an_ambiguous_submit_settles_conservatively_and_is_never_resent(setup: _Setup) -> None:
    """A lost submit answer may have created a job: no failover, the hold is kept."""
    setup.provider.submits = [httpx.ReadTimeout, None]
    with pytest.raises(NativeBridgeError):
        _create(setup)
    (attempt,) = _attempts(setup)
    assert attempt["state"] == "failed"
    assert attempt["usage_source"] == "unknown"
    assert attempt["budget_settled_nano_usd"] == 8 * _VEO_RATE
    assert len(setup.provider.posts) == 1


@pytest.mark.parametrize("crashed", [False, True])
def test_a_job_still_running_at_its_bound_preserves_unknown_usage(
    setup: _Setup, crashed: bool
) -> None:
    """A timeout releases the customer reservation without inventing zero provider usage."""
    setup.provider.done = False
    job = _create(setup)
    assert setup.engine.refresh(job).status is VideoStatus.IN_PROGRESS
    setup.clock.now += timedelta(seconds=VIDEO_JOB_SETTLEMENT_SECONDS)
    if crashed:
        with sqlite3.connect(setup.database) as connection:
            (deadline,) = connection.execute(
                "SELECT deadline_at FROM gateway_requests WHERE request_id = ?", (job.request_id,)
            ).fetchone()
        recovery_clock = FakeLedgerClock()
        recovery_clock.wall = datetime.fromisoformat(deadline) + timedelta(seconds=1)
        recovery = SQLiteAttemptLedger(setup.database, clock=recovery_clock)
        assert recovery.reconcile_crashed_requests(cleanup_grace=timedelta()) == (0, 1)
    assert setup.engine.poll_open() == 1
    jobs = setup.components.video_jobs
    assert jobs is not None
    current = jobs.load_any(video_id=job.video_id)
    assert current is not None
    assert current.status is VideoStatus.FAILED
    assert current.error_code == "timeout"
    assert current.settled
    assert current.billed_seconds_milli is None
    (attempt,) = _attempts(setup)
    assert attempt["usage_source"] == "unknown"
    assert attempt["accounting_recovery"] == (0 if crashed else 1)
    assert attempt["state"] == ("unknown_after_crash" if crashed else "failed")
    assert attempt["billed_quantity_milli"] is None
    assert attempt["estimated_cost_nano_usd"] is None
    assert attempt["budget_settled_nano_usd"] == 0
    assert setup.engine.poll_open() == 0


def test_a_lost_dispatch_settles_conservatively_after_the_grace(setup: _Setup) -> None:
    """A job row that never recorded its provider handle closes, keeping the hold."""
    job = _create(setup)
    jobs = setup.components.video_jobs
    assert jobs is not None
    assert jobs.save_open(job=job.model_copy(update={"provider_job_id": None}))
    lost = jobs.load_any(video_id=job.video_id)
    assert lost is not None
    assert setup.engine.refresh(lost).status is VideoStatus.QUEUED
    setup.clock.now += timedelta(seconds=DISPATCH_GRACE_SECONDS)
    closed = setup.engine.refresh(lost)
    assert closed.status is VideoStatus.FAILED
    assert closed.settled
    (attempt,) = _attempts(setup)
    assert attempt["usage_source"] == "unknown"
    assert attempt["budget_settled_nano_usd"] == 8 * _VEO_RATE


def test_a_transient_poll_failure_keeps_the_job_open(setup: _Setup) -> None:
    """A provider 503 while polling changes nothing but the poll time."""
    job = _create(setup)
    setup.provider.poll_status = 503
    polled = setup.engine.refresh(job)
    assert not polled.settled
    assert polled.last_polled_at == setup.clock.now
    assert _attempts(setup)[0]["state"] == "dispatched"


def test_a_worker_polling_concurrently_with_another_never_polls_the_same_job(
    setup: _Setup,
) -> None:
    """Workers share the job store: a second worker arriving mid-poll does not poll again.

    The poll's own save lands only after the provider answers, so a read-only
    interval check let every worker that passed the job during that call poll
    it too (production 2026-12-24: ~4 polls a second per xAI video across ~40
    workers). The atomic claim makes it one poll per interval.
    """
    setup.provider.done = False
    job = _create(setup, alias="grok-video", seconds=6)
    first = _stored_engine(
        setup, InMemoryVideoOutputStore(), poll_interval_seconds=POLL_INTERVAL_SECONDS
    )
    second = _stored_engine(
        setup, InMemoryVideoOutputStore(), poll_interval_seconds=POLL_INTERVAL_SECONDS
    )
    original = first._poll_snapshot  # noqa: SLF001 - the provider call under test
    arrived: list[bool] = []

    def during_poll(
        polled: VideoJob, resolved: tuple[GatewayWireProfile, VideoProviderClient]
    ) -> VideoProviderSnapshot:
        """Run the other worker's pass once, while this poll is in flight."""
        if not arrived:
            arrived.append(True)
            second.refresh(job)  # the other worker's pass lands while this poll is in flight
        return original(polled, resolved)

    try:
        before = len(setup.provider.polls)
        with patch.object(first, "_poll_snapshot", side_effect=during_poll):
            first.refresh(job)
        assert arrived
        assert len(setup.provider.polls) == before + 1
        setup.clock.now += timedelta(seconds=POLL_INTERVAL_SECONDS)
        second.refresh(job)
        assert len(setup.provider.polls) == before + 2
    finally:
        assert first.close(5)
        assert second.close(5)


def test_racing_settlements_bill_once(setup: _Setup) -> None:
    """Two observers of the same terminal state settle the attempt exactly once."""
    job = _create(setup)
    first = setup.engine.refresh(job)
    second = setup.engine.refresh(job)  # A stale snapshot from another process.
    assert first.settled and second.settled
    assert first.billed_seconds_milli == second.billed_seconds_milli == 8_000
    (attempt,) = _attempts(setup)
    assert attempt["estimated_cost_nano_usd"] == 8 * _VEO_RATE


def test_failed_terminal_write_keeps_the_original_meter_through_shutdown(setup: _Setup) -> None:
    """A later timeout cannot replace a completed render retained after a ledger failure."""
    job = _create(setup, alias="grok-video", seconds=6)
    finish = setup.components.ledger.finish_attempt
    observed_at = setup.clock.now
    with patch.object(
        setup.components.ledger, "finish_attempt", side_effect=RuntimeError("offline")
    ) as failed:
        assert not setup.engine.refresh(job).settled
    original = failed.call_args.kwargs
    setup.clock.now += timedelta(seconds=VIDEO_JOB_SETTLEMENT_SECONDS + 1)
    setup.provider.poll_status = 503
    with patch.object(setup.components.ledger, "finish_attempt", wraps=finish) as recovered:
        assert setup.engine.close(5)
    assert recovered.call_args.kwargs == original
    jobs = setup.components.video_jobs
    assert jobs is not None
    current = jobs.load_any(video_id=job.video_id)
    assert current is not None and current.settled
    assert current.status is VideoStatus.COMPLETED
    assert current.completed_at == observed_at
    assert current.billed_seconds_milli == 5_000
    assert _attempts(setup)[0]["budget_settled_nano_usd"] == 5 * _XAI_RATE


def _unpublished_terminal(setup: _Setup, *, failed: bool = False) -> VideoJob:
    """Lose process-local ownership after real accounting commits but before job publication."""
    job = _create(setup, alias="grok-video", seconds=6)
    setup.provider.failed = failed
    jobs = setup.components.video_jobs
    assert jobs is not None
    with patch.object(jobs, "save_open", side_effect=RuntimeError("job write unavailable")):
        assert not setup.engine.refresh(job).settled
    # A process crash loses this in-memory receipt. The fresh owner below gets
    # only the durable open job and the independently committed ledger terminal.
    lost = setup.engine._pending.pop(job.video_id)
    assert lost.ledger_written
    # The durable row is the created job plus the poll claim's time (the claim
    # is its own write, so it landed although the job write failed).
    durable = jobs.load_any(video_id=job.video_id)
    assert durable is not None
    assert durable.last_polled_at == setup.clock.now
    assert durable.model_copy(update={"last_polled_at": job.last_polled_at}) == job
    setup.clock.now += timedelta(seconds=VIDEO_JOB_SETTLEMENT_SECONDS + 1)
    return durable


@pytest.mark.parametrize("failed", [False, True])
def test_fresh_owner_recovers_terminal_publication_after_accounting_commit(
    setup: _Setup, failed: bool
) -> None:
    """Replay of the same provider job closes the expired crash window without a waiver."""
    job = _unpublished_terminal(setup, failed=failed)
    before = dict(_attempts(setup)[0])
    other = _stored_engine(setup, InMemoryVideoOutputStore())
    finish = setup.components.ledger.finish_attempt
    with patch.object(setup.components.ledger, "finish_attempt", wraps=finish) as replayed:
        recovered = other.refresh(job)
    assert replayed.call_count == 2
    assert replayed.call_args_list[0].kwargs["terminal_event"].accounting_release_reservation
    assert not replayed.call_args_list[1].kwargs["terminal_event"].accounting_recovery
    assert recovered.settled
    assert recovered.status is (VideoStatus.FAILED if failed else VideoStatus.COMPLETED)
    assert recovered.billed_seconds_milli == (0 if failed else 5_000)
    assert dict(_attempts(setup)[0]) == before
    assert before["budget_settled_nano_usd"] == (0 if failed else 5 * _XAI_RATE)
    assert before["accounting_recovery"] == 0
    assert other.refresh(job) == recovered
    assert len(setup.provider.polls) == 2
    assert setup.provider.polls[0] == setup.provider.polls[1]
    assert setup.provider.polls[0].endswith(f"/videos/{job.provider_job_id}")
    assert len(setup.provider.posts) == 1
    assert other.close(5)


@pytest.mark.parametrize(
    "unavailable", ["503", "404", "410", "pending", "identity", "missing", "unknown", "expired"]
)
def test_recovery_waits_for_same_job_terminal_and_bounds_provider_reads(
    setup: _Setup, unavailable: str
) -> None:
    """Unknown, vanished or foreign observations cannot publish even an already-zero terminal."""
    job = _unpublished_terminal(setup, failed=True)
    before = dict(_attempts(setup)[0])
    other = _stored_engine(setup, InMemoryVideoOutputStore(), poll_interval_seconds=5)
    jobs = setup.components.video_jobs
    assert jobs is not None
    if unavailable == "identity":
        with patch.object(
            setup.components.ledger, "finish_attempt", side_effect=RuntimeError("offline")
        ):
            assert not other.refresh(job).settled
        assert jobs.save_open(job=job.model_copy(update={"provider_job_id": "another-job"}))
    elif unavailable == "pending":
        setup.provider.done = False
    elif unavailable in {"missing", "unknown", "expired"}:
        setup.provider.poll_payload = {"terminal_replayable": True}
        if unavailable != "missing":
            setup.provider.poll_payload["status"] = unavailable
    else:
        setup.provider.poll_status = int(unavailable)
    assert not other.refresh(job).settled
    pending = other._pending[job.video_id]
    assert pending.event is not None and pending.event.accounting_release_reservation
    polls = len(setup.provider.polls)
    assert polls == (1 if unavailable == "identity" else 2)
    other._retry_settlements()
    assert len(setup.provider.polls) == polls
    setup.clock.now += timedelta(seconds=5)
    other._poll_stop.set()
    other._retry_settlements()
    assert len(setup.provider.polls) == polls
    assert other._pending[job.video_id] is pending
    assert dict(_attempts(setup)[0]) == before
    # Restore availability before shutdown: drain must not start provider I/O.
    other._poll_stop.clear()
    setup.provider.poll_status = 200
    setup.provider.poll_payload = None
    setup.provider.done = True
    assert jobs.save_open(job=job)
    assert other.refresh(job).settled
    assert dict(_attempts(setup)[0]) == before
    assert len(setup.provider.posts) == 1
    assert other.close(5)


def test_recovered_terminal_is_retained_before_retrying_its_exact_ledger_write(
    setup: _Setup,
) -> None:
    """A lost replay acknowledgment retries the retained receipt without another provider poll."""
    job = _unpublished_terminal(setup)
    before = dict(_attempts(setup)[0])
    other = _stored_engine(setup, InMemoryVideoOutputStore())
    finish = setup.components.ledger.finish_attempt

    def lose_exact_ack(
        *,
        attempt_id: str,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool,
    ) -> None:
        """Commit exact replay before losing its acknowledgment; let typed supersession through."""
        finish(
            attempt_id=attempt_id,
            terminal_event=terminal_event,
            failure=failure,
            finalize_request=finalize_request,
        )
        raise RuntimeError("exact replay acknowledgment lost")

    with patch.object(setup.components.ledger, "finish_attempt", side_effect=lose_exact_ack):
        assert not other.refresh(job).settled
    retained = other._pending[job.video_id]
    assert retained.require_ledger_replay
    assert not retained.ledger_written
    assert retained.closed.billed_seconds_milli == 5_000
    setup.provider.poll_status = 503
    assert other.close(5)
    assert len(setup.provider.polls) == 2
    assert len(setup.provider.posts) == 1
    assert dict(_attempts(setup)[0]) == before


def test_conflicting_recovered_meter_keeps_ownership_without_repolling(setup: _Setup) -> None:
    """A different meter cannot rewrite the original terminal or publish a job."""
    job = _unpublished_terminal(setup)
    before = dict(_attempts(setup)[0])
    other = _stored_engine(setup, InMemoryVideoOutputStore())
    setup.provider.xai_duration = 6
    assert not other.refresh(job).settled
    retained = other._pending[job.video_id]
    assert retained.closed.billed_seconds_milli == 6_000
    assert retained.require_ledger_replay
    setup.provider.xai_duration = 5
    other._retry_settlements()
    assert other._pending[job.video_id] is retained
    assert not retained.ledger_written
    assert dict(_attempts(setup)[0]) == before
    assert len(setup.provider.polls) == 2
    assert len(setup.provider.posts) == 1
    assert other._poller is None  # This unresolved owner has not started a background thread.


@pytest.mark.parametrize("meter", ["unknown", "partial", "estimated"])
def test_ordinary_unresolved_terminal_does_not_authorize_provider_recovery(
    setup: _Setup, meter: str
) -> None:
    """A generic waiver rejection retains ownership and never polls or changes uncertain money."""
    job = _create(setup, alias="grok-video", seconds=6)
    failure = GatewayFailure(
        failure_class=GatewayFailureClass.PROVIDER_INTERNAL, safe_message="provider failed"
    )
    estimated = meter == "estimated"
    event = GatewayEvent(
        kind=GatewayEventKind.INCOMPLETE if estimated else GatewayEventKind.FAILED,
        sequence_number=0,
        failure=None if estimated else failure,
        usage=None
        if meter == "unknown"
        else GatewayUsage(input_tokens=19, output_tokens=7 if estimated else None),
        usage_estimated=estimated,
        usage_unreported_truncation=estimated,
    )
    setup.components.ledger.finish_attempt(
        attempt_id=job.attempt_id,
        terminal_event=event,
        failure=failure,
    )
    before = dict(_attempts(setup)[0])
    other = _stored_engine(setup, InMemoryVideoOutputStore())
    setup.clock.now += timedelta(seconds=VIDEO_JOB_SETTLEMENT_SECONDS + 1)
    assert not other.refresh(job).settled
    retained = other._pending[job.video_id]
    assert retained.event is not None and retained.event.accounting_release_reservation
    other._retry_settlements()
    assert other._pending[job.video_id] is retained
    assert not retained.ledger_written
    assert dict(_attempts(setup)[0]) == before
    assert not setup.provider.polls
    assert len(setup.provider.posts) == 1
    assert other._poller is None


@pytest.mark.parametrize("partial", [False, True])
def test_published_unresolved_winner_retires_only_the_obsolete_waiver(
    setup: _Setup, partial: bool
) -> None:
    """A settled job supersedes the local waiver while durable unknown liability stays intact."""
    job = _create(setup, alias="grok-video", seconds=6)
    other = _stored_engine(setup, InMemoryVideoOutputStore())
    setup.clock.now += timedelta(seconds=VIDEO_JOB_SETTLEMENT_SECONDS + 1)
    with patch.object(
        setup.components.ledger, "finish_attempt", side_effect=RuntimeError("offline")
    ):
        assert not setup.engine.refresh(job).settled
    pending = setup.engine._pending[job.video_id]
    failure = GatewayFailure(
        failure_class=GatewayFailureClass.PROVIDER_INTERNAL, safe_message="provider failed"
    )
    # A competing owner can publish an ordinary provider terminal without the
    # local recovery capability, including records from an older writer.
    event = GatewayEvent(
        kind=GatewayEventKind.FAILED,
        sequence_number=0,
        failure=failure,
        usage=GatewayUsage(input_tokens=19) if partial else None,
    )
    other._settle_created(job, event, failure, finalize=True, settled_milli=None)
    jobs = setup.components.video_jobs
    assert jobs is not None
    winner = jobs.load_any(video_id=job.video_id)
    assert winner is not None and winner.settled
    assert winner.billed_seconds_milli is None
    before = dict(_attempts(setup)[0])
    assert before["accounting_recovery"] == 0
    assert before["estimated_cost_nano_usd"] is None
    assert before["budget_settled_nano_usd"] == job.reserved_nano_usd
    # A generic write failure still proves nothing, even with a published job.
    with patch.object(
        setup.components.ledger, "finish_attempt", side_effect=RuntimeError("offline")
    ):
        setup.engine._retry_settlements()
    assert setup.engine._pending[job.video_id] is pending
    assert not setup.engine.idle
    # Nor may the typed rejection accept a job belonging to another attempt.
    with patch.object(
        jobs, "load_any", return_value=winner.model_copy(update={"attempt_id": "other"})
    ):
        setup.engine._retry_settlements()
    assert setup.engine._pending[job.video_id] is pending
    assert setup.engine.refresh(job) == winner
    assert job.video_id not in setup.engine._pending
    assert setup.engine.idle
    assert dict(_attempts(setup)[0]) == before
    assert not setup.provider.polls
    assert len(setup.provider.posts) == 1
    assert other.close(5)
    assert setup.engine.close(5)


def test_another_owner_timeout_cannot_discard_a_retained_exact_completion(setup: _Setup) -> None:
    """A durable local timeout preserves the exact receipt another owner still must commit."""
    jobs = setup.components.video_jobs
    assert jobs is not None
    other = _stored_engine(setup, InMemoryVideoOutputStore())
    job = _create(setup, alias="grok-video", seconds=6)
    try:
        with patch.object(
            setup.components.ledger, "finish_attempt", side_effect=RuntimeError("offline")
        ):
            assert not setup.engine.refresh(job).settled
        assert job.video_id in setup.engine._pending
        setup.clock.now += timedelta(seconds=VIDEO_JOB_SETTLEMENT_SECONDS + 1)
        timed_out = other.refresh(job)
        assert timed_out.settled
        assert timed_out.status is VideoStatus.FAILED
        assert timed_out.error_code == "timeout"
        assert timed_out.billed_seconds_milli is None
        (attempt,) = _attempts(setup)
        assert attempt["failure_class"] == "timeout"
        assert attempt["accounting_recovery"] == 1
        assert attempt["usage_source"] == "unknown"
        assert attempt["estimated_cost_nano_usd"] is None
        assert attempt["budget_settled_nano_usd"] == 0
        with patch.object(
            setup.components.ledger, "finish_attempt", side_effect=RuntimeError("offline")
        ):
            setup.engine._retry_settlements()
        assert job.video_id in setup.engine._pending
        setup.engine._retry_settlements()
        assert job.video_id not in setup.engine._pending
        assert setup.engine.close(5)
        assert other.close(5)
        assert jobs.load_any(video_id=job.video_id) == timed_out
        (attempt,) = _attempts(setup)
        assert attempt["state"] == "failed"
        assert attempt["failure_class"] == "timeout"
        assert attempt["usage_source"] == "observed"
        assert attempt["billed_quantity_milli"] == 5_000
        assert attempt["estimated_cost_nano_usd"] == 5 * _XAI_RATE
        assert attempt["budget_settled_nano_usd"] == 0
        assert len(setup.provider.posts) == 1
    finally:
        assert other.close(5)


@pytest.mark.parametrize("provenance", ["cleanup", "crash", "provider"])
@pytest.mark.parametrize("winner_during_retry", [False, True])
def test_retained_timeout_waiver_outlives_a_competing_exact_job(
    setup: _Setup, provenance: str, winner_during_retry: bool
) -> None:
    """A published exact job cannot acknowledge or silently defeat a retained customer waiver."""
    jobs = setup.components.video_jobs
    assert jobs is not None
    other = _stored_engine(setup, InMemoryVideoOutputStore())
    budgets = SQLiteBudgetStore(setup.database)
    period = datetime.now(UTC).strftime("%Y-%m")
    budgets.set_limit(
        organization_id=setup.components.organization_id,
        period=period,
        scope=BudgetScope(kind=BudgetScopeKind.TEAM),
        limit_nano_usd=2_000_000_000,
    )
    job = _create(setup, alias="grok-video", seconds=6)
    finish = setup.components.ledger.finish_attempt
    observed_at = setup.clock.now
    winners: list[VideoJob] = []
    if provenance == "cleanup":
        failure = GatewayFailure(
            failure_class=GatewayFailureClass.INTERNAL, safe_message="dispatch unconfirmed"
        )
        finish(
            attempt_id=job.attempt_id,
            terminal_event=GatewayEvent.for_accounting_recovery(failure=failure),
            failure=failure,
        )
    elif provenance == "crash":
        with sqlite3.connect(setup.database) as connection:
            (deadline,) = connection.execute(
                "SELECT deadline_at FROM gateway_requests WHERE request_id = ?", (job.request_id,)
            ).fetchone()
        clock = FakeLedgerClock()
        clock.wall = datetime.fromisoformat(deadline) + timedelta(seconds=1)
        recovery = SQLiteAttemptLedger(setup.database, clock=clock)
        assert recovery.reconcile_crashed_requests(cleanup_grace=timedelta()) == (0, 1)
    else:
        assert provenance == "provider"

    def publish_winner() -> None:
        """Let a second owner commit the actual provider meter and terminal job."""
        setup.clock.now = observed_at
        winner = other.refresh(job)
        assert winner.settled
        assert winner.status is VideoStatus.COMPLETED
        assert winner.billed_seconds_milli == 5_000
        winners.append(winner)

    def fail_waiver_after_winner(
        *,
        attempt_id: str,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool,
    ) -> None:
        """Fail the waiver independently of the second owner's successful exact settlement."""
        assert terminal_event is not None
        if terminal_event.accounting_release_reservation:
            if winner_during_retry:
                publish_winner()
            raise RuntimeError("waiver write unavailable")
        finish(
            attempt_id=attempt_id,
            terminal_event=terminal_event,
            failure=failure,
            finalize_request=finalize_request,
        )

    try:
        setup.clock.now += timedelta(seconds=VIDEO_JOB_SETTLEMENT_SECONDS + 1)
        with patch.object(
            setup.components.ledger, "finish_attempt", side_effect=RuntimeError("offline")
        ):
            assert not setup.engine.refresh(job).settled
        retained = setup.engine._pending[job.video_id]
        assert retained.event is not None and retained.event.accounting_release_reservation
        assert not retained.ledger_written
        if not winner_during_retry:
            publish_winner()
        with patch.object(
            setup.components.ledger, "finish_attempt", side_effect=fail_waiver_after_winner
        ):
            setup.engine._retry_settlements()
        assert setup.engine._pending[job.video_id] is retained
        assert not retained.ledger_written
        assert _attempts(setup)[0]["budget_settled_nano_usd"] == 5 * _XAI_RATE
        with patch.object(setup.components.ledger, "finish_attempt", wraps=finish) as retried:
            setup.engine._retry_settlements()
        assert retried.call_count == 1
        assert retried.call_args.kwargs["terminal_event"] is retained.event
        assert job.video_id not in setup.engine._pending
        assert setup.engine.close(5)
        assert other.close(5)
        assert len(winners) == 1
        assert jobs.load_any(video_id=job.video_id) == winners[0]
        (attempt,) = _attempts(setup)
        assert (
            attempt["state"]
            == {"cleanup": "failed", "crash": "unknown_after_crash", "provider": "completed"}[
                provenance
            ]
        )
        assert attempt["accounting_recovery"] == (1 if provenance == "cleanup" else 0)
        assert attempt["usage_source"] == "observed"
        assert attempt["billed_quantity_milli"] == 5_000
        assert attempt["estimated_cost_nano_usd"] == 5 * _XAI_RATE
        charge = 5 * _XAI_RATE if provenance == "provider" else 0
        assert attempt["budget_settled_nano_usd"] == charge
        (allocation,) = budgets.remaining(
            organization_id=setup.components.organization_id, period=period
        )
        assert allocation.reserved_nano_usd == 0
        assert allocation.settled_nano_usd == charge
        assert allocation.unknown_cost_attempts == 0
        assert len(setup.provider.posts) == 1
    finally:
        assert other.close(5)


@pytest.mark.parametrize("rejection", ["submit", "poll"])
def test_actual_provider_zero_remains_an_immutable_settlement(
    setup: _Setup,
    rejection: str,
) -> None:
    """Provider rejection and failed-render evidence cannot become a recovery charge."""
    if rejection == "submit":
        setup.provider.submits = [400]
        with pytest.raises(NativeBridgeError):
            _create(setup, alias="grok-video", seconds=6)
    else:
        job = _create(setup, alias="grok-video", seconds=6)
        with patch.object(
            setup.provider,
            "handle",
            return_value=httpx.Response(
                200,
                json={"status": "failed", "error": "provider reported render failure"},
            ),
        ):
            failed = setup.engine.refresh(job)
        assert failed.settled
        assert failed.status is VideoStatus.FAILED
        assert failed.billed_seconds_milli == 0
    (before,) = _attempts(setup)
    assert before["usage_source"] == "observed"
    assert before["accounting_recovery"] == 0
    assert before["billed_quantity_milli"] == 0
    assert before["estimated_cost_nano_usd"] == 0
    assert before["budget_settled_nano_usd"] == 0
    with sqlite3.connect(setup.database) as connection:
        (attempt_id,) = connection.execute("SELECT attempt_id FROM gateway_attempts").fetchone()
    with pytest.raises(GatewayLedgerError, match="differs from durable accounting evidence"):
        setup.components.ledger.finish_attempt(
            attempt_id=attempt_id,
            terminal_event=GatewayEvent(
                kind=GatewayEventKind.COMPLETED,
                sequence_number=0,
                usage=GatewayUsage(
                    billed_units=BilledUnits(
                        kind=BilledUnitKind.VIDEO_SECOND,
                        variant="720p",
                        quantity_milli=5_000,
                    )
                ),
            ),
            failure=None,
        )
    (after,) = _attempts(setup)
    assert dict(after) == dict(before)


@pytest.mark.parametrize("outcome", [400, httpx.ReadTimeout])
def test_failed_create_settlement_retains_exact_rejection_or_unknown_usage(
    setup: _Setup, outcome: int | type[Exception]
) -> None:
    """Create failures retain their original known-zero or unknown terminal evidence."""
    setup.provider.submits = [outcome]
    finish = setup.components.ledger.finish_attempt
    with patch.object(
        setup.components.ledger, "finish_attempt", side_effect=RuntimeError("offline")
    ) as failed:
        with pytest.raises(NativeBridgeError):
            _create(setup, alias="grok-video", seconds=6)
        assert not setup.engine.close(0.01)
    original = failed.call_args.kwargs
    with patch.object(setup.components.ledger, "finish_attempt", wraps=finish) as recovered:
        assert setup.engine.close(5)
    assert recovered.call_args.kwargs == original
    assert len(setup.provider.posts) == 1
    (attempt,) = _attempts(setup)
    if isinstance(outcome, int):
        assert attempt["billed_quantity_milli"] == 0
        assert attempt["budget_settled_nano_usd"] == 0
    else:
        assert attempt["usage_source"] == "unknown"
        assert attempt["budget_settled_nano_usd"] == 6 * _XAI_RATE


def test_failed_create_request_finish_is_owned_by_shutdown(setup: _Setup) -> None:
    """An admitted unsupported duration retains its no-effects certificate until committed."""
    finish = setup.components.ledger.finish_request
    with patch.object(
        setup.components.ledger, "finish_request", side_effect=RuntimeError("offline")
    ) as failed:
        with pytest.raises(NativeBridgeError):
            _create(setup, alias="grok-video", seconds=16)
        assert not setup.engine.idle
        assert not setup.engine.close(0.01)
    original = failed.call_args.kwargs
    with patch.object(setup.components.ledger, "finish_request", wraps=finish) as recovered:
        assert setup.engine.close(5)
    assert setup.engine.idle
    assert recovered.call_args.kwargs == original
    assert original["certify_no_effects"] is True
    assert not _attempts(setup) and not setup.provider.posts
    with sqlite3.connect(setup.database) as connection:
        assert connection.execute("SELECT terminal_state FROM gateway_requests").fetchall() == [
            ("failed",)
        ]


def test_retained_rejection_cannot_finalize_the_next_video_rung(setup: _Setup) -> None:
    """A delayed known-zero first rung keeps its non-final settlement across failover."""
    setup.provider.submits = [503, None]
    finish = setup.components.ledger.finish_attempt
    with patch.object(
        setup.components.ledger, "finish_attempt", side_effect=RuntimeError("offline")
    ):
        job = _create(setup)
    assert len(setup.provider.posts) == 2
    with patch.object(setup.components.ledger, "finish_attempt", wraps=finish) as recovered:
        setup.engine._retry_settlements()
        assert recovered.call_args.kwargs["finalize_request"] is False
    first, second = _attempts(setup)
    assert first["budget_settled_nano_usd"] == 0
    assert second["state"] == "dispatched"
    assert setup.engine.refresh(job).settled
    assert _attempts(setup)[1]["budget_settled_nano_usd"] == 8 * _VEO_RATE


def test_shutdown_retains_a_create_before_its_terminal_write(setup: _Setup) -> None:
    """An active provider submit cannot outlive the recovery owner that receives its failure."""
    entered, release = threading.Event(), threading.Event()
    handle = setup.provider.handle
    setup.provider.submits = [400]
    errors: list[NativeBridgeError] = []

    def blocked_submit(request: httpx.Request) -> httpx.Response:
        """Pause the provider response until close has attempted its bounded join."""
        entered.set()
        assert release.wait(5)
        return handle(request)

    def create() -> None:
        """Finish a rejected create through the real ledger and job store."""
        try:
            _create(setup, alias="grok-video", seconds=6)
        except NativeBridgeError as error:
            errors.append(error)

    with patch.object(setup.provider, "handle", side_effect=blocked_submit):
        worker = threading.Thread(target=create)
        worker.start()
        try:
            assert entered.wait(5)
            assert not setup.engine.close(0.01)
        finally:
            release.set()
            worker.join(5)
        assert not worker.is_alive()
    assert len(errors) == 1
    assert setup.engine.close(5)
    assert _attempts(setup)[0]["budget_settled_nano_usd"] == 0


def test_job_store_retry_does_not_repeat_acknowledged_accounting(setup: _Setup) -> None:
    """Once accounting succeeds, only the exact terminal job write is retried."""
    job = _create(setup)
    jobs = setup.components.video_jobs
    assert jobs is not None
    with patch.object(
        setup.components.ledger, "finish_attempt", wraps=setup.components.ledger.finish_attempt
    ) as finish:
        with patch.object(jobs, "save_open", side_effect=RuntimeError("offline")):
            assert not setup.engine.refresh(job).settled
        assert setup.engine.close(5)
        assert finish.call_count == 1
    assert _attempts(setup)[0]["budget_settled_nano_usd"] == 8 * _VEO_RATE


@pytest.mark.parametrize("delay_winner_job", [False, True])
def test_another_engine_settlement_winner_releases_the_losing_retry_owner(
    setup: _Setup, delay_winner_job: bool
) -> None:
    """Without a fresh provider receipt, timeout recovery waits for the durable job winner."""
    job = _create(setup, alias="grok-video", seconds=6)
    other = _stored_engine(setup, InMemoryVideoOutputStore())
    jobs = setup.components.video_jobs
    assert jobs is not None
    finish = setup.components.ledger.finish_attempt
    observed_at = setup.clock.now
    setup.clock.now += timedelta(seconds=VIDEO_JOB_SETTLEMENT_SECONDS + 1)
    winner_started = False

    def finish_after_winner(
        *,
        attempt_id: str,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool,
    ) -> None:
        """Commit another engine's completion after the loser's initial durable read."""
        nonlocal winner_started
        if not winner_started:
            winner_started = True
            setup.clock.now = observed_at
            if delay_winner_job:
                with patch.object(jobs, "save_open", side_effect=RuntimeError("offline")):
                    assert not other.refresh(job).settled
                # Preserve the pending-winner scenario: fresh provider evidence
                # cannot reconstruct its job before the original owner publishes.
                setup.provider.poll_status = 503
            else:
                assert other.refresh(job).settled
        finish(
            attempt_id=attempt_id,
            terminal_event=terminal_event,
            failure=failure,
            finalize_request=finalize_request,
        )

    with patch.object(setup.components.ledger, "finish_attempt", side_effect=finish_after_winner):
        result = setup.engine.refresh(job)
    if delay_winner_job:
        assert not result.settled
        assert not setup.engine.close(0.01)
    else:
        assert result.settled and result.status is VideoStatus.COMPLETED
        assert result.billed_seconds_milli == 5_000
    assert other.close(5)
    assert setup.engine.close(5)
    current = jobs.load_any(video_id=job.video_id)
    assert current is not None and current.settled
    assert current.status is VideoStatus.COMPLETED
    assert current.billed_seconds_milli == 5_000
    (attempt,) = _attempts(setup)
    assert attempt["state"] == "completed"
    assert attempt["billed_quantity_milli"] == 5_000
    assert attempt["budget_settled_nano_usd"] == 5 * _XAI_RATE


def test_late_provider_acceptance_recovers_after_another_owner_commits_unknown(
    setup: _Setup,
) -> None:
    """An interrupted job publication cannot strand the late provider's exact video units."""
    jobs = setup.components.video_jobs
    assert jobs is not None
    other = _stored_engine(setup, InMemoryVideoOutputStore())
    budgets = SQLiteBudgetStore(setup.database)
    period = datetime.now(UTC).strftime("%Y-%m")
    budgets.set_limit(
        organization_id=setup.components.organization_id,
        period=period,
        scope=BudgetScope(kind=BudgetScopeKind.TEAM),
        limit_nano_usd=2_000_000_000,
    )
    handle = setup.provider.handle

    def accept_after_unknown_cleanup(request: httpx.Request) -> httpx.Response:
        """Let the other owner commit unknown usage before this submit returns its ID."""
        if request.method == "POST":
            (open_job,) = jobs.open_jobs(limit=2)
            assert open_job.provider_job_id is None
            setup.clock.now += timedelta(seconds=DISPATCH_GRACE_SECONDS + 1)
            with patch.object(jobs, "save_open", side_effect=RuntimeError("job write unavailable")):
                assert not other.refresh(open_job).settled
            (attempt,) = _attempts(setup)
            assert attempt["state"] == "failed"
            assert attempt["failure_class"] == "internal"
            assert attempt["usage_source"] == "unknown"
            assert attempt["accounting_recovery"] == 1
            assert attempt["budget_settled_nano_usd"] == 6 * _XAI_RATE
        return handle(request)

    try:
        with patch.object(setup.provider, "handle", side_effect=accept_after_unknown_cleanup):
            accepted = _create(setup, alias="grok-video", seconds=6)
        assert accepted.provider_job_id is not None
        current = jobs.load_any(video_id=accepted.video_id)
        assert current is not None and not current.settled
        assert current.provider_job_id == accepted.provider_job_id
        completed = setup.engine.refresh(current)
        assert completed.settled
        assert completed.status is VideoStatus.COMPLETED
        assert completed.billed_seconds_milli == 5_000
        assert setup.engine.refresh(completed) == completed
        assert other.close(5)
        assert len(setup.provider.posts) == 1
        (attempt,) = _attempts(setup)
        assert attempt["state"] == "failed"  # Original cleanup delivery evidence survives.
        assert attempt["accounting_recovery"] == 1
        assert attempt["usage_source"] == "observed"
        assert attempt["billed_quantity_milli"] == 5_000
        assert attempt["estimated_cost_nano_usd"] == 5 * _XAI_RATE
        assert attempt["budget_settled_nano_usd"] == 5 * _XAI_RATE
        allocation = budgets.remaining(
            organization_id=setup.components.organization_id,
            period=period,
        )[0]
        assert allocation.reserved_nano_usd == 0
        assert allocation.settled_nano_usd == 5 * _XAI_RATE
        assert allocation.unknown_cost_attempts == 0
    finally:
        assert other.close(5)


@pytest.mark.parametrize("publish_unknown", [False, True])
def test_retained_exact_meter_outlives_competing_unknown_job_publication(
    setup: _Setup,
    publish_unknown: bool,
) -> None:
    """A settled unknown job cannot acknowledge another owner's retained exact video meter."""
    jobs = setup.components.video_jobs
    assert jobs is not None
    other = _stored_engine(setup, InMemoryVideoOutputStore())
    entered_submit, release_submit = threading.Event(), threading.Event()
    entered_unknown, release_unknown = threading.Event(), threading.Event()
    handle, finish, save = (
        setup.provider.handle,
        setup.components.ledger.finish_attempt,
        jobs.save_open,
    )
    accepted: list[VideoJob] = []
    cleaned: list[VideoJob] = []
    errors: list[BaseException] = []

    def blocked_submit(request: httpx.Request) -> httpx.Response:
        """Keep the first provider acceptance outstanding while cleanup starts."""
        if request.method == "POST":
            entered_submit.set()
            assert release_submit.wait(5)
        return handle(request)

    def interrupted_accounting(
        *,
        attempt_id: str,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool,
    ) -> None:
        """Delay unknown cleanup and reject the first owner's exact completion write."""
        assert terminal_event is not None
        if terminal_event.accounting_recovery:
            entered_unknown.set()
            assert release_unknown.wait(5)
        else:
            raise RuntimeError("exact accounting temporarily unavailable")
        finish(
            attempt_id=attempt_id,
            terminal_event=terminal_event,
            failure=failure,
            finalize_request=finalize_request,
        )

    def save_competing_job(*, job: VideoJob) -> bool:
        """Exercise both publication outcomes after the competing ledger write commits."""
        if not publish_unknown and job.settled and job.billed_seconds_milli is None:
            raise RuntimeError("unknown job publication unavailable")
        return save(job=job)

    def create() -> None:
        """Run the actual provider submit and persist its late returned job ID."""
        try:
            accepted.append(_create(setup, alias="grok-video", seconds=6))
        except BaseException as error:  # noqa: BLE001 - expose thread failures to the test.
            errors.append(error)

    def clean_unknown(job: VideoJob) -> None:
        """Let the second engine own the unconfirmed dispatch cleanup."""
        try:
            cleaned.append(other.refresh(job))
        except BaseException as error:  # noqa: BLE001 - expose thread failures to the test.
            errors.append(error)

    creator = threading.Thread(target=create)
    cleanup: threading.Thread | None = None
    try:
        with (
            patch.object(setup.provider, "handle", side_effect=blocked_submit),
            patch.object(
                setup.components.ledger, "finish_attempt", side_effect=interrupted_accounting
            ),
            patch.object(jobs, "save_open", side_effect=save_competing_job),
        ):
            creator.start()
            try:
                assert entered_submit.wait(5)
                (open_job,) = jobs.open_jobs(limit=2)
                assert open_job.provider_job_id is None
                setup.clock.now += timedelta(seconds=DISPATCH_GRACE_SECONDS + 1)
                cleanup = threading.Thread(target=clean_unknown, args=(open_job,))
                cleanup.start()
                assert entered_unknown.wait(5)
                release_submit.set()
                creator.join(5)
                assert not creator.is_alive()
                assert not errors
                (job,) = accepted
                assert job.provider_job_id is not None
                assert not setup.engine.refresh(job).settled
                assert job.video_id in setup.engine._pending
            finally:
                release_submit.set()
                release_unknown.set()
                creator.join(5)
                if cleanup is not None:
                    cleanup.join(5)
        assert cleanup is not None and not cleanup.is_alive()
        assert not errors
        (unknown,) = cleaned
        assert unknown.settled is publish_unknown
        (attempt,) = _attempts(setup)
        assert attempt["usage_source"] == "unknown"
        assert attempt["accounting_recovery"] == 1
        assert attempt["budget_settled_nano_usd"] == 6 * _XAI_RATE
        # Even a published unknown winner cannot release an exact meter while
        # its reconciliation write is still failing.
        with patch.object(
            setup.components.ledger, "finish_attempt", side_effect=RuntimeError("offline")
        ):
            setup.engine._retry_settlements()
        assert job.video_id in setup.engine._pending
        setup.engine._retry_settlements()
        assert job.video_id not in setup.engine._pending
        assert setup.engine.close(5)
        assert other.close(5)
        current = jobs.load_any(video_id=job.video_id)
        assert current is not None and current.settled
        assert current.status is (VideoStatus.FAILED if publish_unknown else VideoStatus.COMPLETED)
        assert current.billed_seconds_milli == (None if publish_unknown else 5_000)
        (attempt,) = _attempts(setup)
        assert attempt["state"] == "failed"
        assert attempt["failure_class"] == "internal"
        assert attempt["usage_source"] == "observed"
        assert attempt["billed_quantity_milli"] == 5_000
        assert attempt["estimated_cost_nano_usd"] == 5 * _XAI_RATE
        assert attempt["budget_settled_nano_usd"] == 5 * _XAI_RATE
        assert len(setup.provider.posts) == 1
    finally:
        release_submit.set()
        release_unknown.set()
        if creator.ident is not None:
            creator.join(5)
        if cleanup is not None:
            cleanup.join(5)
        assert other.close(5)


def test_stale_waiter_observes_the_settled_winner_after_deadline(setup: _Setup) -> None:
    """Concurrent stale readers cannot replace completion with a later timeout."""
    job = _create(setup)
    entered = threading.Event()
    release = threading.Event()
    finish = setup.components.ledger.finish_attempt
    results: list[VideoJob] = []

    def blocked_finish(
        *,
        attempt_id: str,
        terminal_event: GatewayEvent | None,
        failure: GatewayFailure | None,
        finalize_request: bool,
    ) -> None:
        """Hold the first completed observation while a stale reader starts waiting."""
        entered.set()
        assert release.wait(5)
        finish(
            attempt_id=attempt_id,
            terminal_event=terminal_event,
            failure=failure,
            finalize_request=finalize_request,
        )

    with patch.object(
        setup.components.ledger, "finish_attempt", side_effect=blocked_finish
    ) as calls:
        first = threading.Thread(target=lambda: results.append(setup.engine.refresh(job)))
        second = threading.Thread(target=lambda: results.append(setup.engine.refresh(job)))
        first.start()
        try:
            assert entered.wait(5)
            second.start()
            setup.clock.now += timedelta(seconds=VIDEO_JOB_SETTLEMENT_SECONDS + 1)
        finally:
            release.set()
            first.join(5)
            if second.ident is not None:
                second.join(5)
        assert calls.call_count == 1
    assert len(results) == 2
    assert all(result.settled and result.status is VideoStatus.COMPLETED for result in results)
    assert setup.engine.close(5)


def test_shutdown_joins_active_poll_and_does_not_start_the_next_job(setup: _Setup) -> None:
    """The owned poller completes its current observation and stops the open-job batch."""
    _create(setup)
    _create(setup)
    entered = threading.Event()
    release = threading.Event()
    handle = setup.provider.handle
    polls: list[str] = []

    def blocked_poll(request: httpx.Request) -> httpx.Response:
        """Retain one in-progress provider response across a bounded close."""
        polls.append(str(request.url))
        entered.set()
        assert release.wait(5)
        return handle(request)

    with patch.object(setup.provider, "handle", side_effect=blocked_poll):
        thread = setup.engine.start_poller(interval_seconds=0.01)
        try:
            assert entered.wait(5)
            assert not setup.engine.close(0.01)
        finally:
            release.set()
        assert setup.engine.close(5)
        assert not thread.is_alive()
    assert len(polls) == 1
    assert sorted(row["state"] for row in _attempts(setup)) == ["completed", "dispatched"]


def test_xai_bills_the_rendered_seconds_never_more_than_requested(setup: _Setup) -> None:
    """Verify xAI reports the rendered length: a shorter render bills only its seconds."""
    job = _create(setup, alias="grok-video", seconds=6)
    assert job.dialect == "xai_videos"
    assert setup.provider.posts == ["https://api.x.ai/v1/videos/generations"]
    assert _attempts(setup)[0]["budget_reserved_nano_usd"] == 6 * _XAI_RATE
    settled = setup.engine.refresh(job)
    assert settled.billed_seconds_milli == 5_000
    assert _attempts(setup)[0]["estimated_cost_nano_usd"] == 5 * _XAI_RATE
    fetch = setup.engine.content(
        organization_id=job.organization_id,
        identity_id=job.identity_id,
        video_id=job.video_id,
        variant="video",
    )
    assert fetch.url == "https://vidgen.x.ai/v.mp4"
    assert fetch.headers == {}


def test_a_video_claim_without_a_video_second_card_is_excluded(setup: _Setup) -> None:
    """Startup excludes an alias whose video claim could never bill."""
    excluded = dict(setup.components.unavailable_aliases)
    assert "veo-unpriced" in excluded
    assert "video_second unit card" in excluded["veo-unpriced"]


@pytest.mark.parametrize(
    ("mutate", "status"),
    [
        (lambda job: job.model_copy(update={"status": VideoStatus.IN_PROGRESS}), 400),
        (lambda job: job, 400),
    ],
)
def test_content_requires_a_completed_job(
    setup: _Setup, mutate: Callable[[VideoJob], VideoJob], status: int
) -> None:
    """A job that is not completed has nothing to download yet."""
    setup.provider.done = False
    job = mutate(_create(setup))
    with pytest.raises(NativeBridgeError) as refused:
        setup.engine.content(
            organization_id=job.organization_id,
            identity_id=job.identity_id,
            video_id=job.video_id,
            variant="video",
        )
    assert _status_of(refused.value) == status


def test_only_the_video_variant_is_served(setup: _Setup) -> None:
    """Thumbnail and spritesheet variants are refused by name."""
    job = _create(setup)
    with pytest.raises(NativeBridgeError) as refused:
        setup.engine.content(
            organization_id=job.organization_id,
            identity_id=job.identity_id,
            video_id=job.video_id,
            variant="thumbnail",
        )
    assert json.loads(refused.value.public_error_json)["param"] == "variant"


class _BrokenOutputs(InMemoryVideoOutputStore):
    """An output store whose upload destinations cannot be minted."""

    def upload_target(self, *, video_id: str, organization_id: str) -> VideoUploadTarget:
        """Fail every mint."""
        raise RuntimeError("bucket unavailable")


def _stored_engine(
    setup: _Setup, outputs: VideoOutputStore, *, poll_interval_seconds: float = 0
) -> VideoEngine:
    """A second engine over the same seams with host output storage installed."""

    def http() -> httpx.Client:
        """Build one client over the scripted transport."""
        return httpx.Client(transport=httpx.MockTransport(setup.provider.handle))

    assert setup.components.video_jobs is not None
    return VideoEngine(
        components=setup.components,
        ledger=setup.components.ledger,
        jobs=setup.components.video_jobs,
        clients=default_video_clients(http=http),
        clock=setup.clock,
        poll_interval_seconds=poll_interval_seconds,
        outputs=outputs,
    )


def _create_on(engine: VideoEngine, setup: _Setup, alias: str, seconds: int) -> VideoJob:
    """Create one 720p landscape job through ``engine``."""
    return engine.create(
        raw_key=setup.raw_key,
        alias=alias,
        request=VideoRequest(prompt="a test clip", seconds=seconds, size="1280x720"),
        reference_image=None,
        client_headers={},
    )


def test_an_xai_job_uploads_to_host_storage_and_is_served_from_it(setup: _Setup) -> None:
    """With a store installed, xAI gets ``output.upload_url`` and content streams from the store."""
    outputs = InMemoryVideoOutputStore()
    engine = _stored_engine(setup, outputs)
    job = _create_on(engine, setup, "grok-video", 6)
    assert job.output_stored and outputs.minted == [job.video_id]
    upload = f"https://videos.invalid/upload/{job.organization_id}/{job.video_id}.mp4"
    assert setup.provider.bodies[0]["output"] == {"upload_url": upload}
    outputs.put(video_id=job.video_id, organization_id=job.organization_id, data=b"mp4")
    settled = engine.refresh(job)
    assert (settled.status, settled.content_url, settled.billed_seconds_milli) == (
        VideoStatus.COMPLETED,
        None,
        5_000,
    )
    assert _attempts(setup)[0]["estimated_cost_nano_usd"] == 5 * _XAI_RATE
    fetch = engine.content(
        organization_id=job.organization_id,
        identity_id=job.identity_id,
        video_id=job.video_id,
        variant="video",
    )
    assert fetch.url == f"https://videos.invalid/download/{job.organization_id}/{job.video_id}.mp4"
    engine.delete(
        organization_id=job.organization_id, identity_id=job.identity_id, video_id=job.video_id
    )
    assert outputs.stored(video_id=job.video_id, organization_id=job.organization_id) is None


def test_a_done_generation_whose_upload_never_arrived_bills_zero(setup: _Setup) -> None:
    """``done`` without the object in host storage fails the job at $0."""
    engine = _stored_engine(setup, InMemoryVideoOutputStore())
    job = _create_on(engine, setup, "grok-video", 6)
    settled = engine.refresh(job)
    assert (settled.status, settled.error_code, settled.billed_seconds_milli) == (
        VideoStatus.FAILED,
        "video_upload_missing",
        0,
    )
    assert _attempts(setup)[0]["estimated_cost_nano_usd"] == 0
    with pytest.raises(NativeBridgeError):
        engine.content(
            organization_id=job.organization_id,
            identity_id=job.identity_id,
            video_id=job.video_id,
            variant="video",
        )


def test_veo_ignores_host_storage(setup: _Setup) -> None:
    """Veo cannot upload to a caller URL, so its jobs keep the provider download."""
    outputs = InMemoryVideoOutputStore()
    job = _create_on(_stored_engine(setup, outputs), setup, "veo", 8)
    assert not job.output_stored and outputs.minted == []
    assert "output" not in setup.provider.bodies[0]


def test_an_unmintable_upload_destination_settles_unsent_at_zero(setup: _Setup) -> None:
    """A store that cannot mint fails the rung before any provider call, at $0."""
    engine = _stored_engine(setup, _BrokenOutputs())
    with pytest.raises(NativeBridgeError):
        _create_on(engine, setup, "grok-video", 6)
    assert setup.provider.posts == []
    attempts = _attempts(setup)
    assert len(attempts) == 1 and attempts[0]["estimated_cost_nano_usd"] == 0


def test_without_a_store_xai_is_submitted_without_output(setup: _Setup) -> None:
    """No host storage: the plain xAI request, served from the provider URL."""
    job = _create(setup, alias="grok-video", seconds=6)
    assert not job.output_stored
    assert "output" not in setup.provider.bodies[0]
