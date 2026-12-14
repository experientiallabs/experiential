"""Tests for transactional SQLite gateway authority."""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from exp.runtime.gateway.contracts import (
    DirectTarget,
    GatewayApiSurface,
    GatewayMessage,
    GatewayRequest,
    ProjectTarget,
)
from exp.runtime.gateway.decisions_contracts import DecisionRequest, NoulQuestion
from exp.runtime.gateway.ledger import SQLiteAttemptLedger
from exp.runtime.gateway.replay_identity import canonical_request_sha256
from exp.runtime.gateway.sqlite.store import (
    AliasNotGrantedError,
    InvalidVirtualKeyError,
    OperationConflictError,
    OperationReplayUnavailableError,
    SQLiteGatewayStore,
)

_DIGEST = "a" * 64


class FakeClock:
    """Controllable wall and monotonic clock for authority tests."""

    def __init__(self) -> None:
        """Initialize a fixed UTC instant and monotonic value."""
        self.wall = datetime(2026, 8, 18, 20, 0, tzinfo=UTC)
        self.monotonic_value = 100.0

    def now(self) -> datetime:
        """Return the controlled wall time."""
        return self.wall

    def monotonic(self) -> float:
        """Return the controlled monotonic time."""
        return self.monotonic_value

    def advance(self, seconds: float) -> None:
        """Advance both clocks by the same duration.

        Args:
            seconds: Positive elapsed seconds.
        """
        self.wall += timedelta(seconds=seconds)
        self.monotonic_value += seconds


def _request(content: str = "content-canary") -> GatewayRequest:
    """Create one canonical request with a canary that must not persist."""
    return GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content=content),),
    )


def _configured_store(
    tmp_path: Path,
    *,
    refusal_failover: bool = False,
) -> tuple[SQLiteGatewayStore, FakeClock, str]:
    """Create explicit organization, identity, snapshot, alias, grant, and key state."""
    clock = FakeClock()
    store = SQLiteGatewayStore(tmp_path / "gateway.db", clock=clock)
    store.create_organization(
        organization_id="org-one", slug="one", display_name="Organization One"
    )
    store.create_identity(
        organization_id="org-one", identity_id="identity-one", display_name="Identity One"
    )
    store.register_catalog_snapshot(
        organization_id="org-one", snapshot_ref="snapshot-one", catalog_sha256=_DIGEST
    )
    store.activate_alias_revision(
        organization_id="org-one",
        alias_id="alias-coding",
        alias_name="coding",
        revision_id="revision-one",
        target=DirectTarget(pool_id="pool-coding"),
        snapshot_ref="snapshot-one",
        catalog_sha256=_DIGEST,
        refusal_failover=refusal_failover,
    )
    store.grant_alias(
        organization_id="org-one", identity_id="identity-one", alias_id="alias-coding"
    )
    issued = store.issue_virtual_key(
        organization_id="org-one", identity_id="identity-one", key_id="key-one"
    )
    return store, clock, issued.raw_key


@pytest.mark.parametrize("refusal_failover", [False, True])
def test_authorization_freezes_revision_scoped_refusal_policy(
    tmp_path: Path,
    refusal_failover: bool,
) -> None:
    """Authorization carries the immutable active revision refusal policy."""
    store, clock, raw_key = _configured_store(
        tmp_path,
        refusal_failover=refusal_failover,
    )

    snapshot = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=_request(),
        deadline_monotonic=clock.monotonic() + 30,
    )

    assert snapshot.refusal_failover is refusal_failover


def test_authorization_freezes_the_trusted_client_ip(tmp_path: Path) -> None:
    """Bind the trusted address to the accepted request.

    The caller IP the native engine resolved from the trusted proxy hop rides
    onto the frozen snapshot for per-key IP enforcement; absent it, it is None.
    """
    store, clock, raw_key = _configured_store(tmp_path)

    with_ip = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=_request(),
        deadline_monotonic=clock.monotonic() + 30,
        client_ip="203.0.113.7",
    )
    assert with_ip.client_ip == "203.0.113.7"

    without_ip = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=_request(),
        deadline_monotonic=clock.monotonic() + 30,
    )
    assert without_ip.client_ip is None


def test_decisions_authorize_and_accept_without_keyed_replay_or_content_retention(
    tmp_path: Path,
) -> None:
    """Identical decisions remain independent attempts and persist no raw key or input."""
    store, clock, raw_key = _configured_store(tmp_path)
    ledger = SQLiteAttemptLedger(store.database_path, clock=clock)
    request = DecisionRequest(
        state={"content": "decision-state-canary"},
        questions={"check": NoulQuestion(instructions="decision-instruction-canary")},
    )
    first = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=request,
        deadline_monotonic=clock.monotonic() + 30,
    )
    second = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=request,
        deadline_monotonic=clock.monotonic() + 30,
    )
    assert first.surface is second.surface is GatewayApiSurface.DECISIONS
    assert first.request_id != second.request_id
    assert first.caller_operation_sha256 is second.caller_operation_sha256 is None
    assert (
        first.canonical_request_sha256
        == second.canonical_request_sha256
        == canonical_request_sha256(request)
    )
    ledger.accept_request(authorization=first)
    ledger.accept_request(authorization=second)
    with sqlite3.connect(store.database_path) as connection:
        rows = connection.execute(
            "SELECT api_surface, caller_operation_sha256, content_retained FROM gateway_requests"
        ).fetchall()
        assert rows == [("decisions", None, 0), ("decisions", None, 0)]
        assert connection.execute("SELECT COUNT(*) FROM operation_receipts").fetchone() == (0,)
        persisted = "\n".join(connection.iterdump())
    assert raw_key not in persisted
    assert "decision-state-canary" not in persisted
    assert "decision-instruction-canary" not in persisted
    assert raw_key not in first.model_dump_json()
    assert "decision-state-canary" not in first.model_dump_json()


def test_key_derived_authority_is_deny_by_default_and_revocation_is_immediate(
    tmp_path: Path,
) -> None:
    """A key derives authority, grants gate aliases, and revocation affects the next lookup."""
    store, clock, raw_key = _configured_store(tmp_path)

    snapshot = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=_request(),
        deadline_monotonic=clock.monotonic() + 30,
    )

    assert snapshot.organization_id == "org-one"
    assert snapshot.identity_id == "identity-one"
    assert snapshot.alias_revision_id == "revision-one"
    assert isinstance(snapshot.target, DirectTarget)
    assert store.granted_aliases(raw_key=raw_key) == ("coding",)

    store.revoke_alias_grant(
        organization_id="org-one", identity_id="identity-one", alias_id="alias-coding"
    )
    with pytest.raises(AliasNotGrantedError, match="not granted"):
        store.authorize_request(
            raw_key=raw_key,
            alias="coding",
            request=_request(),
            deadline_monotonic=clock.monotonic() + 30,
        )

    store.grant_alias(
        organization_id="org-one", identity_id="identity-one", alias_id="alias-coding"
    )
    assert store.revoke_virtual_key(organization_id="org-one", key_id="key-one")
    with pytest.raises(InvalidVirtualKeyError, match="invalid"):
        store.granted_aliases(raw_key=raw_key)


def test_authorization_serializes_with_concurrent_key_revocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completed revocation cannot be followed by stale authority issuance."""
    store, clock, raw_key = _configured_store(tmp_path)
    authenticated = threading.Event()
    release_authorization = threading.Event()
    original = store._authenticate_in_transaction

    def pause_after_authentication(
        connection: sqlite3.Connection, candidate_key: str
    ) -> tuple[str, str, str]:
        """Pause after the credential read while retaining the authority transaction."""
        authority = original(connection, candidate_key)
        authenticated.set()
        assert release_authorization.wait(timeout=5)
        return authority

    monkeypatch.setattr(store, "_authenticate_in_transaction", pause_after_authentication)
    with ThreadPoolExecutor(max_workers=2) as executor:
        authorization = executor.submit(
            store.authorize_request,
            raw_key=raw_key,
            alias="coding",
            request=_request(),
            deadline_monotonic=clock.monotonic() + 30,
        )
        assert authenticated.wait(timeout=5)
        revocation = executor.submit(
            store.revoke_virtual_key,
            organization_id="org-one",
            key_id="key-one",
        )
        assert not revocation.done()
        release_authorization.set()
        assert authorization.result(timeout=5).virtual_key_id == "key-one"
        assert revocation.result(timeout=5)

    with pytest.raises(InvalidVirtualKeyError, match="invalid"):
        store.authorize_request(
            raw_key=raw_key,
            alias="coding",
            request=_request(),
            deadline_monotonic=clock.monotonic() + 30,
        )


def test_concurrent_multi_identity_revoke_and_revision_activation_are_serialized(
    tmp_path: Path,
) -> None:
    """WAL preserves a concurrent revocation while another identity activates a revision."""
    store, clock, revoked_raw_key = _configured_store(tmp_path)
    store.create_identity(
        organization_id="org-one",
        identity_id="identity-two",
        display_name="Identity Two",
    )
    store.grant_alias(
        organization_id="org-one",
        identity_id="identity-two",
        alias_id="alias-coding",
    )
    surviving_raw_key = store.issue_virtual_key(
        organization_id="org-one",
        identity_id="identity-two",
        key_id="key-two",
    ).raw_key
    second_store = SQLiteGatewayStore(
        tmp_path / "gateway.db",
        clock=clock,
        busy_timeout_ms=10_000,
    )
    barrier = threading.Barrier(2)

    def revoke() -> bool:
        """Revoke the first identity's key at the shared concurrency boundary."""
        barrier.wait(timeout=5)
        return store.revoke_virtual_key(organization_id="org-one", key_id="key-one")

    def activate() -> None:
        """Activate a new immutable revision at the shared concurrency boundary."""
        barrier.wait(timeout=5)
        second_store.activate_alias_revision(
            organization_id="org-one",
            alias_id="alias-coding",
            alias_name="coding",
            revision_id="revision-two",
            target=DirectTarget(pool_id="pool-coding"),
            snapshot_ref="snapshot-one",
            catalog_sha256=_DIGEST,
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        revoked = executor.submit(revoke)
        activated = executor.submit(activate)
        assert revoked.result(timeout=15)
        assert activated.result(timeout=15) is None

    with pytest.raises(InvalidVirtualKeyError, match="invalid"):
        store.authorize_request(
            raw_key=revoked_raw_key,
            alias="coding",
            request=_request(),
            deadline_monotonic=clock.monotonic() + 30,
        )
    snapshot = second_store.authorize_request(
        raw_key=surviving_raw_key,
        alias="coding",
        request=_request(),
        deadline_monotonic=clock.monotonic() + 30,
    )
    assert snapshot.identity_id == "identity-two"
    assert snapshot.alias_revision_id == "revision-two"


def test_expiry_identity_disable_and_pepper_rotation_fail_closed(tmp_path: Path) -> None:
    """Expiry and identity state deny old keys while pepper rotation preserves fingerprints."""
    clock = FakeClock()
    store = SQLiteGatewayStore(tmp_path / "gateway.db", clock=clock)
    store.create_organization(organization_id="org-one", slug="one", display_name="One")
    store.create_identity(organization_id="org-one", identity_id="identity-one", display_name="One")
    expiring = store.issue_virtual_key(
        organization_id="org-one",
        identity_id="identity-one",
        key_id="key-expiring",
        expires_at=clock.now() + timedelta(seconds=5),
    )
    assert store.rotate_fingerprint_pepper() == 2
    assert store.granted_aliases(raw_key=expiring.raw_key) == ()
    clock.advance(5)
    with pytest.raises(InvalidVirtualKeyError):
        store.granted_aliases(raw_key=expiring.raw_key)

    active = store.issue_virtual_key(
        organization_id="org-one", identity_id="identity-one", key_id="key-active"
    )
    assert store.disable_identity(organization_id="org-one", identity_id="identity-one")
    with pytest.raises(InvalidVirtualKeyError):
        store.granted_aliases(raw_key=active.raw_key)


def test_operation_receipts_are_atomic_and_one_time_key_replay_stays_secret(
    tmp_path: Path,
) -> None:
    """Mutation retries converge while raw one-time key material never replays."""
    store = SQLiteGatewayStore(tmp_path / "gateway.db")
    store.create_organization(organization_id="org-one", slug="one", display_name="One")
    assert (
        store.create_identity(
            organization_id="org-one",
            identity_id="identity-one",
            display_name="Identity",
            operation_id="operation-identity",
        )
        == "identity-one"
    )
    assert (
        store.create_identity(
            organization_id="org-one",
            identity_id="identity-one",
            display_name="Identity",
            operation_id="operation-identity",
        )
        == "identity-one"
    )
    with pytest.raises(OperationConflictError, match="different input"):
        store.create_identity(
            organization_id="org-one",
            identity_id="identity-one",
            display_name="Changed",
            operation_id="operation-identity",
        )

    issued = store.issue_virtual_key(
        organization_id="org-one",
        identity_id="identity-one",
        key_id="key-one",
        operation_id="operation-key",
    )
    with pytest.raises(OperationReplayUnavailableError, match="cannot be revealed"):
        store.issue_virtual_key(
            organization_id="org-one",
            identity_id="identity-one",
            key_id="key-one",
            operation_id="operation-key",
        )

    durable = (tmp_path / "gateway.db").read_bytes()
    wal = tmp_path / "gateway.db-wal"
    if wal.exists():
        durable += wal.read_bytes()
    assert issued.raw_key.encode() not in durable


def test_project_activation_binding_is_unique_per_tenant_and_revisions_are_immutable(
    tmp_path: Path,
) -> None:
    """Database constraints prevent two active aliases for one project activation."""
    store = SQLiteGatewayStore(tmp_path / "gateway.db")
    store.create_organization(organization_id="org-one", slug="one", display_name="One")
    store.register_catalog_snapshot(
        organization_id="org-one", snapshot_ref="snapshot-one", catalog_sha256=_DIGEST
    )
    target = ProjectTarget(
        project_ref="project-one", activation_ref="activation-one", catalog_sha256=_DIGEST
    )
    store.activate_alias_revision(
        organization_id="org-one",
        alias_id="alias-one",
        alias_name="first",
        revision_id="revision-one",
        target=target,
        snapshot_ref="snapshot-one",
        catalog_sha256=_DIGEST,
    )
    with pytest.raises(sqlite3.IntegrityError):
        store.activate_alias_revision(
            organization_id="org-one",
            alias_id="alias-two",
            alias_name="second",
            revision_id="revision-two",
            target=target,
            snapshot_ref="snapshot-one",
            catalog_sha256=_DIGEST,
        )

    store.activate_alias_revision(
        organization_id="org-one",
        alias_id="alias-one",
        alias_name="first",
        revision_id="revision-three",
        target=DirectTarget(pool_id="pool-one"),
        snapshot_ref="snapshot-one",
        catalog_sha256=_DIGEST,
    )
    connection = sqlite3.connect(tmp_path / "gateway.db")
    try:
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM alias_revisions WHERE alias_id = 'alias-one'"
            ).fetchone()[0]
            == 2
        )
    finally:
        connection.close()


def test_cross_tenant_grant_is_rejected_by_composite_foreign_keys(tmp_path: Path) -> None:
    """An identity cannot be granted another tenant's alias through mismatched IDs."""
    store = SQLiteGatewayStore(tmp_path / "gateway.db")
    store.create_organization(organization_id="org-one", slug="one", display_name="One")
    store.create_organization(organization_id="org-two", slug="two", display_name="Two")
    store.create_identity(
        organization_id="org-one", identity_id="identity-one", display_name="Identity"
    )
    store.register_catalog_snapshot(
        organization_id="org-two", snapshot_ref="snapshot-two", catalog_sha256=_DIGEST
    )
    store.activate_alias_revision(
        organization_id="org-two",
        alias_id="alias-two",
        alias_name="two",
        revision_id="revision-two",
        target=DirectTarget(pool_id="pool-two"),
        snapshot_ref="snapshot-two",
        catalog_sha256=_DIGEST,
    )

    with pytest.raises(sqlite3.IntegrityError):
        store.grant_alias(
            organization_id="org-one", identity_id="identity-one", alias_id="alias-two"
        )


def test_authorization_refuses_a_zdr_demand_this_gateway_cannot_judge(tmp_path: Path) -> None:
    """The local store publishes no provider postures, so ``provider.zdr`` fails closed."""
    from exp.runtime.gateway.sqlite.store import ZdrRoutingUnavailableError

    store, clock, raw_key = _configured_store(tmp_path)
    demanding = _request().model_copy(update={"zdr_requested": True})

    with pytest.raises(ZdrRoutingUnavailableError, match="provider.zdr"):
        store.authorize_request(
            raw_key=raw_key,
            alias="coding",
            request=demanding,
            deadline_monotonic=clock.monotonic() + 30,
        )
    # The default request authorizes as before and carries no demand.
    snapshot = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=_request(),
        deadline_monotonic=clock.monotonic() + 30,
    )
    assert snapshot.zdr_requested is False
