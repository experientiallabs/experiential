"""Tests for durable request certificates and migration of unknown historical work."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from exp.common.sqlite.connection import close_idle_connections
from exp.runtime.gateway.contracts import GatewayFailure, GatewayFailureClass, ProjectTarget
from exp.runtime.gateway.ledger import (
    IdempotencyConflictError,
    IdempotencyReplayUnavailableError,
    SQLiteAttemptLedger,
)
from exp.runtime.gateway.ledger_test import FakeLedgerClock, _authority_fixture, _request
from exp.runtime.gateway.sqlite.frozen_rate_migration import FROZEN_RATE_COLUMNS


def test_historical_zero_attempt_failure_migrates_without_a_certificate(tmp_path: Path) -> None:
    """Schema migration never infers freedom from cost or absence of model attempts."""
    clock = FakeLedgerClock()
    store, ledger, key = _authority_fixture(tmp_path, clock)
    request = _request("same", idempotency_key="historical-work")
    original = store.authorize_request(
        raw_key=key,
        alias="coding",
        request=request,
        deadline_monotonic=clock.monotonic() + 30,
    )
    ledger.accept_request(authorization=original)
    failure = GatewayFailure(failure_class=GatewayFailureClass.THROTTLED, safe_message="busy")
    ledger.finish_request(authorization=original, failure=failure)
    close_idle_connections()
    with sqlite3.connect(tmp_path / "gateway.db") as connection:
        for column in (
            "billed_input_quantity_milli",
            "image_input_rate",
            "long_context_image_input_rate",
            *FROZEN_RATE_COLUMNS,
        ):
            connection.execute(f"ALTER TABLE gateway_attempts DROP COLUMN {column}")
        connection.execute("ALTER TABLE gateway_attempts DROP COLUMN accounting_recovery")
        connection.execute("DROP TABLE gateway_video_jobs")  # v30 (its CHECK rewrite re-runs)
        # v29's billed-unit columns (its surface CHECK rewrite is a no-op re-run).
        for column in (
            "unit_prices",
            "billed_unit_kind",
            "billed_unit_variant",
            "billed_quantity_milli",
            "billed_unit_rate",
        ):
            connection.execute(f"ALTER TABLE gateway_attempts DROP COLUMN {column}")
        connection.execute("ALTER TABLE gateway_requests DROP COLUMN web_search_requests")
        connection.execute("ALTER TABLE gateway_requests DROP COLUMN user_agent")
        connection.execute("ALTER TABLE gateway_requests DROP COLUMN client_app")
        connection.execute("ALTER TABLE gateway_requests DROP COLUMN failed_without_effects")
        connection.execute("PRAGMA user_version = 25")
    restored = SQLiteAttemptLedger(tmp_path / "gateway.db", clock=clock)
    assert (
        restored.finish_request(authorization=original, failure=failure, certify_no_effects=True)
        is False
    )
    retry = store.authorize_request(
        raw_key=key,
        alias="coding",
        request=request,
        deadline_monotonic=clock.monotonic() + 30,
    )
    with pytest.raises(IdempotencyReplayUnavailableError):
        restored.accept_request(authorization=retry)
    with sqlite3.connect(tmp_path / "gateway.db") as connection:
        assert connection.execute(
            "SELECT failed_without_effects FROM gateway_requests"
        ).fetchone() == (0,)


@pytest.mark.parametrize("nonfailed", [False, True])
def test_certificate_requires_direct_target_and_failed_terminal_state(
    tmp_path: Path, nonfailed: bool
) -> None:
    """Even an explicit attestation cannot certify routing or another terminal outcome."""
    clock = FakeLedgerClock()
    store, ledger, key = _authority_fixture(tmp_path, clock)
    authorization = store.authorize_request(
        raw_key=key,
        alias="coding",
        request=_request("same"),
        deadline_monotonic=clock.monotonic() + 30,
    )
    if not nonfailed:
        authorization = authorization.model_copy(
            update={
                "target": ProjectTarget(
                    project_ref="saved-project",
                    activation_ref="activation",
                    catalog_sha256="a" * 64,
                )
            }
        )
    ledger.accept_request(authorization=authorization)
    assert (
        ledger.finish_request(
            authorization=authorization,
            failure=GatewayFailure(
                failure_class=GatewayFailureClass.CANCELLED
                if nonfailed
                else GatewayFailureClass.THROTTLED,
                safe_message="stopped",
            ),
            certify_no_effects=True,
        )
        is False
    )


def test_unattempted_search_meter_is_durable_idempotent_and_never_certifies_free_work(
    tmp_path: Path,
) -> None:
    """Retain the search expense without inventing a model dispatch or customer charge."""
    clock = FakeLedgerClock()
    store, ledger, key = _authority_fixture(tmp_path, clock)
    authorization = store.authorize_request(
        raw_key=key,
        alias="coding",
        request=_request("search result"),
        deadline_monotonic=clock.monotonic() + 30,
    )
    ledger.accept_request(authorization=authorization)
    failure = GatewayFailure(failure_class=GatewayFailureClass.GUARDRAIL, safe_message="blocked")
    for _ in range(2):
        assert (
            ledger.finish_request(
                authorization=authorization,
                failure=failure,
                certify_no_effects=True,
                web_search_requests=1,
            )
            is False
        )
    with sqlite3.connect(ledger.database_path) as connection:
        assert connection.execute(
            "SELECT terminal_state, web_search_requests, failed_without_effects "
            "FROM gateway_requests"
        ).fetchall() == [("failed", 1, 0)]
        assert connection.execute("SELECT count(*) FROM gateway_attempts").fetchone() == (0,)


def test_idempotency_is_opt_in_and_restart_replay_fails_closed(tmp_path: Path) -> None:
    """A stored keyed request is never redispatched when response content is unavailable."""
    clock = FakeLedgerClock()
    store, ledger, raw_key = _authority_fixture(tmp_path, clock)
    first = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=_request("same", idempotency_key="caller-operation"),
        deadline_monotonic=clock.monotonic() + 30,
    )
    ledger.accept_request(authorization=first)

    restarted = SQLiteAttemptLedger(tmp_path / "gateway.db", clock=clock)
    matching = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=_request("same", idempotency_key="caller-operation"),
        deadline_monotonic=clock.monotonic() + 30,
    )
    with pytest.raises(IdempotencyReplayUnavailableError, match="replay is unavailable"):
        restarted.accept_request(authorization=matching)

    conflicting = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=_request("different", idempotency_key="caller-operation"),
        deadline_monotonic=clock.monotonic() + 30,
    )
    with pytest.raises(IdempotencyConflictError, match="different request"):
        restarted.accept_request(authorization=conflicting)


def test_a_session_correlation_id_never_keys_duplicate_detection(tmp_path: Path) -> None:
    """Sequential distinct requests sharing one X-Client-Request-Id all accept.

    Codex sends its session id in that header on every request of a session
    (captured live 2026-08-29), so treating it as an operation key would
    reject the second request of every real session as a conflict.
    """
    clock = FakeLedgerClock()
    store, ledger, raw_key = _authority_fixture(tmp_path, clock)
    for content in ("first turn", "second turn", "third turn"):
        authorization = store.authorize_request(
            raw_key=raw_key,
            alias="coding",
            request=_request(content, client_request_id="codex-session-one"),
            deadline_monotonic=clock.monotonic() + 30,
        )
        assert authorization.caller_operation_sha256 is None
        ledger.accept_request(authorization=authorization)


def test_a_failed_keyed_request_still_conflicts_a_mutated_retry(tmp_path: Path) -> None:
    """Bind failed keyed requests to their original contents.

    Reusing an Idempotency-Key with a different body fails closed even
    after the prior attempt failed: after a transport-ambiguous failure the
    provider may have executed, so silently running different content under
    the same operation identity is exactly what the key exists to prevent.
    A stuck client must mint a new key rather than mutate the body.
    """
    clock = FakeLedgerClock()
    store, ledger, raw_key = _authority_fixture(tmp_path, clock)
    failed = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=_request("original", idempotency_key="retry-operation"),
        deadline_monotonic=clock.monotonic() + 30,
    )
    ledger.accept_request(authorization=failed)
    ledger.finish_request(
        authorization=failed,
        failure=GatewayFailure(
            failure_class=GatewayFailureClass.TRANSPORT,
            safe_message="provider unavailable",
        ),
    )
    mutated = store.authorize_request(
        raw_key=raw_key,
        alias="coding",
        request=_request("mutated", idempotency_key="retry-operation"),
        deadline_monotonic=clock.monotonic() + 30,
    )
    with pytest.raises(IdempotencyConflictError, match="different request"):
        ledger.accept_request(authorization=mutated)
