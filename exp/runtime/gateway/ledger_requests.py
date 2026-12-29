"""Atomic request acceptance and terminal certificates for safe capacity reentry."""

from __future__ import annotations

import sqlite3
from datetime import datetime

from exp.runtime.gateway.auth import utc_text
from exp.runtime.gateway.contracts import AuthorizationSnapshot, DirectTarget, GatewayFailure
from exp.runtime.gateway.ledger_errors import (
    GatewayLedgerError,
    IdempotencyConflictError,
    IdempotencyReplayUnavailableError,
)
from exp.runtime.gateway.ledger_valuation import terminal_values


def record_request(
    connection: sqlite3.Connection,
    *,
    authorization: AuthorizationSnapshot,
    now: datetime,
    deadline_at: datetime,
) -> None:
    """Insert a request after checking prior uses of its operation key.

    Args:
        connection: Open transaction held by the ledger through publication.
        authorization: Verified authority and canonical caller operation.
        now: Acceptance time from the ledger clock.
        deadline_at: Wall-clock deadline derived from the remaining monotonic budget.

    Raises:
        IdempotencyConflictError: The key names different request content.
        IdempotencyReplayUnavailableError: The operation cannot be dispatched again.
        GatewayLedgerError: The authorized revision is missing from the ledger.
    """
    if authorization.caller_operation_sha256 is not None:
        prior = connection.execute(
            """
            SELECT canonical_request_sha256, terminal_state, failed_without_effects,
              NOT EXISTS (SELECT 1 FROM gateway_attempts AS a
                WHERE a.request_id = gateway_requests.request_id) AS no_dispatch
            FROM gateway_requests
            WHERE organization_id = ? AND identity_id = ?
              AND alias_revision_id = ? AND api_surface = ?
              AND caller_operation_sha256 = ?
            ORDER BY rowid DESC LIMIT 1
            """,
            (
                authorization.organization_id,
                authorization.identity_id,
                authorization.alias_revision_id,
                authorization.surface.value,
                authorization.caller_operation_sha256,
            ),
        ).fetchone()
        if prior is not None:
            if str(prior["canonical_request_sha256"]) != (authorization.canonical_request_sha256):
                # A failed request never authorizes different content under the same key.
                raise IdempotencyConflictError(
                    "caller operation key was reused with different request content"
                )
            if not (
                str(prior["terminal_state"]) in {"expired_before_dispatch", "unknown_after_crash"}
                or (
                    prior["terminal_state"] == "failed"
                    and prior["failed_without_effects"]
                    and prior["no_dispatch"]
                )
            ):
                raise IdempotencyReplayUnavailableError(
                    "matching keyed request exists but durable content replay is unavailable"
                )
    alias_row = connection.execute(
        """
        SELECT alias_id FROM alias_revisions
        WHERE organization_id = ? AND revision_id = ?
        """,
        (authorization.organization_id, authorization.alias_revision_id),
    ).fetchone()
    if alias_row is None:
        raise GatewayLedgerError("authorized alias revision is not present in the ledger")
    connection.execute(
        """
        INSERT INTO gateway_requests (
            request_id, organization_id, identity_id, key_id, alias_id,
            alias_revision_id, api_surface, canonical_request_sha256,
            caller_operation_sha256, accepted_at, deadline_at,
            app_referer, app_title, client_app, user_agent
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            authorization.request_id,
            authorization.organization_id,
            authorization.identity_id,
            authorization.virtual_key_id,
            str(alias_row["alias_id"]),
            authorization.alias_revision_id,
            authorization.surface.value,
            authorization.canonical_request_sha256,
            authorization.caller_operation_sha256,
            utc_text(now),
            utc_text(deadline_at),
            authorization.app_referer,
            authorization.app_title,
            authorization.client_app,
            authorization.user_agent,
        ),
    )


def finish_request(
    connection: sqlite3.Connection,
    *,
    authorization: AuthorizationSnapshot,
    failure: GatewayFailure,
    terminal_at: datetime,
    certify_no_effects: bool = False,
    web_search_requests: int = 0,
) -> bool:
    """Persist one immutable no-effects certificate under the dispatch write fence.

    Args:
        connection: Open serialized write transaction; callers expose results after commit.
        authorization: Frozen authority identifying the accepted request.
        failure: Sanitized terminal failure.
        terminal_at: Wall-clock terminal time, never used to identify the newest owner.
        certify_no_effects: Trusted admission attestation that no paid prework was possible.
            Defaults false; historical or repeated finishes cannot upgrade a saved failure.
        web_search_requests: Completed gateway searches with no model attempt to own them.
            Retained as provider expense evidence with zero customer charge, never a certificate.

    Returns:
        Whether this failed direct request has a persisted certificate and no attempts.
    """
    if web_search_requests < 0:
        raise ValueError("web_search_requests must be nonnegative")
    state, _, _, _ = terminal_values(None, failure)
    row = connection.execute(
        """
        SELECT organization_id, terminal_state, failed_without_effects, web_search_requests,
          NOT EXISTS (SELECT 1 FROM gateway_attempts AS a
            WHERE a.request_id = gateway_requests.request_id) AS no_dispatch
        FROM gateway_requests WHERE request_id = ?
        """,
        (authorization.request_id,),
    ).fetchone()
    if row is None:
        raise GatewayLedgerError("request was not durably accepted")
    if str(row["organization_id"]) != authorization.organization_id:
        raise GatewayLedgerError("request authority differs from accepted request")
    if web_search_requests and not row["no_dispatch"]:
        raise GatewayLedgerError("unattempted search meter cannot replace attempt-owned usage")
    if row["terminal_state"] is not None:
        if str(row["terminal_state"]) == state:
            if web_search_requests and web_search_requests != row["web_search_requests"]:
                raise GatewayLedgerError("request already settled with another search meter")
            return bool(row["failed_without_effects"] and row["no_dispatch"])
        raise GatewayLedgerError("request is already settled with another terminal state")
    certified = (
        certify_no_effects
        and not web_search_requests
        and isinstance(authorization.target, DirectTarget)
        and state == "failed"
        and bool(row["no_dispatch"])
    )
    connection.execute(
        """
        UPDATE gateway_requests
        SET terminal_state = ?, terminal_at = ?, failed_without_effects = ?, web_search_requests = ?
        WHERE request_id = ? AND terminal_state IS NULL
        """,
        (
            state,
            utc_text(terminal_at),
            int(certified),
            web_search_requests,
            authorization.request_id,
        ),
    )
    return certified
