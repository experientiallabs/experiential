"""Expiry and revocation rules for content-free management views."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime

from exp.runtime.gateway.management_views import key_views


def test_key_status_uses_the_same_expiry_boundary_for_every_row() -> None:
    """A key expires exactly at the cutoff and revocation wins over a future expiry."""
    now = datetime(2026, 12, 1, tzinfo=UTC)
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        rows = tuple(
            db.execute(
                """
            SELECT 'k' AS key_id, 'i' AS identity_id, 'public' AS prefix, ? AS created_at,
                   NULL AS last_used_at, ? AS expires_at, NULL AS revoked_at
            UNION ALL SELECT 'k2', 'i', 'public', ?, NULL, NULL, NULL
            UNION ALL SELECT 'k3', 'i', 'public', ?, NULL, '2027-01-01T00:00:00Z', ?
            """,
                (now.isoformat(),) * 5,
            )
        )
    assert [view.active for view in key_views(rows, now=now)] == [False, True, False]
