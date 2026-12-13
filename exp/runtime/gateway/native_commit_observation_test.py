"""The commit observation reaches only a host that names it, and malformed values read as None."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.native_commit_observation import (
    commit_observation_from_settlement,
    commit_observation_kwargs,
)
from exp.runtime.gateway.native_settlement import settlement_metadata


def test_commit_observation_reaches_only_a_host_that_names_it() -> None:
    """Commit fields go to a host settle that names them, never an older or ``**kwargs`` one."""

    def current(
        *,
        first_visible_at: datetime | None = None,
        commit_reason: str | None = None,
        commit_hold_ms: int | None = None,
    ) -> None:
        """A host accepting the commit observation."""
        del first_visible_at, commit_reason, commit_hold_ms

    def legacy(*, upstream_provider: str | None = None) -> None:
        """A host whose signature predates the commit observation."""
        del upstream_provider

    def forwarding(**metadata: object) -> None:
        """A host that forwards ``**kwargs`` to an older ledger: not handed the new fields."""
        del metadata

    payload: JsonObject = {
        "first_token_at": "2026-12-13T01:02:03+00:00",
        "first_visible_at": "2026-12-13T01:02:04.250+00:00",
        "commit_reason": "private_reasoning",
        "commit_hold_ms": 1250,
    }
    assert commit_observation_kwargs(current, payload) == {
        "first_visible_at": datetime(2026, 12, 13, 1, 2, 4, 250000, tzinfo=UTC),
        "commit_reason": "private_reasoning",
        "commit_hold_ms": 1250,
    }
    assert commit_observation_kwargs(legacy, payload) == {}
    assert commit_observation_kwargs(forwarding, payload) == {}
    assert "first_visible_at" not in settlement_metadata(payload, current)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"first_visible_at": "not a time", "commit_reason": "guessing", "commit_hold_ms": -1},
        {"first_visible_at": 5, "commit_reason": 3, "commit_hold_ms": True},
    ],
)
def test_a_missing_or_malformed_commit_observation_reads_as_none(payload: JsonObject) -> None:
    """An older engine, an uncommitted attempt, or a malformed value reports nothing."""
    assert commit_observation_from_settlement(payload) == {
        "first_visible_at": None,
        "commit_reason": None,
        "commit_hold_ms": None,
    }
    assert commit_observation_from_settlement(None)["commit_reason"] is None
