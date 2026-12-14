"""Local resource cleanup through the native observability callback."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.lane_share import LaneShareCounter
from exp.runtime.gateway.ledger import SQLiteAttemptLedger
from exp.runtime.gateway.native_accounting import NativeAttemptAccounting
from exp.runtime.gateway.native_components import NativeGatewayComponents, SyncWriteLedger
from exp.runtime.gateway.native_metrics_text import render_metrics_text
from exp.runtime.gateway.native_observability import NativeObservabilityMixin
from exp.runtime.gateway.snapshot_file import prepare_snapshot_file


def test_callback_cleanup_evicts_shared_memo_without_disabling_active_proof(tmp_path: Path) -> None:
    """A retiring native callback releases anchors but never closes another worker's proof."""
    ledger = SQLiteAttemptLedger(tmp_path / "gateway.db")
    path = tmp_path / "snapshot.json"
    path.write_bytes(b"{}")
    plane = NativeObservabilityMixin()
    plane._components = cast(NativeGatewayComponents, SimpleNamespace(ledger=ledger))
    with (
        prepare_snapshot_file(tmp_path, path.name, 1024) as first,
        prepare_snapshot_file(tmp_path, "missing.models.json", 1024) as second,
    ):
        ledger.classification_memo.remember(("db", path.name, 1024), (first, second))
        assert ledger.classification_memo._entries
        plane.close_thread_resources("{}")
        assert not ledger.classification_memo._entries
        assert not ledger.classification_memo._closed
        first.validate_current()
    ledger.close()


def test_strict_lane_share_counters_reach_the_public_accessor_and_metrics() -> None:
    """Per (rung, organization) counts read publicly; metrics carry only rung aggregates."""
    accounting = NativeAttemptAccounting(
        cast(SyncWriteLedger, MagicMock()),
        default_lane_bound=4,
        strict_lane_share=True,
        background_recovery=False,
    )
    plane = NativeObservabilityMixin()
    plane._accounting = accounting
    plane._components = cast(
        NativeGatewayComponents,
        SimpleNamespace(reconciled_expired_requests=0, reconciled_unknown_attempts=0),
    )
    plane._data_plane_metrics = None
    plane._guardrails = None
    key = ("deployment-a", "c" * 64)

    def reserve(organization_id: str) -> object:
        """Reserve capacity for the selected organization's metrics."""
        return accounting.loads.reserve(
            key, organization_id=organization_id, weight=1, bound=4, fair_share=True
        )

    flood = [reserve("organization-flood") for _ in range(4)]
    reserve("organization-neighbor")  # Borrow-back past the full bound.
    accounting.loads.release_ticket(cast(str, flood[0]))
    reserve("organization-flood")  # Refused: the neighbor waits below its share.
    counters = {c.organization_id: c for c in plane.lane_share_counters()}
    assert counters["organization-flood"] == LaneShareCounter(
        key[0], key[1], "organization-flood", 1, 0
    )
    assert counters["organization-neighbor"].share_borrows == 1
    assert plane.lane_share_counters(per_rung=True) == [
        LaneShareCounter(key[0], key[1], None, 1, 1)
    ]
    control = cast(JsonObject, plane.metrics_snapshot()["control_plane"])
    assert control["rung_share_refusals"] == 1
    assert control["rung_share_borrows"] == 1
    assert control["rung_share_counters"] == {
        "deployment-a:cccccccc": {"share_refusals": 1, "share_borrows": 1}
    }
    text = render_metrics_text(plane.metrics_snapshot())
    assert "exp_gateway_rung_share_refusals_total 1\n" in text
    assert "exp_gateway_rung_share_borrows_total 1\n" in text
    assert "organization-" not in text
    accounting.close()
