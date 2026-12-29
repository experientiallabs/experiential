"""Writer settings, counters and the pure helpers the writer shares."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from exp.runtime.capture.segments.writer_types import (
    METADATA_RESERVE_BYTES,
    DropTiers,
    SegmentCounts,
    SegmentWriterSettings,
    wall_deadline,
)


def test_settings_validate_their_bounds(tmp_path: Path) -> None:
    """The budget must exceed the metadata reserve; the source is a key segment."""
    SegmentWriterSettings(directory=tmp_path, source="gateway")
    with pytest.raises(ValidationError):
        SegmentWriterSettings(
            directory=tmp_path, source="gateway", max_bytes=METADATA_RESERVE_BYTES
        )
    with pytest.raises(ValidationError):
        SegmentWriterSettings(directory=tmp_path, source="Not/Valid")
    with pytest.raises(ValidationError):
        SegmentWriterSettings(directory=tmp_path, source="gateway", flush_seconds=61)


def test_drop_tiers_fold_counts_into_scopes_and_report_deltas() -> None:
    """Contract, content and metadata scopes, and never a negative delta."""
    counts = SegmentCounts(metadata_only=5, metadata_only_retained=2, lost=4, lost_retained=1)
    tiers = DropTiers.of(counts)
    assert tiers.scopes() == {"contract": 3, "content": 3, "metadata": 3}
    assert tiers.minus(DropTiers(contract=1, content=1, metadata=9)).scopes() == {
        "contract": 2,
        "content": 2,
        "metadata": 0,
    }


def test_wall_deadline_converts_a_monotonic_deadline() -> None:
    """A monotonic deadline maps onto the wall clock by its distance from now."""
    now = datetime(2026, 1, 1, tzinfo=UTC)
    assert wall_deadline(110.0, monotonic=100.0, wall=now) == now + timedelta(seconds=10)
