"""Tests for mapping command options onto the API's query parameters."""

from __future__ import annotations

import pytest
import typer

from exp.cli.traces.filters import (
    Direction,
    Lane,
    RangeOptions,
    RequestFilters,
    Window,
    page_query,
)


def test_filters_map_onto_documented_parameter_names() -> None:
    """Lists join with commas; repeatable parameters stay lists; unset ones are None."""
    query = RequestFilters(
        models=["a", "b"],
        keys=["k1"],
        statuses=["failed"],
        lane=Lane.BYOK,
        tags=["env:prod", "team:*"],
        check="c1",
        check_label="c1:spam",
        check_scores=["c1:0.5:"],
        excludes=["status:failed"],
        cost_min=10,
    ).query()
    assert query["model"] == "a,b"
    assert query["api_key_id"] == "k1"
    assert query["status"] == "failed"
    assert query["lane"] == "byok"
    assert query["tag"] == ["env:prod", "team:*"]
    assert query["tag_fired"] == "c1"
    assert query["tag_label"] == "c1:spam"
    assert query["tag_score"] == ["c1:0.5:"]
    assert query["exclude"] == ["status:failed"]
    assert query["cost_min"] == 10
    assert query["provider"] is None
    assert query["session"] is None


def test_param_passes_any_other_parameter_and_repeats_known_ones() -> None:
    """``--param`` reaches undocumented-by-option parameters and appends to repeatable ones."""
    query = RequestFilters(
        tags=["env:prod"], params=["ttft_min=500", "tag=team:a", "region=EU"]
    ).query()
    assert query["ttft_min"] == "500"
    assert query["region"] == "EU"
    assert query["tag"] == ["env:prod", "team:a"]


def test_a_malformed_param_is_a_usage_error() -> None:
    """``--param`` without ``=`` fails with the expected shape."""
    with pytest.raises(typer.BadParameter, match="NAME=VALUE"):
        RequestFilters(params=["ttft_min"]).query()


def test_range_takes_a_window_or_an_exact_pair() -> None:
    """A window and an exact range are exclusive, and start and end go together."""
    assert RangeOptions(window=Window.WEEK).query() == {"window": "7d", "start": None, "end": None}
    exact = RangeOptions(start="2026-11-01T00:00:00Z", end="2026-11-02T00:00:00Z").query()
    assert exact["start"] == "2026-11-01T00:00:00Z"
    with pytest.raises(typer.BadParameter, match="either"):
        RangeOptions(window=Window.DAY, start="x", end="y").query()
    with pytest.raises(typer.BadParameter, match="together"):
        RangeOptions(start="2026-11-01T00:00:00Z").query()


def test_page_query_leaves_unset_values_to_the_api() -> None:
    """Only set paging values are sent."""
    assert page_query(limit=None, cursor="c", sort=None, direction=Direction.ASC) == {
        "limit": None,
        "cursor": "c",
        "sort": None,
        "dir": "asc",
    }
