"""Tests for concurrent route selection and cache publication."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import cast

import pytest

from exp.common.models import Embedding
from exp.common.routing import RoutingDecision
from exp.runtime.models import RuntimeModelCatalog
from exp.runtime.router import RouterRuntime
from exp.runtime.router.runtime_test import _Catalog, _fixture, _request, _runtime


def test_decision_sink_failure_never_publishes_an_unrecorded_cache_entry() -> None:
    """A recorder failure retries selection and recording instead of bypassing evidence."""
    policy, manifest, bank, snapshots, client = _fixture()
    attempts = 0
    recorded = []

    def sink(decision: RoutingDecision) -> None:
        """Record the second attempt after injecting one sink failure."""
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("sink unavailable")
        recorded.append(decision)

    runtime = RouterRuntime(
        policy,
        manifest,
        bank,
        cast(RuntimeModelCatalog, _Catalog(snapshots, client)),
        pricing_snapshot_id=policy.pricing_snapshot_id,
        pricing_snapshot_sha256=policy.pricing_snapshot_sha256,
        pricing_candidate_aliases=manifest.candidate_aliases,
        decision_sink=sink,
    )
    with pytest.raises(RuntimeError, match="sink unavailable"):
        runtime.select(_request(), episode_id="episode-a")
    decision = runtime.select(_request(), episode_id="episode-a")

    assert attempts == 2
    assert recorded == [decision]
    assert client.embed_calls == 2


def test_concurrent_first_selection_embeds_and_records_exactly_once() -> None:
    """Two simultaneous first requests share one deterministic cached episode decision."""
    policy, manifest, bank, snapshots, client = _fixture()
    recorded = []
    runtime = RouterRuntime(
        policy,
        manifest,
        bank,
        cast(RuntimeModelCatalog, _Catalog(snapshots, client)),
        pricing_snapshot_id=policy.pricing_snapshot_id,
        pricing_snapshot_sha256=policy.pricing_snapshot_sha256,
        pricing_candidate_aliases=manifest.candidate_aliases,
        decision_sink=recorded.append,
    )
    start = threading.Barrier(3)
    decisions: list[RoutingDecision] = []

    def select() -> None:
        """Start one of two concurrent selections for the same episode."""
        start.wait()
        decisions.append(runtime.select(_request(), episode_id="episode-a"))

    threads = (threading.Thread(target=select), threading.Thread(target=select))
    for thread in threads:
        thread.start()
    start.wait()
    for thread in threads:
        thread.join()

    assert len(decisions) == 2
    assert decisions[0] == decisions[1]
    assert client.embed_calls == 1
    assert recorded == [decisions[0]]


def test_distinct_first_selections_embed_outside_the_shared_cache_lock() -> None:
    """Independent episodes can embed concurrently without serializing on cache state."""
    runtime, client = _runtime()
    entered = threading.Barrier(3)
    decisions: list[RoutingDecision] = []

    def concurrent_embed(texts: Sequence[str]) -> tuple[Embedding, ...]:
        """Wait until both embedding calls are concurrently in flight."""
        del texts
        client.embed_calls += 1
        entered.wait(timeout=1)
        return (Embedding(values=(1.0, 0.0)),)

    client.__dict__["embed"] = concurrent_embed

    def select(episode_id: str) -> None:
        """Select one independent episode on a worker thread."""
        decisions.append(runtime.select(_request(), episode_id=episode_id))

    threads = (
        threading.Thread(target=select, args=("episode-a",)),
        threading.Thread(target=select, args=("episode-b",)),
    )
    for thread in threads:
        thread.start()
    entered.wait(timeout=1)
    for thread in threads:
        thread.join(timeout=1)

    assert all(not thread.is_alive() for thread in threads)
    assert len(decisions) == 2
    assert client.embed_calls == 2


def test_decision_cache_ttl_and_capacity_bound_all_process_local_state() -> None:
    """Least-recent decisions evict at capacity and expired episodes reselect."""
    policy, manifest, bank, snapshots, client = _fixture()
    now = [10.0]
    runtime = RouterRuntime(
        policy,
        manifest,
        bank,
        cast(RuntimeModelCatalog, _Catalog(snapshots, client)),
        pricing_snapshot_id=policy.pricing_snapshot_id,
        pricing_snapshot_sha256=policy.pricing_snapshot_sha256,
        pricing_candidate_aliases=manifest.candidate_aliases,
        decision_capacity=1,
        decision_ttl_seconds=5,
        clock=lambda: now[0],
    )

    runtime.select(_request(), episode_id="episode-a")
    runtime.select(_request(), episode_id="episode-b")
    assert len(runtime._episode_decisions) == 1  # noqa: SLF001 - bounded-state regression
    assert len(runtime._request_decisions) == 1  # noqa: SLF001 - bounded-state regression
    assert len(runtime._request_embedding_economics) == 1  # noqa: SLF001
    assert len(runtime._request_embedding_dispositions) == 1  # noqa: SLF001
    now[0] = 16.0
    runtime.select(_request(), episode_id="episode-b")

    assert client.embed_calls == 3
    assert len(runtime._episode_decisions) == 1  # noqa: SLF001 - bounded-state regression
    assert len(runtime._request_decisions) == 1  # noqa: SLF001 - bounded-state regression
    assert set(runtime._request_embedding_economics) == set(  # noqa: SLF001
        runtime._request_decisions  # noqa: SLF001
    )
    assert set(runtime._request_embedding_dispositions) == set(  # noqa: SLF001
        runtime._request_decisions  # noqa: SLF001
    )
