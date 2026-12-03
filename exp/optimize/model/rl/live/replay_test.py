"""Durability and tenant ownership tests for the production SQLite replay implementation."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from exp.common.traces.feedback import FeedbackInput
from exp.optimize.model.rl.config import LiveSettings
from exp.optimize.model.rl.live.records import Experience
from exp.optimize.model.rl.live.replay import (
    FeedbackUnavailable,
    ReplayStore,
    RetryConflict,
    UnknownRequest,
)


def capture(step: int = 0) -> Experience:
    """Return a synthetic decode whose original token IDs differ from a text encoding."""
    return Experience(
        messages=[{"role": "user", "content": "Add numbers"}],
        response="3",
        prompt_ids=[4103, 8],
        response_ids=[911, 3],
        logprobs=[-0.7, -0.21],
        loss_mask=[1, 1],
        policy_step=step,
        engine_version=step + 8,
    )


def teacher(item: Experience, feedback: FeedbackInput) -> list[int]:
    """Return known teacher-only IDs to detect replay-side retokenization."""
    return [19, 312, 8]


def test_retry_race_owner_and_unavailable_capture(tmp_path: Path) -> None:
    """Concurrent retries produce one receipt and never expose another caller's capture."""
    store = ReplayStore(tmp_path / "replay.db", "x", LiveSettings(), 42)
    unavailable = store.record_completion("one", None)
    body = FeedbackInput(feedback="Use the sum")
    with pytest.raises(FeedbackUnavailable):
        store.feedback("one", unavailable, body, "k", teacher)
    with pytest.raises(UnknownRequest):
        store.feedback("two", unavailable, body, "k", teacher)
    req = store.record_completion("one", capture())
    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(
            pool.map(lambda _: store.feedback("one", req, body, "k", teacher), range(6))
        )
    assert sum(created for _, created in outcomes) == 1
    assert len({receipt.id for receipt, _ in outcomes}) == 1
    with pytest.raises(RetryConflict):
        store.feedback("one", req, FeedbackInput(correction=""), "k", teacher)


def test_restart_and_eviction_preserve_selected_tokens(tmp_path: Path) -> None:
    """A failed in-flight step reuses its frozen batch after the original request was evicted."""
    path = tmp_path / "replay.db"
    settings = LiveSettings(capacity=1, max_reuse=2)
    store = ReplayStore(path, "a", settings, 31)
    req = store.record_completion("one", capture())
    store.feedback("one", req, FeedbackInput(correction=""), None, teacher)
    first = store.reserve(0, 1)
    saved = store.checkpoint(1)
    second = store.reserve(1, 1)
    assert (
        first == second and first[0].response_ids == [911, 3] and first[0].logprobs == [-0.7, -0.21]
    )
    assert not store.reserve(2, 1)
    store.record_completion("two", capture())
    restored = ReplayStore(path, "a", settings, 31)
    assert restored.restore(saved) == 1 and restored.reserve(1, 1) == second
    with pytest.raises(UnknownRequest):
        restored.feedback("one", req, FeedbackInput(feedback="Again"), None, teacher)
    with pytest.raises(ValueError, match="different run"):
        ReplayStore(path, "b", settings, 31)
    with pytest.raises(ValueError, match="identities"):
        restored.restore(saved.model_copy(update={"database": "elsewhere"}))
    with sqlite3.connect(path) as db:
        db.execute("UPDATE batches SET bytes=? WHERE step=1", (b"[]",))
    with pytest.raises(ValueError, match="digest check"):
        restored.reserve(1, 1)


def test_require_distinct_eligible_requests_and_never_charge_partial_batch(tmp_path: Path) -> None:
    """Two feedback messages for one request cannot fill a batch, and stale samples stay out."""
    store = ReplayStore(tmp_path / "replay.db", "x", LiveSettings(max_age_steps=0, max_reuse=1), 2)
    for i in range(2):
        req = store.record_completion("one", capture())
        for j in range(2):
            store.feedback("one", req, FeedbackInput(feedback=str(j)), None, teacher)
        if i == 0:
            assert not store.reserve(0, 2)
    chosen = store.reserve(0, 2)
    assert len({item.request_id for item in chosen}) == 2
    assert not store.reserve(1, 2)
