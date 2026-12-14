"""Canonical-call joins survive errors and remain local to their concurrent caller."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from exp.common.core.artifacts import ArtifactInput
from exp.runtime.models.call_evidence import (
    canonical_call,
    current_call_intent,
    intent_idempotency_key,
)


def test_nested_call_restores_context_after_failure() -> None:
    """An inner failed call must not relabel a subsequent outer physical attempt."""
    outer = ArtifactInput(artifact_id="outer", sha256="a" * 64)
    inner = ArtifactInput(artifact_id="inner", sha256="b" * 64)
    assert current_call_intent() is None
    with canonical_call(outer):
        with pytest.raises(RuntimeError), canonical_call(inner):
            assert current_call_intent() == inner
            raise RuntimeError("provider failed")
        assert current_call_intent() == outer
    assert current_call_intent() is None


def test_parallel_call_evidence_never_crosses_consumers() -> None:
    """Concurrent selector and build calls retain distinct physical parentage."""
    barrier = Barrier(2)

    def run(name: str) -> ArtifactInput | None:
        """Overlap two active contexts before reading their references."""
        with canonical_call(ArtifactInput(artifact_id=name, sha256="a" * 64)):
            barrier.wait(timeout=10)
            return current_call_intent()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, ("selector", "build")))
    assert [row.artifact_id for row in results if row is not None] == ["selector", "build"]


def test_intent_keys_differ_by_intent_and_by_request_and_need_an_intent() -> None:
    """Different intents or bodies never share a key; outside an intent none is derived."""
    intent = ArtifactInput(artifact_id="structured-intent-fixture", sha256="1" * 64)
    other = ArtifactInput(artifact_id="structured-intent-other", sha256="2" * 64)
    url = "https://compatible.fixture/v1/chat/completions"
    assert intent_idempotency_key(url, {"model": "m"}) is None
    with canonical_call(intent):
        base = intent_idempotency_key(url, {"model": "m"})
        other_body = intent_idempotency_key(url, {"model": "n"})
        other_url = intent_idempotency_key(url + "?v=2", {"model": "m"})
    with canonical_call(other):
        other_intent = intent_idempotency_key(url, {"model": "m"})
    assert base is not None
    assert len({base, other_body, other_url, other_intent}) == 4
