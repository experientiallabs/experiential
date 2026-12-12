"""Tests for the admission reply's once-per-payload route encoding."""

from __future__ import annotations

import json

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.native_admission_reply import UPSTREAM_PAYLOAD_FROM, shared_payload_route


def _entry(deployment_id: str, payload: JsonObject | None) -> JsonObject:
    """Build one minimal wire entry."""
    return {"deployment_id": deployment_id, "upstream_payload": payload, "url": "https://x.test"}


def test_a_payload_object_several_rungs_share_is_written_once() -> None:
    """Later rungs holding the same object name its first rung instead of repeating it."""
    shared: JsonObject = {"model": "claude", "messages": [{"role": "user", "content": "hi"}]}
    other: JsonObject = {"model": "glm"}
    route = [_entry("a", shared), _entry("b", other), _entry("c", shared), _entry("d", shared)]
    before = json.dumps(route)
    entries = shared_payload_route(route)
    assert entries[0] is route[0]
    assert entries[1] is route[1]
    assert entries[2] == {"deployment_id": "c", "url": "https://x.test", UPSTREAM_PAYLOAD_FROM: 0}
    assert entries[3][UPSTREAM_PAYLOAD_FROM] == 0
    assert json.dumps(route) == before  # the admitted route itself is never modified


def test_equal_but_distinct_payloads_and_body_signed_rungs_keep_their_own() -> None:
    """Only identity shares: an equal copy, or a null payload, is written as before."""
    payload: JsonObject = {"model": "claude"}
    route = [
        _entry("a", payload),
        _entry("b", dict(payload)),
        _entry("c", None),
        _entry("d", None),
    ]
    assert shared_payload_route(route) == route
