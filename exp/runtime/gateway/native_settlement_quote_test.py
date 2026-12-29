"""Tests for settlement pricing, reply extensions and recovery of quoted usage."""

from __future__ import annotations

import json
import time

import pytest

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.contracts import (
    GatewayEvent,
)
from exp.runtime.gateway.native_accounting import (
    NativeBridgeError,
)
from exp.runtime.gateway.native_accounting_recovery import settle_swept
from exp.runtime.gateway.native_accounting_test import (
    _completed,
    _extending_registry,
    _ExtendingLedger,
    _registry,
    _start,
)
from exp.runtime.gateway.native_settlement_quote import settlement_reply


def test_a_quote_prices_exactly_what_the_later_settlement_writes() -> None:
    """The host prices the normalized terminal the settlement then writes; nothing is retained."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    payload: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": started["attempt_id"],
        "outcome": "failed",
        "usage": {"input_tokens": 7, "output_tokens": 3},
        "failure": {"failure_class": "cancelled", "safe_message": "caller disconnected"},
        "finalize": True,
        "opened": True,
        "dispatched": True,
        "usage_incomplete_due_to_disconnect": True,
    }
    encoded = json.dumps(payload)
    assert registry.price(encoded) == "{}"
    assert ledger.finished == []
    # Priced means owned by recovery: the sweep replays it, never abandons it.
    assert entry.pending_settlement == payload
    assert registry.accounting_healthy
    assert registry.entry(entry.authorization.request_id) is entry
    registry.settle(encoded)
    assert len(ledger.priced) == 1
    priced = ledger.priced[0]
    assert priced["attempt_id"] == started["attempt_id"]
    assert priced["terminal_event"] == ledger.terminal_events[-1]
    assert priced["finalize_request"] is True
    assert ledger.finished[-1]["finalize"] is True
    assert registry.entry(entry.authorization.request_id) is None


def test_the_provider_reported_cost_reaches_the_price_and_settle_callbacks() -> None:
    """OpenRouter's reported charge rides the usage both host callbacks receive, unchanged."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    payload: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": started["attempt_id"],
        "outcome": "completed",
        "usage": {
            "input_tokens": 14,
            "output_tokens": 543,
            "provider_reported_cost_nano_usd": 1_600_000,
        },
        "upstream_provider": "Fireworks",
        "finalize": True,
        "opened": True,
    }
    encoded = json.dumps(payload)
    assert registry.price(encoded) == "{}"
    registry.settle(encoded)
    priced = ledger.priced[0]["terminal_event"]
    assert isinstance(priced, GatewayEvent) and priced.usage is not None
    assert priced.usage.provider_reported_cost_nano_usd == 1_600_000
    settled = ledger.terminal_events[-1]
    assert settled is not None and settled.usage is not None
    assert settled.usage.provider_reported_cost_nano_usd == 1_600_000
    assert ledger.upstream_providers[-1] == "Fireworks"


def test_a_quote_reply_carries_the_hosts_response_extensions_once() -> None:
    """The priced reply hands the extension over; the later settle reply is plain."""
    ledger = _ExtendingLedger()
    registry, entry = _extending_registry(ledger)
    started = _start(registry, ordinal=0)
    encoded = _completed(entry, started["attempt_id"], finalize=True)
    reply = json.loads(registry.price(encoded))
    assert reply == {
        "response_extensions": {
            "usage": {"cost": 0.0016, "is_byok": False},
            "body": {"provider": "example"},
            "headers": [["x-example-notice", "settled"]],
        }
    }
    assert registry.settle(encoded) == "{}"
    assert ledger.taken == [entry.authorization.request_id]


def test_the_recovery_sweep_leaves_a_quoted_settlements_extensions_for_the_quote_reply() -> None:
    """A sweep that commits a just-quoted settlement does not consume the quote's extensions."""
    ledger = _ExtendingLedger()
    registry, entry = _extending_registry(ledger)
    started = _start(registry, ordinal=0)
    data = json.loads(_completed(entry, started["attempt_id"], finalize=True))
    request_id = entry.authorization.request_id
    entry.pending_settlement = data
    assert settle_swept(registry, request_id, entry, data)
    assert ledger.taken == []
    assert len(ledger.finished) == 1
    reply = json.loads(settlement_reply(ledger, data))
    assert reply["response_extensions"]["usage"]["cost"] == 0.0016


def test_a_failed_quote_retains_nothing_and_the_settlement_still_lands() -> None:
    """A quote failure is the data plane's cue to settle first; it leaves no recovery state."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    encoded = json.dumps(
        {
            "request_id": entry.authorization.request_id,
            "attempt_id": started["attempt_id"],
            "outcome": "completed",
            "usage": {"input_tokens": 11, "output_tokens": 2},
            "tool_names": [],
            "failure": None,
            "finalize": True,
            "opened": True,
        }
    )
    ledger.fail_prices = 1
    with pytest.raises(NativeBridgeError):
        registry.price(encoded)
    assert entry.pending_settlement is None
    assert registry.accounting_healthy
    registry.settle(encoded)
    assert len(ledger.finished) == 1


def test_an_expired_priced_settlement_is_replayed_not_abandoned() -> None:
    """A stream still flushing its priced terminal past its deadline settles as priced."""
    registry, ledger, entry = _registry()
    started = _start(registry, ordinal=0)
    payload: JsonObject = {
        "request_id": entry.authorization.request_id,
        "attempt_id": started["attempt_id"],
        "outcome": "completed",
        "usage": {"input_tokens": 9, "output_tokens": 4},
        "tool_names": [],
        "failure": None,
        "finalize": True,
        "opened": True,
    }
    registry.price(json.dumps(payload))
    entry.deadline_monotonic = time.monotonic() - 60
    registry.sweep_expired()
    assert registry.entry(entry.authorization.request_id) is None
    assert ledger.finished == [
        {"attempt_id": started["attempt_id"], "failure_class": None, "finalize": True}
    ]
    assert ledger.priced[0]["terminal_event"] == ledger.terminal_events[-1]
    # The data plane's own delivery afterwards is a no-op, not a second write.
    assert registry.settle(json.dumps(payload)) == "{}"
    assert len(ledger.finished) == 1
