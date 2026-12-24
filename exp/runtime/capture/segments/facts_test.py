"""Tests for reading capture identity and storage plans from the native facts."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from exp.runtime.capture.segments.facts import raw_source, unwrap_capture_facts, without_facts
from exp.runtime.capture.segments.raw import RawCaptureSource
from exp.runtime.capture.segments.records import (
    CaptureRecordError,
    apply_storage_plan,
    parse_capture_record,
)
from exp.runtime.gateway.native_capture import CaptureConfiguration

if TYPE_CHECKING:
    from exp_gateway_native import FactsRecord

native = pytest.importorskip("exp_gateway_native")

_ORG = "00000000-0000-4000-8000-000000000001"


def collected_record() -> FactsRecord:
    """One record exactly as the worker's collector delivers it (facts output)."""
    received: list[FactsRecord] = []

    def write(records: tuple[FactsRecord, ...]) -> list[bool]:
        """Collect the submitted facts and acknowledge every record."""
        received.extend(records)
        return [True] * len(records)

    collector = native.CaptureCollector.batched(
        CaptureConfiguration(settlement_required=False).model_dump_json(),
        write,
        bytes_output=True,
        facts_output=True,
    )
    assert collector.begin(
        json.dumps(
            {
                "request_id": "request-1",
                "scope": {
                    "organization_id": _ORG,
                    "identity_id": "identity",
                    "application_id": "gateway",
                },
                "protocol": "chat_completions",
                "model_id": "model",
                "context": {
                    "schema_version": 1,
                    "source_json": '{"a": 1}',
                    "request": {"messages": [{"role": "user", "content": "secret task"}]},
                },
            }
        )
    )
    # A prompt checkpoint: keep the prompt; no response was observed.
    collector.settle("request-1", True, False)  # noqa: FBT003 - native positional signature
    assert collector.close(5)
    [record] = received
    return record


def test_a_collector_record_reads_its_identity_from_the_facts_without_a_decode() -> None:
    """The source the facts give equals the source a decode gives, byte for byte."""
    delivered = collected_record()
    faceted = unwrap_capture_facts(delivered)
    assert faceted is not None
    assert str(faceted.org_id) == _ORG
    assert raw_source(faceted) == RawCaptureSource.parse(faceted.record)
    assert without_facts(delivered) is faceted.record


def test_a_record_delivered_without_facts_keeps_the_decoding_path() -> None:
    """A batch line or a record read back from Storage carries no facts."""
    record = unwrap_capture_facts(collected_record())
    assert record is not None
    assert unwrap_capture_facts(record.record) is None
    assert without_facts(record.record) is record.record


def test_a_prompt_out_plan_is_the_same_record_a_decoded_rewrite_stores() -> None:
    """Dropping the prompt by splice equals the decoded storage plan."""
    faceted = unwrap_capture_facts(collected_record())
    assert faceted is not None
    planned = faceted.planned(keep_prompt=False, keep_response=True)
    decoded = apply_storage_plan(
        parse_capture_record(faceted.record), store_request=False, store_response=True
    )
    assert json.loads(planned) == decoded.record
    assert b"secret task" not in planned
    assert raw_source(faceted, planned).request_id == "request-1"


def test_a_response_out_plan_also_clears_the_response_derived_fields() -> None:
    """Stricter than the decoded plan: the engine clears what the response implies."""
    faceted = unwrap_capture_facts(collected_record())
    assert faceted is not None
    planned = json.loads(faceted.planned(keep_prompt=True, keep_response=False))
    assert planned["response"] is None
    assert planned["metrics"] is None
    assert "transport" not in planned


@pytest.mark.parametrize(
    "delivered",
    [
        ("facts", b"{}", b"{}"),
        ("facts", b"not json", b"{}"),
        ("facts", b"{}"),
    ],
)
def test_facts_that_break_the_contract_are_refused(delivered: tuple[object, ...]) -> None:
    """A malformed facts tuple is a contract violation, never an unnoticed pass."""
    with pytest.raises(CaptureRecordError):
        unwrap_capture_facts(delivered)
