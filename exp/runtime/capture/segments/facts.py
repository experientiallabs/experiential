"""Collector records delivered with their native facts: identity without a decode.

A collector built with ``facts_output=True`` hands each record as
``("facts", facts_json, record)`` (:mod:`exp.runtime.gateway.native_capture_facts`):
the facts (identity, completeness, response flags and the storage-plan byte
spans) were computed natively while the record was encoded, and ``record`` is
exactly what bytes output would hand. A destination reads identity from the
facts and applies a storage plan with :meth:`FactedRecord.planned`, a byte
splice, instead of decoding and re-encoding the record.

Records that do not come from such a collector carry no facts and keep the
decoding path (:func:`exp.runtime.capture.segments.records.parse_capture_record`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final
from uuid import UUID

from pydantic import ValidationError

from exp.runtime.capture.segments.raw import RawCaptureSource
from exp.runtime.capture.segments.records import (
    CaptureRecordError,
    OrganizationResolver,
    RawCaptureRecord,
    organization_uuid,
)
from exp.runtime.capture.segments.split_records import SplitRecordError, parse_split_record
from exp.runtime.gateway.native_capture_facts import CAPTURE_FACTS_TAG, CaptureRecordFacts

_FACTS_TUPLE_LENGTH: Final = 3


@dataclass(frozen=True, slots=True)
class FactedRecord:
    """One collector record and the native facts delivered beside it.

    Attributes:
        facts: The validated native facts.
        record: The record bytes, or a split record's tuple, exactly as bytes output hands it.
        org_id: The organization, as the destination's resolver mapped it.
    """

    facts: CaptureRecordFacts
    record: RawCaptureRecord
    org_id: UUID

    def planned(self, *, keep_prompt: bool, keep_response: bool) -> bytes:
        """The record with the parts a storage plan drops removed, by splice.

        Raises:
            CaptureRecordError: A split record (its skeleton carries no spans;
                refused whole, stricter than the plan), or facts that do not
                describe these bytes.
        """
        if not isinstance(self.record, bytes) or self.facts.split:
            msg = "storage plan drops a part of a spilled record; the record is not stored"
            raise CaptureRecordError(msg)
        try:
            return self.facts.planned(
                self.record, keep_prompt=keep_prompt, keep_response=keep_response
            )
        except ValueError as error:
            msg = "capture facts do not describe their record"
            raise CaptureRecordError(msg) from error


def raw_source(faceted: FactedRecord, record: bytes | None = None) -> RawCaptureSource:
    """The raw capture source of a collector record, read from its facts (no decode).

    ``record`` replaces the delivered bytes (a planned record keeps the
    delivered record's identity). ``captured_at`` stays unset: the record's
    own value is Unix seconds, so a segment record is dated at receipt.

    Raises:
        CaptureRecordError: A split record that breaks its contract.
    """
    split = None
    body = record
    if body is None:
        try:
            parsed = parse_split_record(faceted.record)
        except SplitRecordError as error:
            raise CaptureRecordError(str(error)) from error
        if parsed is not None:
            body, split = parsed
        elif isinstance(faceted.record, bytes):
            body = faceted.record
        else:
            msg = "capture record is not JSON"
            raise CaptureRecordError(msg)
    facts = faceted.facts
    return RawCaptureSource(
        facts.request_id,
        faceted.org_id,
        facts.complete,
        body,
        split,
        protocol=facts.protocol,
        model=facts.model_id,
    )


def unwrap_capture_facts(
    delivered: RawCaptureRecord, *, organization: OrganizationResolver = organization_uuid
) -> FactedRecord | None:
    """The facts of a collector record, or None for a record delivered without them.

    Args:
        delivered: The item the collector handed the destination.
        organization: Maps the facts' organization identifier to a UUID.

    Raises:
        CaptureRecordError: A facts tuple that breaks the facts contract.
    """
    if not (isinstance(delivered, tuple) and delivered and delivered[0] == CAPTURE_FACTS_TAG):
        return None
    if len(delivered) != _FACTS_TUPLE_LENGTH or not isinstance(delivered[1], (bytes, str)):
        msg = "capture facts record is not a (tag, facts, record) tuple"
        raise CaptureRecordError(msg)
    try:
        facts = CaptureRecordFacts.model_validate_json(delivered[1])
    except ValidationError as error:
        msg = "capture facts do not match the facts contract"
        raise CaptureRecordError(msg) from error
    record = delivered[2]
    if not isinstance(record, (bytes, tuple)):
        msg = "capture facts record carries no record"
        raise CaptureRecordError(msg)
    org_id = organization(facts.scope.organization_id)
    if org_id is None:
        msg = "capture facts have no valid organization"
        raise CaptureRecordError(msg)
    return FactedRecord(facts=facts, record=record, org_id=org_id)


def without_facts(
    delivered: RawCaptureRecord, *, organization: OrganizationResolver = organization_uuid
) -> RawCaptureRecord:
    """The record of a delivered item, dropping facts a destination does not read.

    Raises:
        CaptureRecordError: A facts tuple that breaks the facts contract.
    """
    faceted = unwrap_capture_facts(delivered, organization=organization)
    return delivered if faceted is None else faceted.record
