"""The self-contained capture records a batched collector destination receives.

A collector built with ``completion_references=False`` hands its destination
self-contained schema 1 records: a prompt checkpoint when it takes one, then
the terminal record carrying the response. This module checks that contract,
reads a record's identity and applies a tighten-only storage plan to a whole
record. Records arrive as JSON text, or as split records
(:mod:`exp.runtime.capture.segments.split_records`) whose skeleton is checked
the same way.

The record's ``request.scope.organization_id`` is the authenticated
organization. Segments key every record by a UUID, so a destination maps that
identifier through an :data:`OrganizationResolver`; :func:`organization_uuid`
is the default.
"""

from __future__ import annotations

import copy
import json
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Final, cast
from uuid import UUID

from pydantic import JsonValue

from exp.common.core.artifacts import JsonObject
from exp.runtime.capture.segments.split_records import (
    SplitParts,
    SplitRecordError,
    parse_split_record,
    require_messages,
    response_frames_part,
)

# The collector's record bound.
RECORD_MAX_BYTES: Final = 16 * 1024 * 1024
CAPTURE_PROTOCOLS: Final = frozenset(
    {"chat_completions", "responses", "messages", "generate_content"}
)
# Organization identifiers that are not UUIDs map into this namespace.
ORGANIZATION_NAMESPACE: Final = UUID("6f0c3a52-4f1e-5c38-9a52-1d4be0f7c2a1")

# Record fields derived from the response; a plan that keeps the response out nulls them.
RESPONSE_DERIVED_FIELDS: Final = (
    "provider_reasoning",
    "provider_reasoning_source_json",
    "provider_tool_calls_json",
    "metrics",
    "gemini_thought_parts_source_json",
)

# One prepared collector record: whole JSON, or a split record's tuple.
type RawCaptureRecord = str | bytes | tuple[object, ...]
# Maps a record's authenticated organization identifier to its UUID, or None to refuse it.
type OrganizationResolver = Callable[[str], UUID | None]


class CaptureRecordError(ValueError):
    """A capture record does not match the self-contained record contract."""


def organization_uuid(organization_id: str) -> UUID:
    """The default organization mapping: a UUID as itself, anything else by name.

    A deployment whose identity layer issues UUIDs keeps them; any other
    identifier maps to a stable name-based UUID, so every record still gets a
    segment organization.
    """
    try:
        return UUID(organization_id)
    except ValueError:
        return uuid.uuid5(ORGANIZATION_NAMESPACE, organization_id)


@dataclass(frozen=True, slots=True)
class CaptureRecord:
    """One parsed capture record and the identity it was captured under.

    Attributes:
        request_id: The authenticated request identifier.
        org_id: The organization, as the destination's resolver mapped it.
        protocol: The public protocol of the request.
        record: The decoded record (a split record's skeleton).
        split: The disk parts that complete a split record; None for a whole record.
    """

    request_id: str
    org_id: UUID
    protocol: str
    record: JsonObject
    split: SplitParts | None = None

    @property
    def complete(self) -> bool:
        """Whether the record carries the request's response."""
        return self.record.get("response") is not None


def parse_capture_record(
    raw: RawCaptureRecord, *, organization: OrganizationResolver = organization_uuid
) -> CaptureRecord:
    """Decode one prepared record and check the self-contained record contract.

    A split record's skeleton is checked the same way; its message list may be
    a reference to a disk part.

    Args:
        raw: The record as the collector delivered it.
        organization: Maps the record's organization identifier to a UUID.

    Raises:
        CaptureRecordError: The record is too large, not JSON, or not a
            self-contained capture record of a known protocol and identity.
    """
    text, split = unwrap_split(raw)
    if len(text) > RECORD_MAX_BYTES:
        msg = "capture record exceeds the record bound"
        raise CaptureRecordError(msg)
    try:
        record = json.loads(text)
    except ValueError as error:
        msg = "capture record is not JSON"
        raise CaptureRecordError(msg) from error
    request = json_object(record, "record").get("request")
    context = json_object(json_object(request, "request").get("context"), "context")
    messages = json_object(context.get("request"), "context request").get("messages")
    try:
        require_messages(messages, split)
    except SplitRecordError:
        messages = None
    if record.get("schema_version") != 1 or context.get("schema_version") != 1 or messages is None:
        msg = "capture record is not a self-contained schema 1 record"
        raise CaptureRecordError(msg)
    request = json_object(request, "request")
    protocol = request.get("protocol")
    request_id = request.get("request_id")
    scope = json_object(request.get("scope"), "scope").get("organization_id")
    org_id = organization(scope) if isinstance(scope, str) else None
    if (
        protocol not in CAPTURE_PROTOCOLS
        or not isinstance(request_id, str)
        or not request_id
        or org_id is None
    ):
        msg = "capture record has no valid identity"
        raise CaptureRecordError(msg)
    response = record.get("response")
    try:
        valid = response is None or _valid_response(response, split)
    except SplitRecordError as error:
        raise CaptureRecordError(str(error)) from error
    if not valid:
        msg = "capture record response does not match the response contract"
        raise CaptureRecordError(msg)
    return CaptureRecord(
        request_id=request_id, org_id=org_id, protocol=str(protocol), record=record, split=split
    )


def unwrap_split(raw: RawCaptureRecord) -> tuple[str | bytes, SplitParts | None]:
    """Return a record's JSON text and, for a split record, its parts.

    Raises:
        CaptureRecordError: A split record breaks its contract, or a record
            is neither JSON text nor a split record.
    """
    try:
        parsed = parse_split_record(raw)
    except SplitRecordError as error:
        raise CaptureRecordError(str(error)) from error
    if parsed is not None:
        return parsed
    if not isinstance(raw, (str, bytes)):
        msg = "capture record is not JSON"
        raise CaptureRecordError(msg)
    return raw, None


def json_object(value: object, name: str) -> JsonObject:
    """Return ``value`` as a JSON object, or refuse the record.

    Raises:
        CaptureRecordError: ``value`` is not a JSON object.
    """
    if not isinstance(value, dict):
        msg = f"capture record {name} is not an object"
        raise CaptureRecordError(msg)
    # Every caller passes the result of json.loads, whose objects are JSON by construction.
    return cast(JsonObject, value)


def _valid_response(response: JsonValue, split: SplitParts | None) -> bool:
    """Return whether a response is a json body or an sse frame list.

    A split record's stream may name its frames part instead.
    """
    if not isinstance(response, Mapping):
        return False
    kind = response.get("kind")
    if kind == "sse":
        frames = response.get("frames")
        return isinstance(frames, list) or (
            split is not None and response_frames_part(response, split) is not None
        )
    return kind == "json" and "body" in response


def apply_storage_plan(
    capture: CaptureRecord, store_request: bool, store_response: bool
) -> CaptureRecord:
    """Drop a part the storage plan forbids (tighten only).

    ``store_request=False`` empties the messages and drops the wire request and
    the two context members that repeat the prompt (``source_json``, the exact
    escaped copy of the document the collector keeps for text with a NUL or
    lone surrogate, and ``provider_context``, replayed reasoning);
    ``store_response=False`` drops the response with every field derived from
    it (:data:`RESPONSE_DERIVED_FIELDS` become null, Gemini thought parts an
    empty list) and removes the provider logprobs and the relay transport, the
    same result as the native collector's span-based plan
    (``exp.runtime.gateway.native_capture_facts``).

    Whole records only: a split record that may not keep one of its parts is
    refused whole, which is stricter, never looser.

    Raises:
        CaptureRecordError: A split record whose plan drops a part.
    """
    if store_request and store_response:
        return capture
    if capture.split is not None:
        msg = "storage plan drops a part of a spilled record; the record is not stored"
        raise CaptureRecordError(msg)
    record = copy.deepcopy(capture.record)
    if not store_response:
        record["response"] = None
        for field in RESPONSE_DERIVED_FIELDS:
            if record.get(field) is not None:
                record[field] = None
        if record.get("gemini_thought_parts"):
            record["gemini_thought_parts"] = []
        # The relay transport (headers, timing, the wire request) is evidence of
        # the response: a record whose response may not be kept carries none.
        for member in ("provider_logprobs", "transport"):
            record.pop(member, None)
    if not store_request:
        context = json_object(json_object(record["request"], "request")["context"], "context")
        json_object(context["request"], "context request")["messages"] = []
        for repeated in ("source_json", "provider_context"):
            context.pop(repeated, None)
        transport = record.get("transport")
        if isinstance(transport, dict):
            transport.pop("wire_request", None)
    return replace(capture, record=record)
