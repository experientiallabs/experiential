"""Project-scoped provider receipts and accounting in the shared content database."""

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Literal, Self, cast
from uuid import uuid4

from pydantic import Field, JsonValue, model_validator

from exp.common.core.artifacts import (
    ArtifactEnvelope,
    ArtifactInput,
    ContractModel,
    SecretBoundaryError,
    assert_key_secret_free,
    assert_prose_secret_free,
    assert_secret_free,
    assert_text_secret_free,
    canonical_json_bytes,
    redact_recorded_json,
    stable_id,
)
from exp.common.project.errors import ArtifactStoreError
from exp.common.project.manifests import artifact_input
from exp.common.project.records import ProjectRecords
from exp.common.project.store import ProjectStore
from exp.common.release_revision import installed_release_revision


class ResponseRetentionError(ArtifactStoreError):
    """A decoded response failed content validation before its receipt was written."""


class _Response(ContractModel):
    """Exact encoded provider output retained as data rather than credential configuration.

    Attributes:
        payload: Original encoded response, without normalization or redaction.
    """

    payload: str


def validate_provider_response(payload: str) -> None:
    """Validate encoded output using its matching structured or plain-text boundary.

    Args:
        payload: Encoded response, which may be arbitrary text or serialized JSON.

    Raises:
        ArtifactStoreError: The response violates the credential boundary or decoder depth limit.
    """
    try:
        try:
            value = _response_json(payload)
        except json.JSONDecodeError:
            assert_text_secret_free(payload)
        else:
            _validate_response_values(value)
    except SecretBoundaryError as exc:
        raise ArtifactStoreError(
            "provider response violates the secret boundary (credential-like content). "
            "Remove credential-bearing fields, assignments, and secret values from the output, "
            "then start a fresh operation. The rejected response was not saved."
        ) from exc
    except RecursionError as exc:
        raise ArtifactStoreError(
            "provider response exceeds the JSON nesting supported by the decoder. "
            "Simplify the nested JSON output, then start a fresh operation. "
            "The rejected response was not saved."
        ) from exc


def _response_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    """Reject duplicate keys before parsing can discard any retained response content."""
    value: dict[str, JsonValue] = {}
    for key, nested in pairs:
        if key in value:
            raise ArtifactStoreError(
                "provider response violates the secret boundary (duplicate JSON keys). "
                "Remove duplicate keys from the encoded output, then start a fresh operation. "
                "The rejected response was not saved."
            )
        value[key] = nested
    return value


def _response_validation_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    """Keep every nested duplicate value for credential inspection, without changing saved bytes.

    Model-generated text may be malformed JSON. The outer encoded receipt still requires
    unique keys, but its string leaves are output data. Folding repeated values into a
    validation-only list prevents both secret hiding and loss of paid invalid output.
    """
    value: dict[str, JsonValue] = {}
    for key, nested in pairs:
        value[key] = [value[key], nested] if key in value else nested
    return value


def _response_json(payload: str, *, preserve_nested_duplicates: bool = False) -> JsonValue:
    """Decode fields and string content without discarding duplicate object members.

    Integer literals stay as digit strings in this validation-only view, avoiding Python's
    integer-conversion limit. Persistence retains the original response, including number types.
    """
    return cast(
        JsonValue,
        json.loads(
            payload,
            object_pairs_hook=(
                _response_validation_object if preserve_nested_duplicates else _response_object
            ),
            parse_int=str,
        ),
    )


def has_duplicate_recorded_json_keys(value: str) -> bool:
    """Detect ambiguous JSON keys in an encoded string and its nested string values.

    Malformed non-JSON text remains ordinary recorded evidence. This uses the
    same strict decoder as request admission, without retaining decoded data.
    """
    if not value.lstrip().startswith(("{", "[", '"')):
        return False
    try:
        decoded = _response_json(value)
    except ArtifactStoreError:
        return True
    except (json.JSONDecodeError, RecursionError):
        return False
    if decoded == value:
        return False
    pending: list[JsonValue] = [decoded]
    while pending:
        item = pending.pop()
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
        elif isinstance(item, str) and has_duplicate_recorded_json_keys(item):
            return True
    return False


def _validate_response_values(value: JsonValue) -> None:
    """Check credential fields and assignments, including JSON encoded inside string leaves."""
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            for key, nested in current.items():
                assert_key_secret_free(key)
                pending.append(nested)
        elif isinstance(current, list):
            pending.extend(current)
        elif isinstance(current, str):
            assert_prose_secret_free(current)
            try:
                nested = _response_json(current, preserve_nested_duplicates=True)
            except json.JSONDecodeError:
                continue
            if nested != current:
                pending.append(nested)


def _unpack_recording(value: JsonValue) -> JsonValue:
    """Expose embedded JSON tool schemas and arguments to the recorded-data boundary."""
    if isinstance(value, dict):
        return {key: _unpack_recording(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_unpack_recording(item) for item in value]
    if isinstance(value, str) and value.lstrip().startswith(("{", "[", '"')):
        try:
            decoded = _response_json(value)
        except json.JSONDecodeError:
            return value
        return _unpack_recording(decoded)
    return value


def validate_recorded_request(value: JsonValue) -> None:
    """Require an already sanitized recording before digest-only gateway admission.

    Args:
        value: Complete recorded-evidence request before the HTTP transport.

    Raises:
        ValueError: Sanitization would change the supplied evidence, or an
            embedded document has duplicate keys or cannot be safely inspected.
    """
    try:
        assert_secret_free(value)
        unpacked = _unpack_recording(value)
        assert_secret_free(unpacked)
        _, changes = redact_recorded_json(unpacked)
        if changes:
            raise SecretBoundaryError("recorded request requires redaction")
    except (ValueError, ArtifactStoreError, RecursionError):
        raise ValueError(
            "Unsafe recorded gateway request. Redact credentials and remove duplicate JSON keys."
        ) from None


class RequestReceipt(ContractModel):
    """One request reservation or completed provider response.

    Attributes:
        fingerprint: Exact request and pricing identity.
        charge: Settled cost or retained unresolved reservation, in USD.
        charge_is_upper_bound: Whether the retained amount bounds the liability. False
            preserves an estimate for unpriced usage without pretending it is settled spend.
        response: Immutable response artifact, including paid results with unknown pricing.
        state: Whether dispatch is pending, complete, unresolved, or certified wholly unpaid.
        unbilled_attempts: Exact positive attempt count for a terminal wholly unpaid request.
            Absent for existing receipts and all other states.
    """

    fingerprint: str
    charge: float = Field(ge=0, allow_inf_nan=False)
    charge_is_upper_bound: bool = Field(
        default=True, strict=True, exclude_if=lambda value: value is True
    )
    response: ArtifactInput | None = None
    state: Literal["pending", "complete", "unknown", "unbilled"]
    unbilled_attempts: int = Field(
        default=0, ge=0, strict=True, exclude_if=lambda value: value == 0
    )

    @model_validator(mode="after")
    def _validate_unbilled_failure(self) -> Self:
        """Only explicit wholly unpaid failures may retain a certified positive count."""
        if self.state == "unbilled":
            if (
                self.charge != 0
                or not self.charge_is_upper_bound
                or self.response is not None
                or self.unbilled_attempts == 0
            ):
                raise ValueError("unbilled receipt requires positive attempt proof and zero charge")
        elif self.unbilled_attempts:
            raise ValueError("unbilled attempt proof requires a terminal unbilled receipt")
        if self.state == "complete" and not self.charge_is_upper_bound:
            raise ValueError("completed receipt requires a known settled charge")
        return self


class _Total(ContractModel):
    """Atomic accounting total, including unresolved provider reservations.

    Attributes:
        charge: Sum of all retained request amounts in this execution namespace.
        unbounded_requests: Unresolved requests whose amounts are estimates, not bounds.
    """

    charge: float = Field(ge=0, allow_inf_nan=False)
    unbounded_requests: int = Field(
        default=0, ge=0, strict=True, exclude_if=lambda value: value == 0
    )


class RequestBudgetStore:
    """Bind accounting and response artifacts to one project and execution identity."""

    def __init__(self, project: ProjectStore, identity: str) -> None:
        """Select an execution namespace without creating state.

        Args:
            project: Owner of accounting records and immutable response artifacts.
            identity: Digest binding the approved execution's inputs and prices.
        """
        self._project = project
        self._identity = identity
        self._records = ProjectRecords(
            project.paths.root, project.paths.project_id, f"request-budget/{identity}"
        )

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Serialize short admission or settlement mutations, excluding provider calls."""
        with self._records.transaction():
            yield

    def authorize(self, limit: float | None) -> None:
        """Append the approved aggregate limit, or null for uncapped accounting, to history."""
        self._records.append(
            str(uuid4()),
            canonical_json_bytes({"limit_usd": limit, "created_at": datetime.now(UTC).isoformat()}),
        )

    def read(self, key: str) -> RequestReceipt | None:
        """Read an exact request coordinate with verified metadata."""
        payload = self._records.read(f"request/{key}")
        return None if payload is None else RequestReceipt.model_validate_json(payload)

    def total(self) -> float:
        """Read the accounting total committed atomically with every request mutation."""
        payload = self._records.read("total")
        return 0.0 if payload is None else _Total.model_validate_json(payload).charge

    def has_unbounded_liability(self) -> bool:
        """Return whether any unresolved request lacks a proven monetary upper bound."""
        payload = self._records.read("total")
        return payload is not None and _Total.model_validate_json(payload).unbounded_requests > 0

    def write(self, key: str, receipt: RequestReceipt) -> None:
        """Commit a receipt and its accounting delta together.

        Args:
            key: Exact scope, role, and ordinal digest within this execution.
            receipt: Reservation or settlement replacing the previous charge atomically.
        """
        with self.transaction():
            previous = self.read(key)
            payload = self._records.read("total")
            prior_total = (
                _Total(charge=0) if payload is None else _Total.model_validate_json(payload)
            )
            total = math.fsum(
                (prior_total.charge, -(previous.charge if previous else 0), receipt.charge)
            )
            unbounded = (
                prior_total.unbounded_requests
                - int(previous is not None and not previous.charge_is_upper_bound)
                + int(not receipt.charge_is_upper_bound)
            )
            self._records.write(f"request/{key}", canonical_json_bytes(receipt))
            self._records.write(
                "total",
                canonical_json_bytes(_Total(charge=max(0.0, total), unbounded_requests=unbounded)),
            )

    def complete(
        self, key: str, cost: float | None, payload: str, *, retain_bound_on_unknown: bool = False
    ) -> None:
        """Atomically bind paid response bytes and replace the conservative reservation.

        Args:
            key: Request coordinate with a durable pending reservation.
            cost: Validated settled charge, or None to retain the original reservation.
            payload: Encoded response to retain for exact replay.
            retain_bound_on_unknown: Keep the existing upper bound for an unresolved but
                strictly bounded operation. An estimate can never become a bound here.

        Raises:
            ValueError: The coordinate has no pending reservation.
        """
        with self.transaction():
            previous = self.read(key)
            if previous is None or previous.state != "pending":
                raise ValueError("provider request does not have a pending reservation")
            try:
                validate_provider_response(payload)
            except ArtifactStoreError as exc:
                raise ResponseRetentionError(str(exc)) from None
            manifest = self._project.artifacts.write(
                artifact_id=stable_id("request-response", {"budget": self._identity, "key": key}),
                artifact_type="provider-response",
                envelope=ArtifactEnvelope(
                    schema_version=2,
                    created_at=datetime.now(UTC),
                    code_revision=installed_release_revision(),
                ),
                files={"response.json": canonical_json_bytes(_Response(payload=payload))},
            )
            self.write(
                key,
                previous.model_copy(
                    update={
                        "charge": previous.charge if cost is None else cost,
                        "charge_is_upper_bound": cost is not None
                        or (retain_bound_on_unknown and previous.charge_is_upper_bound),
                        "response": artifact_input(manifest),
                        "state": "unknown" if cost is None else "complete",
                    }
                ),
            )

    def response(self, receipt: RequestReceipt) -> str:
        """Verify the bound response manifest and payload before exact replay.

        Args:
            receipt: Completed request with an exact immutable response pointer.

        Returns:
            Original encoded response after manifest and content digest verification.

        Raises:
            ValueError: The response pointer is absent or its manifest changed.
        """
        pointer = receipt.response
        if pointer is None:
            raise ValueError("completed provider request has no response receipt")
        stored = self._project.artifacts.read(pointer.artifact_id)
        if artifact_input(stored.manifest) != pointer:
            raise ValueError("saved provider response identity changed")
        if stored.manifest.schema_version == 1:
            return self._project.artifacts.read_bytes(pointer.artifact_id, "response.txt").decode(
                "utf-8"
            )
        if stored.manifest.schema_version != 2:
            raise ValueError("saved provider response schema is unsupported")
        payload = self._project.artifacts.read_bytes(pointer.artifact_id, "response.json")
        return _Response.model_validate_json(payload).payload
