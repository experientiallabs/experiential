"""Canonical provenance, identity, hashing, and failure contracts.

The models in this module are the small pieces shared by every new immutable WMO artifact.
They deliberately contain no provider connection details or credential references.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from enum import StrEnum
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue, field_validator

JsonObject = dict[str, JsonValue]

ArtifactId = Annotated[
    str,
    Field(
        min_length=1,
        max_length=128,
        pattern=r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$",
    ),
]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

_SECRET_FIELD_NAMES = frozenset(
    {
        "access_token",
        "api_key",
        "api_key_env",
        "authorization",
        "credential",
        "credential_env",
        "credential_ref",
        "password",
        "refresh_token",
        "secret",
        "secret_env",
        "secret_ref",
        "token_env",
    }
)
_SECRET_VALUE_RULES = (
    ("sk-", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("xpl_", re.compile(r"\bxpl_[A-Za-z0-9_-]{12,}\b")),
    ("AKIA", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("xox", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}\b", re.IGNORECASE)),
)
_IGNORE_CASE_FLAG = int(re.IGNORECASE)
_SECRET_ENVIRONMENT_NAME_PATTERN = re.compile(
    r"\b(?:[A-Z][A-Z0-9]*_)*(?:API_KEY|ACCESS_TOKEN|AUTH_TOKEN|REFRESH_TOKEN|SECRET|"
    r"CREDENTIAL)(?:_[A-Z0-9]+)*\b"
)
_SECRET_REFERENCE_NAME = (
    r"access[_ -]?token|"
    r"api[_ -]?key(?:[_ -]?env)?|"
    r"authorization|"
    r"credential(?:[_ -]?(?:env|ref))?|"
    r"password|"
    r"refresh[_ -]?token|"
    r"secret(?:[_ -]?(?:env|ref))?|"
    r"token[_ -]?env"
)
_SECRET_REFERENCE_PATTERN = re.compile(rf"\b(?:{_SECRET_REFERENCE_NAME})\b", re.IGNORECASE)
_SECRET_KEY_FIELD_PATTERN = re.compile(
    rf"(?:^|[._:/ -])(?:{_SECRET_REFERENCE_NAME}|auth[_ -]?token)$",
    re.IGNORECASE,
)
_SECRET_ASSIGNMENT_SUFFIX_PATTERN = re.compile(
    r"(?:[\s\"'`]*[:=]|\s+(?:is|was|equals|set\s+to)\b)", re.IGNORECASE
)
SECRET_REDACTION_PLACEHOLDER = "[REDACTED]"
_SECRET_REDACTION_PATTERNS = (
    *(pattern for _, pattern in _SECRET_VALUE_RULES),
    _SECRET_ENVIRONMENT_NAME_PATTERN,
)


class ContractModel(BaseModel):
    """Base class for immutable, persisted contract boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class FailureCode(StrEnum):
    """Stable categories for a partial artifact or operation failure."""

    VALIDATION = "validation"
    UNSUPPORTED = "unsupported"
    TIMEOUT = "timeout"
    CONTEXT_OVERFLOW = "context_overflow"
    PROVIDER = "provider"
    BUDGET = "budget"
    CANCELLED = "cancelled"
    INTERNAL = "internal"


class FailureAttribution(StrEnum):
    """The runtime boundary that owns an operation failure."""

    AGENT = "agent"
    MODEL = "model"
    TOOL = "tool"
    ENVIRONMENT = "environment"
    RESET = "reset"
    CLEANUP = "cleanup"


class StructuredFailure(ContractModel):
    """A non-secret, machine-readable description of one failed operation.

    Attributes:
        code: Machine-readable failure category.
        message: Diagnostic describing the failure. Minimum length 1.
        retryable: Whether the caller may retry the operation. Defaults to False.
        exception_type: Exception class that produced the failure, if known.
        attribution: Component responsible for the failure.
        details: Structured diagnostic context. Empty by default.
    """

    code: FailureCode
    message: str = Field(min_length=1)
    retryable: bool = False
    exception_type: str | None = None
    attribution: FailureAttribution | None = None
    details: JsonObject = Field(default_factory=dict)


class SourceIdentity(ContractModel):
    """Identifies immutable source evidence without storing its raw payload.

    Attributes:
        kind: Provenance class. ``native-world`` marks replies executed by a native-owned
            executable world backend; ``simulation`` marks replies a simulated owner produced.
        source_id: Durable source label.
        sha256: Digest of the exact source content, when known.
    """

    kind: Literal["file", "otlp", "production", "native-world", "simulation", "manual", "generated"]
    source_id: str = Field(min_length=1, max_length=512)
    sha256: Sha256 | None = None


class ArtifactInput(ContractModel):
    """An immutable artifact consumed to produce another artifact.

    Attributes:
        artifact_id: Content-derived identifier of the saved artifact.
        sha256: SHA-256 digest used to verify the referenced content.
    """

    artifact_id: ArtifactId
    sha256: Sha256


class ArtifactEnvelope(ContractModel):
    """Provenance shared by every completed immutable artifact.

    Args:
        schema_version: Version of the stored contract.
        created_at: Time the completed artifact was materialized, with a timezone.
        inputs: Sorted immutable artifacts used to produce this artifact.
        code_revision: Exact code revision that wrote the artifact.
        source: Direct external source identity, when the artifact has one.

    Attributes:
        schema_version: Version of the serialized record format. At least 1.
        created_at: Creation time recorded by the producer.
        inputs: Exact upstream artifact references in canonical order. Empty by default.
        code_revision: Producer revision bound to the artifact. Minimum length 1, maximum length
            256.
        source: Provenance of the original input.
    """

    schema_version: int = Field(ge=1)
    created_at: AwareDatetime
    inputs: tuple[ArtifactInput, ...] = ()
    code_revision: str = Field(min_length=1, max_length=256)
    source: SourceIdentity | None = None

    @field_validator("inputs")
    @classmethod
    def _require_unique_sorted_inputs(
        cls, value: tuple[ArtifactInput, ...]
    ) -> tuple[ArtifactInput, ...]:
        """Require unique upstream inputs in canonical order."""
        input_ids = tuple(item.artifact_id for item in value)
        if len(set(input_ids)) != len(input_ids):
            raise ValueError("artifact inputs must not repeat an artifact_id")
        if input_ids != tuple(sorted(input_ids)):
            raise ValueError("artifact inputs must be sorted by artifact_id")
        return value


def envelope_matches_manifest(envelope: ArtifactEnvelope, manifest: ArtifactEnvelope) -> bool:
    """Report whether two artifact envelopes share identical provenance identity.

    Args:
        envelope: Domain artifact envelope loaded from a data file.
        manifest: Store-level manifest (or second envelope) to compare against.

    Returns:
        True when schema_version, created_at, inputs, code_revision, and source all match.
    """
    return (
        envelope.schema_version,
        envelope.created_at,
        envelope.inputs,
        envelope.code_revision,
        envelope.source,
    ) == (
        manifest.schema_version,
        manifest.created_at,
        manifest.inputs,
        manifest.code_revision,
        manifest.source,
    )


def sorted_unique_inputs(
    *inputs: ArtifactInput, error_type: type[Exception] = ValueError
) -> tuple[ArtifactInput, ...]:
    """Canonicalize artifact inputs into the exact order and uniqueness an envelope requires.

    Args:
        *inputs: Manifest-derived references, in any order and with repeated equal references.
        error_type: Domain error raised when one artifact ID carries conflicting digests.

    Returns:
        One input per artifact ID, ordered by artifact ID.

    Raises:
        Exception: `error_type` when an artifact ID appears with two different digests.
    """
    by_id: dict[str, ArtifactInput] = {}
    for item in inputs:
        previous = by_id.get(item.artifact_id)
        if previous is not None and previous != item:
            raise error_type(f"artifact input {item.artifact_id} has conflicting manifest digests")
        by_id[item.artifact_id] = item
    return tuple(by_id[artifact_id] for artifact_id in sorted(by_id))


class SecretBoundaryError(ValueError):
    """Raised when data intended for an immutable artifact names or contains a secret."""


def canonical_json_bytes(value: BaseModel | JsonValue) -> bytes:
    """Render a Pydantic model or JSON value as deterministic UTF-8 JSON.

    Args:
        value: The structured value to serialize.

    Returns:
        JSON with sorted keys, no insignificant whitespace, and no non-finite numbers.
    """
    payload: JsonValue
    if isinstance(value, BaseModel):
        payload = value.model_dump(mode="json", by_alias=True, exclude_none=False)
    else:
        payload = value
    # Always the stdlib encoder: orjson's encoder and decoder carry open memory-
    # safety advisories (PYSEC-2026-4403/4405/4406, no fixed release) and this
    # runs on customer-controlled nested arrays for every request's digest.
    return json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def canonical_jsonl_bytes(records: Sequence[BaseModel | JsonValue]) -> bytes:
    """Serialize ordered records as deterministic newline-terminated JSONL.

    Args:
        records: Ordered structured records to serialize, one per line.

    Returns:
        Canonical UTF-8 JSONL with a trailing newline, or empty bytes for no records.
    """
    payload = b"\n".join(canonical_json_bytes(record) for record in records)
    return payload + b"\n" if payload else b""


def sha256_bytes(payload: bytes) -> str:
    """Return the SHA-256 hex digest of an immutable artifact payload.

    Args:
        payload: Exact persisted bytes whose content-addressed identity is needed.

    Returns:
        The lowercase hexadecimal SHA-256 digest of the payload.
    """
    # Content-addressed artifact identity, not password or credential storage.
    return hashlib.sha256(payload, usedforsecurity=False).hexdigest()


def sha256_json(value: BaseModel | JsonValue) -> str:
    """Return the SHA-256 digest of `value`'s deterministic JSON serialization."""
    return sha256_bytes(canonical_json_bytes(value))


def stable_id(prefix: str, value: BaseModel | JsonValue) -> str:
    """Create a readable, content-addressed stable ID.

    Args:
        prefix: Lowercase artifact-kind prefix, such as ``task-set``.
        value: The structured content that fixes the identifier.

    Returns:
        A valid artifact ID containing the first 20 hexadecimal digest characters.

    Raises:
        ValueError: If ``prefix`` cannot begin an artifact ID.
    """
    candidate = f"{prefix}-{sha256_json(value)[:20]}"
    try:
        return validate_artifact_id(candidate)
    except ValueError as exc:
        raise ValueError("stable ID prefixes must be lowercase artifact ID components") from exc


def validate_artifact_id(value: str) -> str:
    """Validate a stable identifier used as one local artifact path component.

    Args:
        value: Proposed stable identifier.

    Returns:
        The validated identifier.

    Raises:
        ValueError: The identifier is not a canonical lower-case artifact ID.
    """
    if not re.fullmatch(r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$", value):
        raise ValueError("stable IDs must be lowercase components separated by '.', '_', or '-'")
    return value


def validate_artifact_file_path(value: str) -> PurePosixPath:
    """Validate one portable relative data-file path inside an artifact directory.

    Args:
        value: Proposed POSIX relative path stored in an immutable manifest.

    Returns:
        A normalized relative POSIX path safe to join below an artifact directory.

    Raises:
        ValueError: The path is empty, absolute, or contains a non-portable component.
    """
    path = PurePosixPath(value)
    components = value.split("/")
    if (
        not value
        or path.is_absolute()
        or "\x00" in value
        or "\\" in value
        or any(component in {"", ".", ".."} or ":" in component for component in components)
    ):
        raise ValueError(
            "artifact file paths must be non-empty relative POSIX paths with ordinary components"
        )
    return path


def assert_secret_free(value: BaseModel | JsonValue) -> None:
    """Reject secret values and unredacted credential configuration fields in artifacts.

    Public credential-variable names in recorded prose or code are ordinary text, not secret
    values. Structured fields such as ``api_key_env`` and ``credential_ref`` still cannot carry
    local provider configuration into evidence. Credential fields permit only the exact
    recorded-redaction placeholder. Explicit named tool input-schema slots preserve parameter
    names; credential literals in those schemas must use the same placeholder.

    Args:
        value: The structured content about to enter an immutable artifact.

    Raises:
        SecretBoundaryError: A credential-like key or well-known secret value was found.
    """
    payload: JsonValue
    if isinstance(value, BaseModel):
        payload = value.model_dump(mode="json", by_alias=True, exclude_none=False)
    else:
        payload = value
    _assert_json_value_secret_free(payload, path="$")


def assert_text_secret_free(value: str) -> None:
    """Reject known credential references and secret-like values in persisted text.

    Args:
        value: UTF-8 text about to enter an immutable artifact.

    Raises:
        SecretBoundaryError: The text includes a credential reference or secret-like value.
    """
    if _SECRET_REFERENCE_PATTERN.search(value) or _SECRET_ENVIRONMENT_NAME_PATTERN.search(value):
        raise SecretBoundaryError("immutable artifacts cannot contain credential references")
    if _has_secret_value(value):
        raise SecretBoundaryError("immutable artifacts cannot contain secret-like values")


def assert_prose_secret_free(value: str) -> None:
    """Allow credential terminology in prose while rejecting assignments and secret values.

    Credential terms followed by assignment punctuation or verbs remain prohibited, including
    ambiguous prose, because the assigned value may lack a recognizable token prefix.

    Args:
        value: Decoded prose about to enter an immutable artifact.

    Raises:
        SecretBoundaryError: The prose assigns a credential or includes a secret-like value.
    """
    if _has_credential_assignment(value):
        raise SecretBoundaryError("immutable artifacts cannot contain credential assignments")
    if _has_secret_value(value):
        raise SecretBoundaryError("immutable artifacts cannot contain secret-like values")


def assert_key_secret_free(value: str) -> None:
    """Reject credential fields and secret values while allowing descriptive JSON keys.

    A provider or namespace prefix does not make a terminal credential field safe.

    Args:
        value: A decoded JSON object key, without its value.

    Raises:
        SecretBoundaryError: The key names a credential field or contains credential-like content.
    """
    name = value.strip()
    if _SECRET_KEY_FIELD_PATTERN.search(name) or _SECRET_ENVIRONMENT_NAME_PATTERN.fullmatch(name):
        raise SecretBoundaryError("immutable artifacts cannot contain credential fields")
    assert_prose_secret_free(value)


def redact_secret_text(value: str) -> tuple[str, int]:
    """Replace secret-like values and credential environment names with a fixed placeholder.

    Args:
        value: Text that may contain generated credential-shaped substrings.

    Returns:
        The redacted text and the number of substrings replaced. The deterministic
        placeholder never trips the immutable-artifact secret boundary itself.
    """
    redacted = value
    total = 0
    for pattern in _SECRET_REDACTION_PATTERNS:
        redacted, count = pattern.subn(SECRET_REDACTION_PLACEHOLDER, redacted)
        total += count
    return redacted, total


def redact_secret_json(value: JsonValue) -> tuple[JsonValue, int]:
    """Recursively replace secret-like substrings in JSON-safe content.

    Args:
        value: JSON-safe content about to enter an immutable artifact.

    Returns:
        A structurally equivalent value whose string leaves are redacted with
        :func:`redact_secret_text`, and the total number of replaced substrings.
    """
    if isinstance(value, dict):
        redacted_object: JsonObject = {}
        object_total = 0
        for key, item in value.items():
            redacted_item, count = redact_secret_json(item)
            redacted_object[key] = redacted_item
            object_total += count
        return redacted_object, object_total
    if isinstance(value, list):
        redacted_items: list[JsonValue] = []
        list_total = 0
        for item in value:
            redacted_item, count = redact_secret_json(item)
            redacted_items.append(redacted_item)
            list_total += count
        return redacted_items, list_total
    if isinstance(value, str):
        return redact_secret_text(value)
    return value, 0


def _has_secret_value(value: str) -> bool:
    """Skip a regex scan only when its mandatory literal prefix is absent."""
    for prefix, pattern in _SECRET_VALUE_RULES:
        text = value.lower() if pattern.flags & _IGNORE_CASE_FLAG else value
        if prefix in text and pattern.search(value):
            return True
    return False


def _assert_json_value_secret_free(value: JsonValue, *, path: str) -> None:
    """Recursively apply the immutable-artifact secret boundary."""
    if isinstance(value, dict):
        for key, nested_value in value.items():
            normalized_key = key.lower().replace("-", "_")
            nested_path = f"{path}.{key}"
            if (
                normalized_key in _SECRET_FIELD_NAMES
                and nested_value != SECRET_REDACTION_PLACEHOLDER
            ):
                raise SecretBoundaryError(f"immutable artifacts cannot contain {nested_path}")
            if _tool_schema_field(value, key):
                _assert_recorded_schema(nested_value)
            else:
                _assert_json_value_secret_free(nested_value, path=nested_path)
        return
    if isinstance(value, list):
        for index, nested_value in enumerate(value):
            _assert_json_value_secret_free(nested_value, path=f"{path}[{index}]")
        return
    if isinstance(value, str):
        if _has_secret_value(value):
            raise SecretBoundaryError(
                f"immutable artifacts cannot contain a secret-like value at {path}"
            )


def strict_equal(actual: JsonValue, expected: JsonValue) -> bool:
    """Compare exact JSON types, preserving booleans and numeric representations."""
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            strict_equal(actual[k], expected[k]) for k in actual
        )
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            strict_equal(a, b) for a, b in zip(actual, expected, strict=True)
        )
    return actual == expected


def redact_recorded_json(value: JsonValue) -> tuple[JsonValue, int]:
    """Redact recorded evidence using the immutable artifact secret-boundary owners.

    Credential fields retain their names and use the exact redaction placeholder.
    Keys whose own text contains secret values become deterministic opaque field labels.
    JSON encoded inside string leaves receives the same recursive treatment, preserving
    the original string when unchanged. Recognized tokens use ``redact_secret_text``;
    remaining credential assignments redact the whole string rather than guessing the
    end of an unknown credential. This is explicit evidence redaction, not schema repair.
    Names and paths without credential evidence remain unchanged.

    Args:
        value: Recorded JSON, including diagnostics and embedded JSON tool arguments.

    Returns:
        Sanitized evidence and the count of replaced fields or text occurrences.

    Raises:
        SecretBoundaryError: Redaction would collide with an existing object key.
    """
    if isinstance(value, dict):
        result: JsonObject = {}
        count = 0
        for key, item in value.items():
            if _tool_schema_field(value, key):
                result[key], replaced = _redact_recorded_schema(item)
                count += replaced
                continue
            try:
                assert_key_secret_free(key)
            except SecretBoundaryError:
                label = (
                    "redacted-field-" + sha256_bytes(key.encode())[:16]
                    if _has_secret_value(key) or _has_credential_assignment(key)
                    else key
                )
                if label != key and (label in value or label in result):
                    raise SecretBoundaryError("recorded redaction field labels collide") from None
                result[label] = SECRET_REDACTION_PLACEHOLDER
                count += int(item != SECRET_REDACTION_PLACEHOLDER or label != key)
            else:
                result[key], replaced = redact_recorded_json(item)
                count += replaced
        return result, count
    if isinstance(value, list):
        items: list[JsonValue] = []
        count = 0
        for item in value:
            sanitized, replaced = redact_recorded_json(item)
            items.append(sanitized)
            count += replaced
        return items, count
    if not isinstance(value, str):
        return value, 0
    try:
        decoded: JsonValue = json.loads(value)
    except (ValueError, RecursionError):
        decoded = None
    if isinstance(decoded, dict | list):
        sanitized, count = redact_recorded_json(decoded)
        if count:
            return canonical_json_bytes(sanitized).decode(), count
    if _has_credential_assignment(value):
        return SECRET_REDACTION_PLACEHOLDER, 1
    sanitized, count = redact_secret_text(value)
    try:
        assert_prose_secret_free(sanitized)
    except SecretBoundaryError:
        return SECRET_REDACTION_PLACEHOLDER, count + 1
    return sanitized, count


_SCHEMA_MAPS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)
_SCHEMA_VALUES = frozenset(
    {
        "items",
        "additionalItems",
        "additionalProperties",
        "unevaluatedProperties",
        "unevaluatedItems",
        "contains",
        "propertyNames",
        "not",
        "if",
        "then",
        "else",
        "contentSchema",
    }
)
_SCHEMA_ARRAYS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_LITERALS = frozenset({"default", "const", "enum", "examples"})


def _has_credential_assignment(value: str) -> bool:
    """Recognize assignments before redaction can erase their credential field names."""
    return any(
        _SECRET_ASSIGNMENT_SUFFIX_PATTERN.match(value, match.end()) is not None
        for pattern in (_SECRET_REFERENCE_PATTERN, _SECRET_ENVIRONMENT_NAME_PATTERN)
        for match in pattern.finditer(value)
    )


def _tool_schema_field(value: JsonObject, key: str) -> bool:
    """Recognize schema slots only inside explicit canonical or function tool definitions.

    An arbitrary object containing ``properties`` or ``type`` is ordinary data. Only
    a named tool's declared input-schema slot receives schema-name handling; all other
    fields, including unknown extra fields, retain the ordinary artifact boundary.
    """
    if not isinstance(value.get("name"), str):
        return False
    if key == "input_schema":
        return set(value) <= {"name", "description", "input_schema", "type"}
    if key == "parameters":
        return set(value) <= {"name", "description", "parameters", "strict"}
    return False


def _credential_name(name: str) -> bool:
    """Classify schema parameter names with the existing credential-key boundary."""
    try:
        assert_key_secret_free(name)
    except SecretBoundaryError:
        return True
    return False


def _redact_recorded_schema(value: JsonValue, *, sensitive: bool = False) -> tuple[JsonValue, int]:
    """Preserve parameter names and schema structure while censoring credential literals."""
    if not isinstance(value, dict):
        return redact_recorded_json(value)
    result: JsonObject = {}
    count = 0
    for key, item in value.items():
        if sensitive and key in _SCHEMA_LITERALS:
            replacement: JsonValue = (
                [SECRET_REDACTION_PLACEHOLDER]
                if key in {"enum", "examples"}
                else SECRET_REDACTION_PLACEHOLDER
            )
            result[key] = replacement
            count += int(item != replacement)
        elif key in _SCHEMA_MAPS and isinstance(item, dict):
            declarations: JsonObject = {}
            for name, schema in item.items():
                if not isinstance(schema, dict | bool):
                    ordinary, replaced = redact_recorded_json({name: schema})
                    assert isinstance(ordinary, dict)
                    declarations.update(ordinary)
                    count += replaced
                    continue
                if _has_secret_value(name):
                    raise SecretBoundaryError("tool schema parameter names contain secret values")
                declarations[name], replaced = _redact_recorded_schema(
                    schema, sensitive=sensitive or (key == "properties" and _credential_name(name))
                )
                count += replaced
            result[key] = declarations
        elif key in _SCHEMA_VALUES:
            result[key], replaced = _redact_recorded_schema(item, sensitive=sensitive)
            count += replaced
        elif key in _SCHEMA_ARRAYS and isinstance(item, list):
            schemas: list[JsonValue] = []
            for schema in item:
                sanitized, replaced = _redact_recorded_schema(schema, sensitive=sensitive)
                schemas.append(sanitized)
                count += replaced
            result[key] = schemas
        elif _schema_label_collection(key, item):
            # These are declared parameter labels, not credential values or assignments.
            _assert_schema_labels(item)
            result[key] = item
        else:
            sanitized, replaced = redact_recorded_json({key: item})
            assert isinstance(sanitized, dict)
            result.update(sanitized)
            count += replaced
    return result, count


def _schema_label_collection(keyword: str, value: JsonValue) -> bool:
    """Recognize only correctly shaped collections of declared property labels.

    Args:
        keyword: Schema keyword whose value might contain property names.
        value: Recorded keyword value, potentially malformed ordinary data.

    Returns:
        Whether the value is a string array for required, or a mapping of string
        arrays for dependentRequired. Other shapes receive the ordinary boundary.
    """
    if keyword == "required":
        return isinstance(value, list) and all(isinstance(label, str) for label in value)
    if keyword == "dependentRequired" and isinstance(value, dict):
        return all(
            isinstance(labels, list) and all(isinstance(label, str) for label in labels)
            for labels in value.values()
        )
    return False


def _assert_schema_labels(value: JsonValue) -> None:
    """Check declared schema labels for known secret values without rejecting public field names."""
    if isinstance(value, dict):
        for name, item in value.items():
            if _has_secret_value(name):
                raise SecretBoundaryError("schema labels cannot contain secret values")
            _assert_schema_labels(item)
    elif isinstance(value, list):
        for item in value:
            _assert_schema_labels(item)
    elif isinstance(value, str) and _has_secret_value(value):
        raise SecretBoundaryError("schema labels cannot contain secret values")


def _assert_recorded_schema(value: JsonValue, *, sensitive: bool = False) -> None:
    """Verify the explicit tool-schema context, including credential-valued schema keywords."""
    if not isinstance(value, dict):
        _assert_json_value_secret_free(value, path="$.tool_schema")
        return
    for key, item in value.items():
        if sensitive and key in _SCHEMA_LITERALS:
            expected: JsonValue = (
                [SECRET_REDACTION_PLACEHOLDER]
                if key in {"enum", "examples"}
                else SECRET_REDACTION_PLACEHOLDER
            )
            if item != expected:
                raise SecretBoundaryError("credential schema literals require recorded redaction")
        elif key in _SCHEMA_MAPS and isinstance(item, dict):
            for name, schema in item.items():
                if not isinstance(schema, dict | bool):
                    _assert_json_value_secret_free({name: schema}, path="$.tool_schema")
                    continue
                _assert_schema_labels(name)
                _assert_recorded_schema(
                    schema, sensitive=sensitive or (key == "properties" and _credential_name(name))
                )
        elif key in _SCHEMA_VALUES:
            _assert_recorded_schema(item, sensitive=sensitive)
        elif key in _SCHEMA_ARRAYS and isinstance(item, list):
            for schema in item:
                _assert_recorded_schema(schema, sensitive=sensitive)
        elif _schema_label_collection(key, item):
            _assert_schema_labels(item)
        else:
            _assert_json_value_secret_free({key: item}, path="$.tool_schema")
