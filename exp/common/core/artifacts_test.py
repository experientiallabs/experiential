"""Tests for canonical artifact provenance, stable IDs, and secret boundaries."""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime
from typing import cast

import pytest
from pydantic import ValidationError

from exp.common.core.artifacts import (
    SECRET_REDACTION_PLACEHOLDER,
    ArtifactEnvelope,
    ArtifactInput,
    FailureAttribution,
    FailureCode,
    JsonObject,
    JsonValue,
    SecretBoundaryError,
    SourceIdentity,
    StructuredFailure,
    assert_key_secret_free,
    assert_prose_secret_free,
    assert_secret_free,
    assert_text_secret_free,
    canonical_json_bytes,
    canonical_jsonl_bytes,
    envelope_matches_manifest,
    redact_recorded_json,
    redact_secret_json,
    redact_secret_text,
    sha256_bytes,
    sha256_json,
    sorted_unique_inputs,
    stable_id,
    validate_artifact_file_path,
)

_DIGEST_A = "a" * 64
_DIGEST_B = "b" * 64


@pytest.mark.parametrize("prefix", ["Bearer", "bearer", "BEARER", "bEaReR"])
def test_secret_scan_keeps_case_insensitive_matching_and_minimum_length(prefix: str) -> None:
    """Moving fixed regex flags out of the scan cannot change token admission."""
    assert_secret_free({"text": f"{prefix} " + "a" * 11})
    with pytest.raises(SecretBoundaryError):
        assert_secret_free({"text": f"{prefix} " + "a" * 12})


def test_deterministic_json_hash_and_stable_id_ignore_mapping_order() -> None:
    """Canonical JSON makes equivalent mappings hash and identify identically."""
    first = {"nested": {"b": 2, "a": 1}, "items": ["x", "y"]}
    second = {"items": ["x", "y"], "nested": {"a": 1, "b": 2}}

    assert canonical_json_bytes(first) == canonical_json_bytes(second)
    assert sha256_json(first) == sha256_json(second)
    assert stable_id("task-set", first) == stable_id("task-set", second)


def test_canonical_jsonl_frames_records_and_digests_exact_payload_bytes() -> None:
    """JSONL serialization newline-terminates records and hashes the framed payload."""
    records = ({"b": 2, "a": 1}, {"c": 3})

    payload = canonical_jsonl_bytes(records)
    expected = b"".join(canonical_json_bytes(record) + b"\n" for record in records)

    assert canonical_jsonl_bytes(()) == b""
    assert payload == expected
    assert sha256_bytes(payload) != sha256_bytes(payload[:-1])
    assert sha256_bytes(canonical_json_bytes(records[0])) == sha256_json(records[0])


def test_envelope_requires_timezone_and_sorted_unique_inputs() -> None:
    """Envelope provenance rejects ambiguous clocks and duplicate input identities."""
    with pytest.raises(ValidationError, match="timezone"):
        ArtifactEnvelope(
            schema_version=1,
            created_at=datetime(2026, 8, 11),
            code_revision="e7aad17",
        )

    with pytest.raises(ValidationError, match="sorted"):
        ArtifactEnvelope(
            schema_version=1,
            created_at=datetime(2026, 8, 11, tzinfo=UTC),
            code_revision="e7aad17",
            inputs=(
                ArtifactInput(artifact_id="trace-b", sha256=_DIGEST_B),
                ArtifactInput(artifact_id="trace-a", sha256=_DIGEST_A),
            ),
        )

    with pytest.raises(ValidationError, match="repeat"):
        ArtifactEnvelope(
            schema_version=1,
            created_at=datetime(2026, 8, 11, tzinfo=UTC),
            code_revision="e7aad17",
            inputs=(
                ArtifactInput(artifact_id="trace-a", sha256=_DIGEST_A),
                ArtifactInput(artifact_id="trace-a", sha256=_DIGEST_B),
            ),
        )


def test_sorted_unique_inputs_dedupes_sorts_and_raises_the_domain_error() -> None:
    """The canonical input normalizer dedupes exact repeats and rejects digest drift."""
    first = ArtifactInput(artifact_id="trace-a", sha256=_DIGEST_A)
    second = ArtifactInput(artifact_id="trace-b", sha256=_DIGEST_B)

    assert sorted_unique_inputs(second, first, second) == (first, second)
    assert sorted_unique_inputs() == ()

    conflicting = ArtifactInput(artifact_id="trace-a", sha256=_DIGEST_B)
    with pytest.raises(KeyError, match="conflicting manifest digests"):
        sorted_unique_inputs(first, conflicting, error_type=KeyError)


def test_envelope_matches_manifest_compares_the_five_shared_provenance_fields() -> None:
    """The shared predicate accepts identical provenance and rejects any field drift."""
    envelope = ArtifactEnvelope(
        schema_version=1,
        created_at=datetime(2026, 8, 11, tzinfo=UTC),
        code_revision="e7aad17",
        inputs=(ArtifactInput(artifact_id="trace-a", sha256=_DIGEST_A),),
        source=SourceIdentity(kind="file", source_id="traces.jsonl", sha256=_DIGEST_A),
    )
    manifest = envelope.model_copy()

    assert envelope_matches_manifest(envelope, manifest)
    assert not envelope_matches_manifest(
        envelope, manifest.model_copy(update={"code_revision": "f00dcafe"})
    )
    assert not envelope_matches_manifest(
        envelope,
        manifest.model_copy(update={"created_at": datetime(2026, 8, 12, tzinfo=UTC)}),
    )


def test_envelope_matches_manifest_covers_every_base_envelope_field() -> None:
    """Growing `ArtifactEnvelope` must grow the predicate, or replay verification silently thins.

    `envelope_matches_manifest` hand-enumerates the shared provenance fields, so a new base field
    would be persisted and mirrored into manifests yet never compared. This pin turns that silent
    gap into a failing test naming the function to extend.
    """
    assert set(ArtifactEnvelope.model_fields) == {
        "schema_version",
        "created_at",
        "inputs",
        "code_revision",
        "source",
    }, "ArtifactEnvelope grew a field: add it to envelope_matches_manifest and this pin"


def test_source_identity_and_secret_boundary_round_trip() -> None:
    """Source provenance serializes, while credential values and reference fields do not."""
    envelope = ArtifactEnvelope(
        schema_version=1,
        created_at=datetime(2026, 8, 11, tzinfo=UTC),
        code_revision="e7aad17",
        source=SourceIdentity(kind="file", source_id="traces.jsonl", sha256=_DIGEST_A),
    )

    restored = ArtifactEnvelope.model_validate_json(envelope.model_dump_json())

    assert restored == envelope
    with pytest.raises(SecretBoundaryError, match="api_key_env"):
        assert_secret_free({"api_key_env": "OPENAI_API_KEY"})
    with pytest.raises(SecretBoundaryError, match="secret-like"):
        assert_secret_free({"note": "sk-abcdefghijklmnopqrstuvwxyz123456"})
    with pytest.raises(SecretBoundaryError, match="credential_ref"):
        assert_secret_free({"credential_ref": "OPENAI_API_KEY"})


@pytest.mark.parametrize(
    "content",
    [
        "OPENAI_API_KEY",
        "client = Boltz(api_key=os.environ['BOLTZ_API_KEY'])",
        "Set BRAINTRUST_API_KEY to authenticate requests.",
    ],
)
def test_structured_evidence_preserves_public_credential_variable_names(content: str) -> None:
    """Documentation names are safe text, while actual token values remain rejected."""
    assert_secret_free({"messages": [{"role": "tool", "content": content}]})
    with pytest.raises(SecretBoundaryError, match="secret-like"):
        assert_secret_free({"content": content + " = sk-abcdefghijklmnopqrstuvwxyz123456"})


@pytest.mark.parametrize(
    "content",
    [
        "The company sells password management and authorization software.",
        "Set OPENAI_API_KEY in the environment. Do not share the secret.",
        "Password management: resets and vaults.",
    ],
)
def test_prose_allows_credential_mentions(content: str) -> None:
    """Credential vocabulary is ordinary prose when it does not assign a value."""
    assert_prose_secret_free(content)


@pytest.mark.parametrize(
    "content",
    [
        "export OPENAI_API_KEY=arbitrary-value",
        '"CUSTOM_AUTH_TOKEN": "arbitrary-value"',
        "password = arbitrary-value",
        "api key: arbitrary-value",
        "The password is arbitrary-value",
        "The API key was arbitrary-value",
        "Use sk-abcdefghijklmnopqrstuvwxyz123456 to connect.",
    ],
)
def test_prose_rejects_credential_assignments_and_values(content: str) -> None:
    """Unrecognized credential values and known token prefixes remain prohibited."""
    with pytest.raises(SecretBoundaryError):
        assert_prose_secret_free(content)


@pytest.mark.parametrize(
    "key", ["password-policy", "authorization status", "security.password-policy"]
)
def test_descriptive_keys_are_not_credential_fields(key: str) -> None:
    """A schema can describe credentials without storing a credential field."""
    assert_key_secret_free(key)


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        " api_key ",
        "credential-ref",
        "OPENAI_API_KEY",
        "OPENAI_API_KEY=arbitrary-value",
        "openai_api_key",
        "provider.auth_token",
        "provider/password",
        "sk-abcdefghijklmnopqrstuvwxyz123456",
    ],
)
def test_exact_credential_keys_and_secret_values_are_rejected(key: str) -> None:
    """Precise field validation still rejects decoded credential and environment names."""
    with pytest.raises(SecretBoundaryError):
        assert_key_secret_free(key)


def test_artifact_file_paths_reject_nonportable_components() -> None:
    """Portable artifact paths cannot escape or change meaning on Windows."""
    assert validate_artifact_file_path("nested/data.json").as_posix() == "nested/data.json"
    for path in ("../outside.json", "nested\\outside.json", "C:/outside.json"):
        with pytest.raises(ValueError, match="relative POSIX"):
            validate_artifact_file_path(path)


@pytest.mark.parametrize(
    "secret",
    [
        "sk-abcdefghijklmnopqrstuvwxyz123456",
        "AKIAABCDEFGHIJKLMNOP",
        "xoxb-1234567890-abcdefghij",
        "Bearer abcdefghijklmnop",
        "OPENAI_API_KEY",
    ],
)
def test_redact_secret_text_replaces_every_secret_pattern(secret: str) -> None:
    """Each secret-like value pattern and credential environment name is replaced once.

    Args:
        secret: One representative match for a rejected secret pattern.
    """
    redacted, count = redact_secret_text(f"model output includes {secret} inline")

    assert count == 1
    assert secret not in redacted
    assert redacted == f"model output includes {SECRET_REDACTION_PLACEHOLDER} inline"
    assert_secret_free({"content": redacted})


def test_redaction_placeholder_passes_every_secret_boundary() -> None:
    """The fixed placeholder itself never trips the immutable-artifact secret boundary."""
    assert_secret_free({"content": SECRET_REDACTION_PLACEHOLDER})
    assert_text_secret_free(SECRET_REDACTION_PLACEHOLDER)
    assert redact_secret_text(SECRET_REDACTION_PLACEHOLDER) == (SECRET_REDACTION_PLACEHOLDER, 0)


@pytest.mark.parametrize(
    "secret",
    [
        "sk-abcdefghijklmnopqrstuvwxyz123456",
        "AKIAABCDEFGHIJKLMNOP",
        "xoxb-abcdefghijklmnop",
        "bEaReR\t\nabcdefghijklmnop",
    ],
)
def test_large_captured_documents_still_reject_secrets(secret: str) -> None:
    """Literal prefilters preserve every detector after long Unicode source text."""
    prose = "Research evidence café 東京. " * 10_000
    assert_secret_free({"content": prose + "sk-short AKIAshort xoxb-short Bearer short"})
    for check in (assert_secret_free, assert_text_secret_free):
        with pytest.raises(SecretBoundaryError, match="secret-like"):
            check(prose + secret)
    redacted, count = redact_secret_text(prose + secret)
    assert count == 1
    assert redacted == prose + SECRET_REDACTION_PLACEHOLDER
    assert_secret_free({"content": redacted})


def test_redact_secret_json_counts_nested_replacements() -> None:
    """Nested JSON content is redacted structurally with an aggregate replacement count."""
    payload = {
        "response": {
            "output": [
                {"content": "export OPENAI_API_KEY=sk-abcdefghijklmnopqrstuvwxyz123456"},
                {"content": "no secrets here"},
            ]
        },
        "steps": 3,
    }

    redacted, count = redact_secret_json(payload)

    assert count == 2
    assert redacted == {
        "response": {
            "output": [
                {
                    "content": "export "
                    f"{SECRET_REDACTION_PLACEHOLDER}={SECRET_REDACTION_PLACEHOLDER}"
                },
                {"content": "no secrets here"},
            ]
        },
        "steps": 3,
    }
    assert_secret_free(redacted)


def test_structured_failures_preserve_runtime_attribution() -> None:
    """A failure distinguishes model and environment lifecycle ownership."""
    failure = StructuredFailure(
        code=FailureCode.INTERNAL,
        message="environment cleanup failed",
        attribution=FailureAttribution.CLEANUP,
    )

    assert StructuredFailure.model_validate_json(failure.model_dump_json()) == failure


def test_recorded_redaction_covers_fields_embedded_json_and_diagnostics() -> None:
    """Canonical publication redacts nested credentials without retaining values in metadata."""
    original = {
        "arguments": '{"password":"private-value","order":42}',
        "nested": {"Authorization": "Bearer short", "path": "/home/user/report"},
        "diagnostic": "invalid record password=another-private-value",
        "ordinary": "Use the same path twice",
    }
    redacted, count = redact_recorded_json(original)
    assert count == 3
    assert_secret_free(redacted)
    payload = canonical_json_bytes(redacted).decode()
    assert "private-value" not in payload
    assert "/home/user/report" in payload
    assert "password" in payload and "Authorization" in payload
    assert "Use the same path twice" in payload


def test_recorded_redaction_rejects_field_label_collision() -> None:
    """Redaction cannot silently overwrite unrelated user data using an opaque replacement key."""
    secret_key = "sk-" + "k" * 25
    label = "redacted-field-" + sha256_bytes(secret_key.encode())[:16]
    with pytest.raises(SecretBoundaryError, match="collide"):
        redact_recorded_json({secret_key: "sensitive", label: "preserve this"})


@pytest.mark.parametrize(
    "assignment",
    [
        "EXPLABS_API_KEY=synthetic-unrecognized-value",
        "password is synthetic-unrecognized-value",
        'prefix OPENAI_API_KEY: "synthetic-unrecognized-value" suffix',
    ],
)
def test_recorded_assignments_are_recognized_before_name_redaction(assignment: str) -> None:
    """Erasing a credential-variable name must never hide the value from assignment detection."""
    redacted, count = redact_recorded_json(assignment)
    assert redacted == "[REDACTED]" and count == 1


def test_declared_tool_schema_keeps_names_and_redacts_credential_literals() -> None:
    """Only explicit tool schema slots preserve parameter labels, including required references."""
    schema = {
        "name": "lookup",
        "description": "Look up a record",
        "input_schema": {
            "type": "object",
            "properties": {
                "api_key": {
                    "type": "string",
                    "default": "hidden-default",
                    "const": "hidden-const",
                    "enum": ["hidden-enum"],
                    "examples": ["hidden-example"],
                },
                "path": {"type": "string"},
            },
            "required": ["api_key", "path"],
            "additionalProperties": False,
        },
    }
    with pytest.raises(SecretBoundaryError, match="schema literals"):
        assert_secret_free(schema)
    redacted, count = redact_recorded_json(schema)
    assert count == 4
    assert_secret_free(redacted)
    assert isinstance(redacted, dict)
    assert isinstance(redacted["input_schema"], dict)
    assert redacted["input_schema"]["required"] == ["api_key", "path"]
    assert "hidden-" not in canonical_json_bytes(redacted).decode()
    assert "api_key" in canonical_json_bytes(redacted).decode()


@pytest.mark.parametrize(
    "value",
    [
        {"type": "object", "properties": {"api_key": {"type": "string"}}},
        {"name": "ordinary", "input_schema": {"api_key": "real-value"}},
        {"name": "ordinary", "input_schema": {"type": "object", "api_key": "real-value"}},
    ],
)
def test_schema_looking_data_cannot_bypass_credential_field_guard(value: JsonObject) -> None:
    """Schema-name handling never permits ordinary credential fields or unselected schema roots."""
    with pytest.raises(SecretBoundaryError):
        assert_secret_free(value)


@pytest.mark.parametrize("value", ["real-value", "OPENAI_API_KEY", {"value": "[REDACTED]"}])
def test_secret_fields_only_allow_the_exact_recorded_redaction_marker(value: JsonValue) -> None:
    """Redacted fields preserve names while actual credentials/config references fail closed."""
    assert_secret_free({"api_key": "[REDACTED]"})
    with pytest.raises(SecretBoundaryError, match="api_key"):
        assert_secret_free({"api_key": value})


@pytest.mark.parametrize(
    "keyword", ["properties", "patternProperties", "$defs", "definitions", "dependentSchemas"]
)
@pytest.mark.parametrize(
    "declaration",
    ["synthetic-unrecognized-value", ["synthetic-unrecognized-value"], 42, 1.25, None],
)
def test_malformed_credential_schema_declarations_use_the_ordinary_boundary(
    keyword: str, declaration: JsonValue
) -> None:
    """Malformed schema declarations cannot turn credential field values into harmless labels."""
    value: JsonObject = {"name": "metadata", "input_schema": {keyword: {"password": declaration}}}
    with pytest.raises(SecretBoundaryError):
        assert_secret_free(value)
    redacted, count = redact_recorded_json(value)
    assert count == 1
    assert redacted == {"name": "metadata", "input_schema": {keyword: {"password": "[REDACTED]"}}}
    assert_secret_free(redacted)


@pytest.mark.parametrize("declaration", [True, False, {}, {"type": "string"}])
def test_valid_credential_property_schema_shapes_retain_their_declarations(
    declaration: JsonValue,
) -> None:
    """Boolean and object property schemas remain valid declared parameter information."""
    value: JsonObject = {
        "name": "lookup",
        "input_schema": {
            "properties": {"password": declaration},
            "required": ["password"],
            "dependentRequired": {"password": ["username"]},
        },
    }
    assert_secret_free(value)
    assert redact_recorded_json(value) == (value, 0)


@pytest.mark.parametrize("keyword", ["required", "dependentRequired"])
def test_malformed_schema_label_collections_use_the_ordinary_boundary(keyword: str) -> None:
    """Malformed label collections cannot hide credential field values in ordinary metadata."""
    value: JsonObject = {
        "name": "metadata",
        "input_schema": {
            keyword: {
                "password": "synthetic-unrecognized-value",
            }
        },
    }
    with pytest.raises(SecretBoundaryError):
        assert_secret_free(value)
    redacted, count = redact_recorded_json(value)
    assert count == 1
    assert redacted == {"name": "metadata", "input_schema": {keyword: {"password": "[REDACTED]"}}}
    assert_secret_free(redacted)


def _reference_json_bytes(value: object) -> bytes:
    """The encoder canonical_json_bytes promised before its fast path, verbatim."""
    return json.dumps(
        value, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")


def test_canonical_json_is_byte_identical_to_the_reference_for_every_code_point() -> None:
    """Every non-surrogate code point (controls, '/', U+2028, astral, emoji) renders identically."""
    code_points = [*range(0xD800), *range(0xE000, 0x110000)]
    for start in range(0, len(code_points), 4096):
        text = "".join(chr(point) for point in code_points[start : start + 4096])
        value = {"text": text, "single": [chr(point) for point in code_points[start : start + 64]]}
        assert canonical_json_bytes(value) == _reference_json_bytes(value)


def test_canonical_json_orders_keys_by_code_point_like_the_reference() -> None:
    """Astral keys sort after high-BMP keys (code-point order, never UTF-16 order)."""
    rng = random.Random(7)
    for _ in range(2_000):
        value = {
            "".join(
                chr(
                    rng.choice(
                        [
                            rng.randint(0, 0x7F),
                            rng.randint(0x80, 0xD7FF),
                            rng.randint(0xE000, 0xFFFF),
                            rng.randint(0x10000, 0x10FFFF),
                        ]
                    )
                )
                for _ in range(rng.randint(0, 4))
            ): rng.randint(-3, 3)
            for _ in range(rng.randint(0, 6))
        }
        assert canonical_json_bytes(value) == _reference_json_bytes(value)


@pytest.mark.parametrize(
    "number",
    [
        0.0,
        -0.0,
        0.1,
        0.7,
        1.5,
        1e15,
        1e16,
        1e22,
        1e-4,
        1e-5,
        1e-7,
        5e-324,
        1.7976931348623157e308,
        2**63 - 1,
        2**63,
        2**64 - 1,
        -(2**63),
        True,
        False,
        None,
    ],
)
def test_canonical_json_renders_numbers_exactly_like_the_reference(number: JsonValue) -> None:
    """Exponent floats and 64-bit edges render exactly like the reference."""
    value: JsonValue = {"n": number, "list": [number, {"x": number}]}
    assert canonical_json_bytes(value) == _reference_json_bytes(value)


def test_canonical_json_random_floats_match_the_reference() -> None:
    """Shortest-repr floats across magnitudes render identically."""
    rng = random.Random(11)
    values = [
        rng.random() * 10 ** rng.randint(-30, 30) * rng.choice([-1, 1]) for _ in range(20_000)
    ]
    assert canonical_json_bytes({"v": values}) == _reference_json_bytes({"v": values})


@pytest.mark.parametrize(
    "value",
    [
        {"n": 2**64},
        {"n": -(2**63) - 1},
        {1: "int key"},
        {"t": (1, "a", (2.5, None))},
    ],
)
def test_big_integers_int_keys_and_tuples_render_like_the_reference(value: object) -> None:
    """Big integers, non-string keys and tuples render exactly like the reference."""
    # Deliberately outside JsonValue (int keys, tuples): the boundary must still match.
    assert canonical_json_bytes(cast("JsonValue", value)) == _reference_json_bytes(value)


@pytest.mark.parametrize("value", [{"x": float("nan")}, {"x": float("inf")}, {"s": "a\ud800"}])
def test_values_the_reference_refuses_are_still_refused(value: object) -> None:
    """Non-finite floats and lone surrogates fail exactly as before instead of becoming null."""
    with pytest.raises((ValueError, UnicodeEncodeError)):
        canonical_json_bytes(cast("JsonValue", value))
    with pytest.raises((ValueError, UnicodeEncodeError)):
        _reference_json_bytes(value)


def test_a_self_referencing_container_still_raises_the_reference_error() -> None:
    """A cycle is refused, never a hang."""
    looped: list[object] = [1]
    looped.append(looped)
    with pytest.raises(ValueError, match="Circular reference detected"):
        canonical_json_bytes(cast("JsonValue", {"x": looped}))


def test_a_shared_sub_object_renders_like_the_reference() -> None:
    """A container reached twice without a cycle is still rendered (by the reference)."""
    shared: JsonValue = {"b": [1, 2]}
    value: JsonValue = {"one": shared, "two": shared}
    assert canonical_json_bytes(value) == _reference_json_bytes(value)
