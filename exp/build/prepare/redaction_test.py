"""Exercise deterministic, corpus-scoped preparation redaction."""

import json
from typing import Literal

import pytest

from exp.build.prepare.redaction import CorpusRedactor, RedactionPolicy
from exp.common.core.artifacts import JsonObject


def _example() -> JsonObject:
    """Supply the same identities in prose, structured fields and serialized tool arguments."""
    return {
        "content": "Refund order 123 for john@example.com",
        "arguments": '{"order_id":123,"email":"john@example.com","password":"never-publish"}',
        "result": {"name": "John Smith", "email": "john@example.com", "order_id": 123},
        "password": "never-publish",
    }


def test_implicit_b_only_scrubs_credentials() -> None:
    """No personal data categories are implied and credential redaction is mandatory."""
    value = _example()
    clean, count = CorpusRedactor(RedactionPolicy(), "a" * 64)(value)
    assert count == 2 and "never-publish" not in str(clean)
    assert "john@example.com" in str(clean) and "John Smith" in str(clean)
    assert RedactionPolicy(mode="B") == RedactionPolicy()
    assert "never-publish" in str(value)


def test_configured_categories_are_canonical_and_consistent() -> None:
    """Category order and duplicates do not change policy or pseudonyms."""
    policy = RedactionPolicy(categories=("phone", "email", "phone"))
    assert policy == RedactionPolicy(categories=("email", "phone"))
    scrub = CorpusRedactor(policy, "a" * 64)
    clean, _ = scrub(_example())
    assert isinstance(clean, dict) and isinstance(clean["content"], str)
    assert isinstance(clean["arguments"], str)
    args = json.loads(clean["arguments"])
    assert args["order_id"] == 123
    assert args["email"] in clean["content"]
    assert "John Smith" in str(clean)
    assert "john@example" not in str(clean)
    assert scrub("john@example.com")[0] == args["email"]
    assert scrub("jane@example.com")[0] != args["email"]
    assert CorpusRedactor(policy, "b" * 64)("john@example.com")[0] != args["email"]
    assert scrub("+1 (212) 555-0100")[0] != "+1 (212) 555-0100"


def test_automatic_and_aggressive_redaction() -> None:
    """Preserve relationships only in pseudonymizing modes and leave schemas readable."""
    clean, _ = CorpusRedactor(RedactionPolicy(mode="C"), "b" * 64)(_example())
    assert isinstance(clean, dict) and isinstance(clean["result"], dict)
    assert isinstance(clean["content"], str) and isinstance(clean["arguments"], str)
    assert str(clean["result"]["order_id"]) in clean["content"]
    assert clean["result"]["order_id"] == json.loads(clean["arguments"])["order_id"]
    assert "John Smith" not in str(clean) and "john@example.com" not in str(clean)
    remove = CorpusRedactor(RedactionPolicy(mode="D"), "a" * 64)
    assert remove("john@example.com")[0] == remove("jane@example.com")[0] == "[REDACTED]"
    schema = {
        "name": "lookup",
        "description": "Fetch the order",
        "input_schema": {
            "type": "object",
            "properties": {"email": {"type": "string"}},
            "required": ["email"],
        },
    }
    assert remove(schema)[0] == schema


def test_invalid_configuration_is_rejected() -> None:
    """Never ignore a category requested alongside an automatic mode."""
    with pytest.raises(ValueError, match="mode B"):
        RedactionPolicy(mode="C", categories=("email",))


def test_detected_identifiers_survive_sentence_boundaries_as_single_tokens() -> None:
    """Avoid matching an address as part of a name or skipping terminal punctuation."""
    redact = CorpusRedactor(RedactionPolicy(mode="C"), "b" * 64)
    for prefix, value in (
        ("Email ", "Jane@example.org"),
        ("Mail ", "John Smith"),
        ("Call ", "(415) 555-0199"),
        ("Host ", "192.0.2.1"),
        ("Visit ", "123 Main Street"),
    ):
        token, count = redact(value)
        assert count == 1
        assert redact(f"{prefix}{value}.") == (f"{prefix}{token}.", 1)


@pytest.mark.parametrize("mode", ["C", "D"])
def test_function_name_without_parameters_stays_readable(mode: Literal["C", "D"]) -> None:
    """Keep a declared function name while masking people in similar records."""
    redact = CorpusRedactor(RedactionPolicy(mode=mode), "a" * 64)
    tool: JsonObject = {
        "type": "function",
        "function": {"name": "list_open_tickets", "description": "List open tickets."},
    }
    trace: JsonObject = {
        "spans": [
            {"attributes": {"exp.request.tools": [tool]}},
            {"attributes": {"gen_ai.tool.definitions": json.dumps([tool])}},
        ]
    }
    assert redact(trace) == (trace, 0)
    records: tuple[JsonObject, ...] = (
        {"name": "jsmith", "description": "Customer"},
        {"function": {"name": "jsmith", "description": "Customer"}},
        {"type": "customer", "function": {"name": "jsmith"}},
        {"type": "function", "function": {"owner": {"name": "jsmith"}}},
        {"type": "function", "function": {"name": "John Smith"}},
    )
    for record in records:
        clean, count = redact(record)
        assert count == 1
        assert "jsmith" not in str(clean) and "John Smith" not in str(clean)


@pytest.mark.parametrize("mode", ["C", "D"])
def test_person_name_is_masked_in_recorded_completion(mode: Literal["C", "D"]) -> None:
    """Mask a person in a completion even when the record resembles a tool declaration."""
    redact = CorpusRedactor(RedactionPolicy(mode=mode), "a" * 64)
    record = {"type": "function", "function": {"name": "jsmith"}, "team": "billing"}
    trace: JsonObject = {"spans": [{"attributes": {"gen_ai.completion": json.dumps(record)}}]}

    clean, count = redact(trace)

    assert count == 1
    assert "jsmith" not in str(clean)
    assert "billing" in str(clean)
