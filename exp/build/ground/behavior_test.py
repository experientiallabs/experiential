"""Regression checks for typed response evidence and causal links across decisions."""

from exp.build.ground.behavior import decode, describe


def test_structure_does_not_copy_recorded_values() -> None:
    """Keep JSON shapes, short failure categories, and explicit inspection limits."""
    shape = describe(decode('{"rows":[{"job_id":"private-value","ok":true}]}'), False)
    assert shape.fields == (
        "rows:array",
        "rows[]:object",
        "rows[].job_id:string",
        "rows[].ok:boolean",
    )
    assert "private-value" not in shape.model_dump_json()
    assert describe(None, False).kind == "null"
    assert describe("Timeout: try again", True).error == "timeout"
    assert describe("Error: forbidden", True).error == "access_denied"
    assert describe("plain text", False).kind == "string"
    big = describe({f"key{i}": i for i in range(300)}, False)
    assert big.truncated and len(big.fields) <= 28


def test_credential_fields_and_dynamic_keys_are_omitted() -> None:
    """Summarize blocked fields as truncation without exposing keys or values."""
    assert describe(
        {"api_key": "redacted", "record_37292222": "redacted", "safe": 3}, False
    ).fields == ("safe:number",)
    assert describe({"api_key": "redacted"}, False).truncated
