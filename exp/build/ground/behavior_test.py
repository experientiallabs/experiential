"""Regression checks for typed response evidence and causal links across decisions."""

from unittest.mock import Mock

from exp.build.analyze.contracts import RequestEvidence
from exp.build.ground.behavior import compile_behavior, decode, describe
from exp.build.ground.tools import Catalog, Operation
from exp.common.core.artifacts import JsonObject
from exp.runtime.simulation.driver import action_guide, argument_profile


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


def test_frequent_profile_after_many_unique_inputs_is_retained() -> None:
    """The first 128 unusual inputs cannot conceal a later recurring shape."""
    op = Operation("operation", "cap", ("read",), ("0" * 64,))
    catalog = Mock(spec=Catalog)
    catalog.lookup.return_value = op
    members: list[RequestEvidence] = []
    for i in range(134):
        args = {"regular": True} if i >= 128 else {f"key{i}": True}
        action = Mock(
            name="action",
            action_id=f"a-{i}",
            observation_id=f"obs-{i}",
            arguments=args,
            result={"ok": True} if i >= 128 else [],
            failed=False,
        )
        call = Mock(call_id=f"call-{i}", actions=(action,))
        members.append(Mock(request_id=f"r-{i}", leakage_group_id=f"g-{i}", calls=(call,)))
    (spec,), unbound = compile_behavior(members, catalog, (op,), set())
    assert unbound == 0
    assert spec.profiles[argument_profile({"regular": True})].count == 6
    assert len(spec.profiles) <= 24


def test_fallback_uses_total_outcomes_before_ranking_shapes() -> None:
    """Separate success forms can jointly outnumber one common failure."""
    guide: JsonObject = {
        "profiles": {},
        "observed_successes": 10,
        "observed_failures": 7,
        "responses": [
            {"count": n, "failed": fail, "error": None, "partial": False, "result": value}
            for n, fail, value in [(7, True, "error"), (6, False, "first"), (4, False, "second")]
        ],
    }
    hint = action_guide(guide, {})
    assert hint["typically_failed"] is False and hint["typical_result"] == "first"
    guide["observed_failures"] = 12
    assert action_guide(guide, {})["typically_failed"] is True
