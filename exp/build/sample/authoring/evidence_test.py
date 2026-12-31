"""Verify that later effects cannot masquerade as initial observations."""

import json

from exp.build.ground.contracts import RecordedAction, RecordedInput
from exp.build.sample.authoring.evidence import RecordingInput, collect
from exp.build.sample.contracts import Recording
from exp.build.sample.ordering_test import candidate
from exp.common.core.artifacts import JsonObject


def action(i: int, name: str, args: JsonObject, result: str) -> RecordedAction:
    """Create an observed action, with no implied ordering among siblings."""
    return RecordedAction(
        action_id=f"a-{i}",
        observation_id=f"o-{i}",
        span_id=str(i),
        result_span_id=None,
        tool_call_id=None,
        name=name,
        arguments=args,
        result=result,
        failed=False,
    )


def source(*entries: tuple[int, RecordedAction]) -> RecordingInput:
    """Represent a single supported text input."""
    return RecordingInput(
        RecordedInput(
            input_id="item-1",
            messages=({"role": "user", "content": "Inspect order 1"},),
            tools=[],
            instructions=None,
            context={},
            redacted=False,
            truncated=False,
            missing=False,
            exact=True,
        ),
        entries,
    )


def test_censor_mutations_ambiguous_siblings_and_late_results() -> None:
    """Keep the first read, excluding later versions, new objects and mixed batches."""
    member = candidate(1)
    row = source(
        (1, action(1, "read_file", {"path": "existing"}, "original")),
        (2, action(2, "read_file", {"path": "file"}, "ambiguous")),
        (2, action(3, "write_file", {"path": "file"}, "written")),
        (3, action(4, "read_file", {"path": "file"}, "new contents")),
        (4, action(5, "create_job", {}, json.dumps({"job_id": "J7"}))),
        (5, action(6, "get_job", {"id": "J7"}, "completed")),
        (6, action(7, "check_identity_factor", {"id": "acct"}, "verified")),
        (7, action(8, "read_file", {"path": "other"}, "[REDACTED]")),
    )
    inv = collect(
        member,
        {member.request_id: row},
        {"read_file", "write_file", "get_job", "check_identity_factor"},
    )
    assert list(inv.payloads.values()) == ["original"]


def test_correlated_peer_reads_exclude_conflicts_and_wrong_world() -> None:
    """A peer must share an observation before it can contribute new contents."""
    a = candidate(1)
    b = Recording(
        request_id="other",
        conversation_id="elsewhere",
        environment=a.environment,
        trace_refs=("trace",),
    )
    a = a.model_copy(update={"other_recordings": (b,)})
    read = action(1, "read_file", {"path": "anchor"}, "same")
    first = source((1, read), (2, action(2, "read_file", {"path": "x"}, "first")))
    second = source(
        (1, read),
        (2, action(3, "read_file", {"path": "x"}, "other")),
        (3, action(4, "read_file", {"path": "y"}, "extra")),
    )
    data = {a.request_id: first, b.request_id: second}
    inv = collect(a, data, {"read_file"})
    assert inv.conflicts == {"E2"} and len(inv.assets["E1"].origins) == 1
    assert {inv.payloads[v.digest] for v in inv.assets.values()} == {"same"}
    compatible = source((1, read), (2, action(4, "read_file", {"path": "y"}, "extra")))
    merged = collect(a, {a.request_id: first, b.request_id: compatible}, {"read_file"})
    assert not merged.conflicts and len(merged.assets["E1"].origins) == 2
    assert {merged.payloads[v.digest] for v in merged.assets.values()} == {"same", "first", "extra"}
    different = b.model_copy(
        update={"environment": b.environment.model_copy(update={"revision": "a" * 64})}
    )
    only = collect(a.model_copy(update={"other_recordings": (different,)}), data, {"read_file"})
    assert list(only.payloads.values()) == ["same", "first"]


def test_query_measurements_drop_transient_execution_state() -> None:
    """Freeze rows and columns without past query IDs and counters."""
    a = candidate(1)
    body = json.dumps({"query_id": "q99", "columns": ["price"], "rows": [[5]], "budget_left": 16})
    row = source((1, action(1, "execute_sql", {"sql": "SELECT price FROM orders"}, body)))
    inv = collect(a, {a.request_id: row}, {"execute_sql"})
    assert inv.assets["E1"].measurement
    assert list(inv.payloads.values()) == [{"columns": ["price"], "rows": [[5]]}]


def test_sql_read_cannot_establish_initial_state_after_a_write() -> None:
    """Distinct SQL strings may target the same rows, even in one call batch."""
    member = candidate(1)
    for batch in [1, 2]:
        row = source(
            (1, action(1, "execute_sql", {"sql": "UPDATE orders SET amount=0 WHERE id=1"}, "done")),
            (
                batch,
                action(
                    2,
                    "execute_sql",
                    {"sql": "SELECT amount FROM orders WHERE id=1"},
                    '{"columns":["amount"],"rows":[[0]]}',
                ),
            ),
        )
        assert not collect(member, {member.request_id: row}, {"execute_sql"}).assets


def test_verification_quarantines_parallel_and_later_session_reads() -> None:
    """A later access grant cannot establish visibility at the initiating cutoff."""
    c = candidate(1)
    row = source(
        (1, action(1, "read_file", {"path": "public"}, "before")),
        (2, action(2, "read_file", {"path": "concurrent"}, "ambiguous")),
        (2, action(3, "check_identity_factor", {"id": "acct"}, "verified")),
        (3, action(4, "read_file", {"path": "private"}, "after")),
        (4, action(5, "reply_to_customer", {}, '{"customer_reply":"restricted"}')),
    )
    inventory = collect(
        c, {c.request_id: row}, {"read_file", "check_identity_factor", "reply_to_customer"}
    )
    assert list(inventory.payloads.values()) == ["before"] and not inventory.witnesses
    assert "read_file" in str(inventory.history) and "restricted" not in str(inventory.history)
