"""Freeze per-task assets and preserve weighted, private grading semantics."""

from dataclasses import replace

import pytest

from exp.build.sample.authoring.assets import _freeze
from exp.build.sample.authoring.context import Packet
from exp.build.sample.authoring.contracts import Receipt
from exp.build.sample.authoring.contracts_test import proposal
from exp.build.sample.authoring.evidence import collect
from exp.build.sample.authoring.evidence_test import action, source
from exp.build.sample.authoring.validation import validate
from exp.build.sample.contracts import ActorDefinition, SampleInput
from exp.build.sample.ordering_test import candidate
from exp.common.core.artifacts import JsonObject, sha256_json


def test_private_asset_selection_and_scoring() -> None:
    """Resolve only cited file contents, excluding unrelated private values and replies."""
    c = candidate(1)
    recording = source(
        (1, action(1, "read_file", {"path": "x"}, "private file")),
        (2, action(2, "read_file", {"path": "y"}, "unrelated value")),
    )
    inventory = collect(c, {c.request_id: recording}, {"read_file"})
    actor = ActorDefinition(messages=recording.item.messages, request="Inspect order 1", tools=())
    packet = Packet(c, actor, inventory, {}, 0, None, 31, 16)
    receipt = Receipt(
        key="a" * 64,
        request_id=c.request_id,
        operation="sample-test",
        decision=proposal("E1"),
        calls=1,
        charged_usd=0.001,
    )
    payloads: JsonObject = {}
    task = _freeze(packet, receipt, payloads, SampleInput())
    assert payloads == {sha256_json("private file"): "private file"}
    assert task.episode.max_actions > 31 and task.episode.max_turns > 16
    assert "private file" not in task.actor.model_dump_json()
    assert "unrelated orders" not in task.initialization.model_dump_json()
    rubric = task.grading.rubric
    scores = {"check-1": True, "check-2": False, "check-3": True}
    assert rubric.reward(scores) == pytest.approx(0.8)
    assert rubric.reward({**scores, "check-3": False}) == 0
    assert rubric.reward({**scores, "check-2": None}) is None
    assert task.ref != _freeze(replace(packet, turns=18), receipt, {}, SampleInput()).ref


def test_reconciliation_keeps_source_quantities_but_no_recorded_decision() -> None:
    """A linked object's historical measurements are distinct from a successful match."""
    c = candidate(1)
    recording = source(
        (1, action(1, "get_purchase_order", {"po_id": "PO-1"}, "quantity ordered: 4")),
        (
            2,
            action(
                2,
                "three_way_match",
                {"invoice_id": "bill"},
                '{"po_id":"PO-1","result":"matched","lines":[{"po_line":1,"received_qty":4,"status":"ok"}]}',
            ),
        ),
        (
            3,
            action(
                3, "reply_to_customer", {"message": "test"}, '{"customer_reply":"unrelated reply"}'
            ),
        ),
    )
    inventory = collect(
        c, {c.request_id: recording}, {"get_purchase_order", "three_way_match", "reply_to_customer"}
    )
    actor = ActorDefinition(messages=recording.item.messages, request="Inspect order 1", tools=())
    packet = Packet(c, actor, inventory, {}, 0, None, 3, 3)
    receipt = Receipt(
        key="b" * 64,
        request_id=c.request_id,
        operation="sample-test",
        decision=proposal("E1"),
        calls=1,
        charged_usd=0.001,
    )
    state = _freeze(packet, receipt, {}, SampleInput()).initialization.initial_state
    assert state["prior_measurements"] == {
        "W1": {"resources": {"po_id": "PO-1"}, "measurements": [{"po_line": 1, "received_qty": 4}]}
    }
    assert "matched" not in str(state) and "unrelated reply" not in str(state)
    assert state["witness_sources"] == {"W1": "o-2"}


def test_cited_participant_statement_remains_private_and_resolvable() -> None:
    """Retain the cited statement without copying unrelated historical dialogue."""
    c = candidate(1)
    recording = source(
        (1, action(1, "reply_to_customer", {}, '{"customer_reply":"North depot"}')),
        (2, action(2, "reply_to_customer", {}, '{"customer_reply":"Unrelated statement"}')),
    )
    inventory = collect(c, {c.request_id: recording}, {"reply_to_customer"})
    actor = ActorDefinition(messages=recording.item.messages, request="Inspect order 1", tools=())
    packet = Packet(c, actor, inventory, {"reads": {}}, 0, None, 2, 2)
    decision = proposal()
    assert decision.task
    binding = decision.task.bindings[0].model_copy(update={"sources": ("W1",)})
    decision = decision.model_copy(
        update={"task": decision.task.model_copy(update={"bindings": (binding,)})}
    )
    validate(decision, packet)
    receipt = Receipt(
        key="c" * 64,
        request_id=c.request_id,
        operation="sample-test",
        decision=decision,
        calls=1,
        charged_usd=0.001,
    )
    task = _freeze(packet, receipt, {}, SampleInput())
    assert task.initialization.initial_state["witness_statements"] == {"W1": "North depot"}
    assert "Unrelated statement" not in task.initialization.model_dump_json()
    assert "North depot" not in task.actor.model_dump_json()


def test_measurement_links_require_matching_identifier_fields_and_types() -> None:
    """An unrelated numeric option or a different identifier cannot bind a witness."""
    c = candidate(1)
    recording = source((1, action(1, "get_purchase_order", {"po_id": "4", "limit": 7}, "record")))
    inventory = collect(c, {c.request_id: recording}, {"get_purchase_order"})
    for i, ids in enumerate(({"po_id": 4}, {"other_id": "4"}, {"po_id": 7})):
        inventory.witnesses[f"W{i + 1}"] = {
            "resources": ids,
            "measurements": [{"received_qty": 5}],
            "observation": f"o-{i + 2}",
        }
    actor = ActorDefinition(messages=recording.item.messages, request="Inspect order 4", tools=())
    packet = Packet(c, actor, inventory, {}, 0, None, 1, 1)
    receipt = Receipt(
        key="d" * 64,
        request_id=c.request_id,
        operation="sample-test",
        decision=proposal("E1"),
        calls=1,
        charged_usd=0.001,
    )
    state = _freeze(packet, receipt, {}, SampleInput()).initialization.initial_state
    assert "prior_measurements" not in state and "witness_sources" not in state


def test_final_prompt_specifies_flat_results_and_top_level_reason() -> None:
    """Clarify that results maps check IDs directly to scalar verdicts and reason is top-level."""
    c = candidate(1)
    recording = source((1, action(1, "read_file", {"path": "x"}, "private file")))
    inventory = collect(c, {c.request_id: recording}, {"read_file"})
    actor = ActorDefinition(messages=recording.item.messages, request="Inspect order 1", tools=())
    packet = Packet(c, actor, inventory, {}, 0, None, 2, 2)
    receipt = Receipt(
        key="e" * 64,
        request_id=c.request_id,
        operation="sample-test",
        decision=proposal("E1"),
        calls=1,
        charged_usd=0.001,
    )
    prompt = _freeze(packet, receipt, {}, SampleInput()).grading.final_prompt
    assert "top-level results object" in prompt
    assert "never a nested object" in prompt
    assert "top-level reason" in prompt
