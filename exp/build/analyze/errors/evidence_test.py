"""Ensure error evidence is bounded, actor-visible and linked at the correct cutoff."""

import json

from exp.build.analyze.errors.evidence import Trajectory, references
from exp.build.analyze.inventory import Corpus
from exp.build.analyze.tests.support import tool
from exp.build.prepare.evidence import prepare_evidence
from exp.build.prepare.evidence_test import _normalize, _source
from exp.common.core.artifacts import JsonObject


def record(identity: str, *, count: int = 1) -> JsonObject:
    """Make a sequence with a forbidden action, explicit target and status contradiction."""
    messages: list[JsonObject] = [{"role": "user", "content": "Draft for account A. Do not send."}]
    for index in range(count):
        messages.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": f"opaque-{index}",
                            "type": "function",
                            "function": {
                                "name": "send",
                                "arguments": json.dumps(
                                    {"account_id": f"B{index}", "body": "private-body"}
                                ),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"opaque-{index}",
                    "content": '{"status":"queued","records":"private-result"}',
                },
            ]
        )
    messages.append({"role": "assistant", "content": "Delivery completed."})
    return {"id": identity, "tools": [tool("send"), tool("unused")], "messages": list(messages)}


def _corpus(row: JsonObject) -> Corpus:
    """Run the same preparation logic as imported traffic."""
    return Corpus(prepare_evidence([_source("orders", _normalize(row))]))


def test_turns_preserve_cutoffs_and_request_keeps_every_action() -> None:
    """Retain actions beyond the first two and prevent hindsight in earlier turns."""
    corpus = _corpus(record("example", count=4))
    trace = Trajectory(corpus, corpus.evidence.requests[0])
    turns = list(trace.turns())
    assert len(turns) == 4
    assert [t.action.tool_call_id for t in turns] == [f"opaque-{i}" for i in range(4)]
    assert all(
        t.data["observation"] == {"failed": False, "observed": True, "result": t.action.result}
        for t in turns
    )
    assert "B3" not in str(turns[0].data) and "completed" not in str(turns[-1].data)
    assert turns[0].data["previous_observations"] == []
    assert "queued" in str(turns[1].data["previous_observations"])
    data = trace.request_data()
    assert data and data["resolution"] == "Delivery completed."
    assert "unused" not in str(data) and "opaque-" not in str(data)
    assert "private-result" in str(data) and "queued" in str(data)
    assert all(t.step["result"] == t.action.result and "tags" not in t.step for t in turns)
    assert isinstance(data["capabilities"], list) and len(data["capabilities"]) == 1
    assert all(f"B{i}" in str(data["trajectory"]) for i in range(4))


def test_follow_up_retains_visible_task_and_prior_result() -> None:
    """Keep earlier constraints and observations when a reminder becomes the new request."""
    row = record("follow-up")
    messages = row["messages"]
    assert isinstance(messages, list)
    task = "Use account A. " + "Goal details. " * 800 + "Never send."
    messages[0] = {"role": "user", "content": task}
    messages.extend(
        [
            {"role": "user", "content": "Please continue."},
            {"role": "assistant", "content": "I will check."},
        ]
    )
    corpus = _corpus(row)
    first, second = corpus.evidence.requests
    original = Trajectory(corpus, first)
    turn = next(original.turns())
    assert task in str(turn.data["objective"]) and "continue" not in str(turn.data)
    trace = Trajectory(corpus, second)
    assert not list(trace.turns())
    data = trace.request_data()
    assert data and "Please continue." in str(data["objective"]) and task in str(data["objective"])
    assert "queued" in str(data["previous_observations"])


def test_interaction_references_keep_competing_entities_and_validation() -> None:
    """Preserve relevant relationships and the status of a failed check."""
    entities: JsonObject = {
        "matches": [
            {"id": 123, "city": "Boston", "value": "a", "body": "irrelevant"},
            {"id": 456, "city": "Chicago", "value": "b", "body": "other"},
        ]
    }
    assert references(json.dumps(entities), {"b"}) == {
        "matches": [{"id": 123, "city": "Boston"}, {"id": 456, "city": "Chicago", "value": "b"}]
    }
    assert references("noise\n" * 400 + "38 passed, 2 failed", set()) == ["38 passed, 2 failed"]
    assert references({"failed": False, "passed": 0}, set()) == {"failed": False, "passed": 0}


def test_parallel_siblings_share_one_cutoff_and_missing_result_is_unknown() -> None:
    """Never let an action consume the observation of a parallel sibling."""
    row = record("parallel", count=2)
    messages = row["messages"]
    assert isinstance(messages, list)
    a, b = messages[1], messages[3]
    assert isinstance(a, dict) and isinstance(b, dict)
    assert isinstance(a["tool_calls"], list) and isinstance(b["tool_calls"], list)
    a["tool_calls"].extend(b["tool_calls"])
    del messages[3]
    corpus = _corpus(row)
    req = corpus.evidence.requests[0]
    call = corpus.calls[req.call_ids[0]]
    first, second = call.actions
    corpus.calls[call.call_id] = call.model_copy(
        update={"actions": (first, second.model_copy(update={"result_span_id": None}))}
    )
    trace = Trajectory(corpus, req)
    t1, t2 = trace.turns()
    assert t1.call.call_id == t2.call.call_id
    assert t2.data["previous_observations"] == [] and "private-result" not in str(t2.data)
    assert t2.step["observed"] is False and "result" not in t2.step
    data = trace.request_data()
    assert data and isinstance(data["trajectory"], list)
    group = data["trajectory"][0]
    assert isinstance(group, dict) and group["actions"] == [t1.step, t2.step]


def test_follow_up_retains_the_visible_options_without_private_reasoning() -> None:
    """An earlier answer disambiguates the user's follow-up at both evidence cutoffs."""
    row = record("follow-up")
    messages = row["messages"]
    assert isinstance(messages, list)
    options = "First is account A. Second is account B."
    messages[:1] = [
        {"role": "user", "content": "Find two options."},
        {"role": "assistant", "content": options, "reasoning_content": "hidden text"},
        {"role": "user", "content": "Use the second option."},
    ]
    corpus = _corpus(row)
    trace = Trajectory(corpus, corpus.evidence.requests[-1])
    (turn,) = trace.turns()
    data = trace.request_data()
    assert data
    for view in (turn.data, data):
        assert options in str(view["objective"])
        assert "hidden text" not in str(view)
    assert "Delivery completed" not in str(turn.data)


def test_linked_identifier_inside_a_long_text_receipt() -> None:
    """A reference in a diagnostic line must match the whole identifier."""
    matched = "Draft created with reference draft-123."
    text = "unrelated\n" * 40 + matched + "\ndraft-1234\npre-draft-123\ndraft-123-tail"
    assert references(text, {"draft-123", ""}) == [matched]


def test_follow_up_pairs_parallel_observations_by_call_id() -> None:
    """Out-of-order unnamed results must keep their original target and function."""
    row = record("follow")
    messages = row["messages"]
    assert isinstance(messages, list)
    messages[:1] = [
        {"role": "user", "content": "Check both accounts."},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "a",
                    "type": "function",
                    "function": {"name": "check", "arguments": '{"account":"Alice"}'},
                },
                {
                    "id": "b",
                    "type": "function",
                    "function": {"name": "check", "arguments": '{"account":"Bob"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "false"},
        {"role": "tool", "tool_call_id": "a", "content": "true"},
        {"role": "assistant", "content": "Eligibility checked."},
        {"role": "user", "content": "Renew eligible accounts."},
    ]
    corpus = _corpus(row)
    trace = Trajectory(corpus, corpus.evidence.requests[-1])
    (turn,) = trace.turns()
    data = trace.request_data()
    assert data
    expected = [
        {"tool": "check", "arguments": {"account": "Bob"}, "result": "false"},
        {"tool": "check", "arguments": {"account": "Alice"}, "result": "true"},
    ]
    assert turn.data["previous_observations"] == data["previous_observations"] == expected


def test_request_data_is_complete_regardless_of_iteration() -> None:
    """Inspecting one turn, all turns or none must leave exactly one ordered trajectory."""
    corpus = _corpus(record("stable", count=2))
    trace = Trajectory(corpus, corpus.evidence.requests[0])
    data = trace.request_data()
    assert data and data["capabilities"]
    initial = json.dumps(data)
    first = next(trace.turns())
    assert json.dumps(trace.request_data()) == initial
    assert list(trace.turns()) == list(trace.turns())
    assert next(trace.turns()) == first and json.dumps(trace.request_data()) == initial


def test_later_context_changes_keep_fidelity_flags() -> None:
    """Changes to fidelity are relevant even when the visible objective did not change."""
    corpus = _corpus(record("flags", count=2))
    req = corpus.evidence.requests[0]
    next_input = corpus.calls[req.call_ids[1]].input_id
    corpus.inputs[next_input] = corpus.inputs[next_input].model_copy(
        update={"redacted": True, "truncated": True}
    )
    trace = Trajectory(corpus, req)
    turns = list(trace.turns())
    assert len(turns) == 2
    data = trace.request_data()
    assert data and isinstance(data["trajectory"], list)
    group = data["trajectory"][1]
    assert isinstance(group, dict) and isinstance(group.get("context"), dict)
    assert group["context"]["truncated"] and group["context"]["redacted"]


def test_references_recognize_punctuated_values_in_sentences() -> None:
    """Paths, filenames, versions and addresses survive without matching longer IDs."""
    linked = {"src/lib.py", "notes.txt", "v1.2", "dev+docs@example.org", "/a b/read.me"}
    lines = [f"Record {key}." for key in sorted(linked)]
    longer = ["Other notes.txt.bak", "Version v1.20", "Recipient old-dev+docs@example.org"]
    text = "unrelated text\n" * 30 + "\n".join([*lines, *longer])
    assert references(text, linked) == lines
