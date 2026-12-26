"""Test the private decision packet boundary."""

import json
from pathlib import Path

import pytest

from exp.build.analyze.inventory import Corpus
from exp.build.analyze.state.evidence import packet, packets
from exp.build.analyze.state.vocabulary import vocabulary
from exp.build.analyze.tests.support import tool
from exp.build.prepare.service import load_prepared_evidence
from exp.build.prepare.service_test import conversation, execute, source_file
from exp.common.core.artifacts import JsonObject


def test_packets_are_scoped_and_deduplicated(tmp_path: Path) -> None:
    """Send no source IDs, raw argument values, final answers or unused tool declarations."""
    rows = [
        {**conversation(k), "tools": [tool(), tool("unused")]} for k in ("source-one", "source-two")
    ]
    store, ref = execute(tmp_path / "root", source_file(tmp_path, rows))
    corpus = Corpus(load_prepared_evidence(store, ref))
    refs, items = packets(corpus, vocabulary())
    assert len(refs) == 2 and len(items) == 1
    assert set(refs.values()) == items.keys()
    payload = json.dumps(items)
    assert "lookup(query) failed" in payload
    for excluded in ("same lookup", "Neither attempt", "source-one", "unused", "failed lookup"):
        assert excluded not in payload


@pytest.mark.parametrize("named", [True, False])
def test_only_observed_prefix_and_bounded_task_evidence(tmp_path: Path, named: bool) -> None:
    """A brief follow-up can refer to prior observations without borrowing future actions."""
    long_task = "first constraint " + "x" * 1400 + " final requirement"
    row: JsonObject = {
        "id": "session",
        "tools": [tool("run"), tool("unused")],
        "messages": [
            {"role": "user", "content": long_task},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "a",
                        "type": "function",
                        "function": {
                            "name": "run",
                            "arguments": '{"command":"git status --short private-file"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                **({"name": "run"} if named else {}),
                "tool_call_id": "a",
                "content": '{"result":"private-path"}',
            },
            {"role": "assistant", "content": "Private answer"},
            {"role": "user", "content": "What changed?"},
        ],
    }
    store, ref = execute(tmp_path / "root", source_file(tmp_path, [row]))
    corpus = Corpus(load_prepared_evidence(store, ref))
    first, second = corpus.requests.values()
    a, b = packet(corpus, first), packet(corpus, second)
    assert "What changed?" not in str(a)
    assert a["interactions"] == ["run git(command) observed result"]
    assert b["previous_observed_tools"] == ["run"]
    for data in (a, b):
        assert "first constraint" in str(data) and "final requirement" in str(data)
        assert "private" not in str(data).lower() and "unused" not in str(data)
        assert long_task not in str(data)
    source = corpus.inputs[second.input_id]
    corpus.inputs[second.input_id] = source.model_copy(update={"truncated": True})
    assert packet(corpus, second) == {"task": "What changed?"}


def test_human_role_keeps_current_and_prior_state_context(tmp_path: Path) -> None:
    """Eligible human-only turns still have state evidence without tool calls."""
    row: JsonObject = {
        "id": "human",
        "tools": [tool()],
        "messages": [
            {"role": "human", "content": "Find the order."},
            {"role": "assistant", "content": "Which one?"},
            {"role": "human", "content": "Order 42."},
        ],
    }
    store, ref = execute(tmp_path / "root", source_file(tmp_path, [row]))
    corpus = Corpus(load_prepared_evidence(store, ref))
    refs, items = packets(corpus, vocabulary())
    assert len(refs) == 2
    assert {"task": "Order 42.", "previous_user_context": "Find the order."} in items.values()
