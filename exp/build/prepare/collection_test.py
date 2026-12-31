"""Check cross-source semantics through persisted, independently verified preparations."""

import json
from pathlib import Path
from typing import Literal

import pytest

from exp.build.prepare.contracts import PrepareInput, PrepareSource
from exp.build.prepare.redaction import RedactionPolicy
from exp.build.prepare.replay import classify_replay_inputs
from exp.build.prepare.service import (
    execute_prepare,
    load_preparation,
    load_prepared_evidence,
    plan_prepare,
)
from exp.common.project import ProjectStore
from exp.common.traces.ingest.otlp_test import _payload
from exp.common.traces.ingest.persistence import read_ingested_traces


def _chat(path: Path, prompt: str, answer: str, label: str) -> PrepareSource:
    """Write an independent export that declares the same original request identifier."""
    path.write_text(
        json.dumps(
            {
                "id": "request-42",
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ],
            }
        )
    )
    return PrepareSource(path=path, source="chat-json", source_id=label, namespace="capture")


def _sources(*items: PrepareSource, policy: RedactionPolicy | None = None) -> PrepareInput:
    """Declare a collection in the given CLI order."""
    return PrepareInput(
        path=items[0].path,
        source=items[0].source,
        source_id=items[0].source_id,
        namespace=items[0].namespace,
        additional_sources=items[1:],
        redaction=policy or RedactionPolicy(),
    )


def test_shared_ids_require_agreeing_evidence_and_keep_source_links(tmp_path: Path) -> None:
    """Collapse verified copies once, retaining a contradictory result and its warning."""
    first = _chat(tmp_path / "a", "How long?", "30 days", "a")
    second = _chat(tmp_path / "b", "How long?", "30 days", "b")
    third = _chat(tmp_path / "c", "How long?", "60 days", "c")
    store = ProjectStore(tmp_path / "root", "work")
    sources = _sources(first, second, third)
    preview = plan_prepare(store, sources)
    assert not store.paths.root.exists()
    ref = execute_prepare(store, _sources(third, second, first), preview)
    graph = load_prepared_evidence(store, ref)
    assert graph.counts == preview.report.counts
    assert len(graph.traces) == 3
    assert [len(r.trace_refs) for r in graph.requests] == [2, 1]
    assert len(graph.inputs) == 1 and len(graph.calls) == 2
    assert any(i.code == "identity_conflict" for i in graph.issues)
    assert plan_prepare(store, sources).checkpoint == ref
    isolated = _sources(first, second.model_copy(update={"namespace": None}), third)
    assert plan_prepare(store, isolated).report.counts.requests == 3


def test_aggressive_scrubbing_cannot_establish_equivalence(tmp_path: Path) -> None:
    """Retain distinct inputs even when every visible difference has been scrubbed."""
    first = _chat(tmp_path / "a", "Mail a@example.org", "Done", "a").model_copy(
        update={"namespace": None}
    )
    second = _chat(tmp_path / "b", "Mail b@example.org", "Done", "b").model_copy(
        update={"namespace": None}
    )
    store = ProjectStore(tmp_path / "root", "work")
    inputs = _sources(first, second, policy=RedactionPolicy(mode="D"))
    preview = plan_prepare(store, inputs)
    ref = execute_prepare(store, inputs, preview)
    graph = load_prepared_evidence(store, ref)
    assert all(i.redacted and not i.exact for i in graph.inputs)
    assert graph.counts.unique_inputs == graph.counts.leakage_groups == 2
    assert graph.request_messages(graph.requests[0].request_id) == graph.request_messages(
        graph.requests[1].request_id
    )
    assert "example.org" not in graph.model_dump_json()
    for policy in (
        RedactionPolicy(),
        RedactionPolicy(categories=("email",)),
        RedactionPolicy(mode="C"),
    ):
        changed = plan_prepare(store, _sources(first, second, policy=policy))
        assert changed.output_id != preview.output_id and changed.checkpoint is None


def test_required_file_is_missing_or_changes_before_execution(tmp_path: Path) -> None:
    """A partial source inventory can never publish under the approved preview."""
    first = _chat(tmp_path / "a", "First", "Yes", "a")
    second = _chat(tmp_path / "b", "Second", "No", "b")
    store = ProjectStore(tmp_path / "root", "work")
    inputs = _sources(first, second)
    preview = plan_prepare(store, inputs)
    second.path.write_text("[]")
    with pytest.raises(ValueError, match="changed after preview"):
        execute_prepare(store, inputs, preview)
    second.path.unlink()
    with pytest.raises(ValueError, match="source b"):
        plan_prepare(store, inputs)
    assert not store.paths.root.exists()


def test_mixed_checkpoint_retains_both_drafts_and_tool_evidence(tmp_path: Path) -> None:
    """Recover the same answered and unanswered chat cutoffs with no original files."""
    chat = tmp_path / "messages.jsonl"
    spans = tmp_path / "observations.json"
    history = [
        {"role": role, "content": text}
        for role, text in (
            ("user", "first"),
            ("assistant", "answer"),
            ("user", "second"),
            ("assistant", "reply"),
            ("user", "trailing"),
        )
    ]
    dialog = {"id": "dialog", "messages": history}
    draft = {"id": "draft", "messages": [{"role": "user", "content": "solo"}]}
    chat.write_text("".join(json.dumps(record) + "\n" for record in (dialog, dialog, draft)))
    spans.write_text(json.dumps(_payload()))
    sources = _sources(
        PrepareSource(path=chat, source="chat-json", source_id="chats"),
        PrepareSource(path=spans, source="otlp", source_id="observations"),
    )
    store = ProjectStore(tmp_path / "root", "test")
    preview = plan_prepare(store, sources)
    assert preview.report.duplicate_records == 1
    ref = execute_prepare(store, sources, preview)
    chat.unlink()
    spans.unlink()
    output, evidence = load_preparation(store, ref)
    assert evidence.counts == preview.report.counts
    assert evidence.counts.tool_calls == 1
    assert evidence.counts.requests == 5
    assert len(evidence.groups) == 3
    trailing = next(r for r in evidence.requests if r.ordinal == 3)
    assert trailing.call_ids == ()
    assert list(evidence.request_messages(trailing.request_id)) == history
    imported = read_ingested_traces(store.paths.root, output.import_id)
    replay = classify_replay_inputs(imported.traces)
    assert replay.draft_count == evidence.counts.unanswered == 2
    assert replay.replayable_count == evidence.counts.replayable == 2
    assert [e.reason for e in replay.exclusions] == ["tool_call"]


@pytest.mark.parametrize("mode", ["B", "C", "D"])
def test_function_without_parameters_survives_preparation(
    tmp_path: Path, mode: Literal["B", "C", "D"]
) -> None:
    """Keep a conversation and its tool name when one function declares no parameters."""
    omitted = {"name": "list_open_tickets", "description": "List open tickets."}
    full = {"name": "close_ticket", "parameters": {"type": "object"}}
    call = {
        "id": "call-1",
        "type": "function",
        "function": {"name": "list_open_tickets", "arguments": "{}"},
    }
    path = tmp_path / "chat.json"
    path.write_text(
        json.dumps(
            {
                "id": "request-7",
                "tools": [{"type": "function", "function": tool} for tool in (omitted, full)],
                "messages": [
                    {"role": "user", "content": "What is open?"},
                    {"role": "assistant", "content": None, "tool_calls": [call]},
                    {"role": "tool", "tool_call_id": "call-1", "content": "2 open"},
                    {"role": "assistant", "content": "Two tickets are open."},
                ],
            }
        )
    )
    store = ProjectStore(tmp_path / "root", "work")
    inputs = PrepareInput(path=path, source="chat-json", redaction=RedactionPolicy(mode=mode))
    preview = plan_prepare(store, inputs)
    assert preview.report.accepted_traces == 1 and not preview.report.issues
    graph = load_prepared_evidence(store, execute_prepare(store, inputs, preview))
    assert [action.name for item in graph.calls for action in item.actions] == ["list_open_tickets"]
    for item in graph.inputs:
        assert isinstance(item.tools, list)
        functions = [tool["function"] for tool in item.tools if isinstance(tool, dict)]
        assert functions == [omitted, full]
