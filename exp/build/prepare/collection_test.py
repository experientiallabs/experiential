"""Check cross-source semantics through persisted, independently verified preparations."""

import json
import weakref
from pathlib import Path
from typing import Never

import pytest

from exp.build.base.checkpoints import load_checkpoint
from exp.build.base.contracts import BuildStage
from exp.build.prepare.contracts import PrepareInput, PrepareSource
from exp.build.prepare.evidence import EvidenceBuilder
from exp.build.prepare.redaction import RedactionPolicy
from exp.build.prepare.replay import classify_replay_inputs
from exp.build.prepare.service import (
    EVIDENCE_PATH,
    execute_prepare,
    load_preparation,
    load_prepared_evidence,
    plan_prepare,
)
from exp.build.service import execute_build
from exp.common.project import ProjectStore
from exp.common.traces import Trace
from exp.common.traces.ingest.otlp_test import _payload
from exp.common.traces.ingest.persistence import read_ingested_traces
from exp.common.traces.sqlite import SQLiteTraceStore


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


def test_repeated_tool_definitions_survive_compact_storage(tmp_path: Path) -> None:
    """Share definitions on disk and preserve the actual tool ordering at every cutoff."""
    marker = "ordered-schema-description"
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": marker if name == "z" else "Other",
                "strict": True,
                "parameters": {"type": "object", "additionalProperties": False},
            },
        }
        for name in ("z", "a")
    ]
    messages = [
        {"role": role, "content": f"{role} {index}"}
        for index in range(12)
        for role in ("user", "assistant")
    ]
    path = tmp_path / "chat.json"
    path.write_text(json.dumps({"messages": messages, "tools": tools}))
    inputs = PrepareInput(path=path, source="chat-json")
    store = ProjectStore(tmp_path / "state", "example")
    ref = execute_prepare(store, inputs, plan_prepare(store, inputs))
    output, evidence = load_preparation(store, ref)
    checkpoint = load_checkpoint(store.artifacts, ref, stage=BuildStage.PREPARE)
    payload = store.artifacts.read_bytes(checkpoint.output.artifact_id, EVIDENCE_PATH)
    assert payload.count(marker.encode()) == 1
    assert len(evidence.inputs) == len(evidence.calls) == 12
    for index, call in enumerate(evidence.calls):
        assert evidence.inputs[index].tools == tools
        assert evidence.call_messages(call.call_id) == tuple(messages[: 2 * index + 1])
    (trace,) = read_ingested_traces(store.paths.root, output.import_id).traces
    assert trace.model_dump_json().count(marker) == 2
    assert all(trace.span_attributes(span)["exp.request.tools"] == tools for span in trace.spans)


def test_originals_and_sanitized_traces_are_released_during_prepare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both passes retain bounded trace pairs, including publication and verified reload."""
    count = 20
    path = tmp_path / "export.jsonl"
    path.write_text(
        "".join(
            json.dumps({"id": str(i), "messages": [{"role": "user", "content": f"task {i}"}]})
            + "\n"
            for i in range(count)
        )
    )
    pairs: list[weakref.ReferenceType[Trace]] = []
    append = EvidenceBuilder.append

    def observe(self: EvidenceBuilder, original: Trace, trace: Trace) -> None:
        """Check that earlier raw and sanitized recordings have left the working set."""
        assert sum(ref() is not None for ref in pairs) <= 1
        pairs.extend((weakref.ref(original), weakref.ref(trace)))
        append(self, original, trace)

    def forbid_materialization(self: SQLiteTraceStore, import_id: str) -> Never:
        """Every full checkpoint check must use the streaming import visitor."""
        pytest.fail(f"Unexpected whole-import read for {import_id}")

    monkeypatch.setattr(EvidenceBuilder, "append", observe)
    monkeypatch.setattr(SQLiteTraceStore, "read_import", forbid_materialization)
    store = ProjectStore(tmp_path / "project", "demo")
    (reference,) = execute_build(
        "demo",
        root=store.paths.root,
        stage=BuildStage.PREPARE,
        prepare_input=PrepareInput(path=path, source="chat-json"),
    )
    output, evidence = load_preparation(store, reference)
    assert len(pairs) == 2 * count
    assert not any(ref() is not None for ref in pairs)
    assert output.trace_count == evidence.counts.requests == count
