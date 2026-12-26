"""End-to-end checks of reply cutoffs, tool histories and cross-source identity."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

from exp.build.prepare.collection import prepare_collection
from exp.build.prepare.contracts import PrepareInput
from exp.build.prepare.evidence import EvidenceSource, prepare_evidence
from exp.build.prepare.redaction import CorpusRedactor, RedactionPolicy
from exp.common.core.artifacts import JsonObject, JsonValue, SourceIdentity, canonical_json_bytes
from exp.common.traces import INPUT_HISTORY_PREFIX_KEY, INPUT_MESSAGES_KEY, Trace
from exp.common.traces.ingest import CHAT_JSON_SOURCE
from exp.common.traces.ingest.chat_json_test import _conversation, _long_conversation


def _normalize(payload: JsonObject) -> Trace:
    """Use the production vendor normalizer to create a canonical recording."""
    result = CHAT_JSON_SOURCE.normalize(
        [payload], source=SourceIdentity(kind="manual", source_id="test")
    )
    assert not result.issues
    (trace,) = result.traces
    return trace


def _chat(*texts: str, identity: str = "request") -> Trace:
    """Create alternating user and assistant messages, optionally ending unanswered."""
    return _normalize(
        {
            "trace_id": identity,
            "messages": [
                {"role": "assistant" if i % 2 else "user", "content": v}
                for i, v in enumerate(texts)
            ],
        }
    )


def _source(source: str, *traces: Trace, namespace: str | None = None) -> EvidenceSource:
    """Assign a source identity independently of any declared conversation identity."""
    return EvidenceSource(source_id=source, traces=traces, namespace=namespace)


def test_unanswered_and_replayable_requests_share_one_history() -> None:
    """Each user message is independently addressable without seeing its own answer."""
    trace = _chat("one", "first", "two", "second", "three")
    evidence = prepare_evidence([_source("traffic", trace)])
    assert evidence.counts.requests == 3
    assert evidence.counts.model_calls == 2
    assert evidence.counts.replayable == 2
    assert evidence.counts.unanswered == 1
    assert evidence.counts.unique_inputs == 3
    assert evidence.counts.leakage_groups == 1
    assert len(evidence.histories) == 5
    assert len({row.conversation_id for row in evidence.requests}) == 1
    for i, request in enumerate(evidence.requests):
        expected = trace.message_history[: i * 2 + 1]
        assert evidence.request_messages(request.request_id) == expected
        assert request.ordinal == i + 1
        for call_id in request.call_ids:
            assert evidence.call_messages(call_id) == expected
    assert evidence.requests[-1].call_ids == ()
    assert evidence.requests[-1].status == "unanswered"


def test_parallel_tools_and_final_assistant_use_single_parent() -> None:
    """One assistant tool batch remains one invocation even with reverse result order."""
    trace = _normalize(
        {
            "id": "parallel",
            "messages": [
                {"role": "user", "content": "Look up both orders"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": name,
                            "type": "function",
                            "function": {"name": "lookup", "arguments": json.dumps({"id": name})},
                        }
                        for name in ("a", "b")
                    ],
                },
                {"role": "tool", "tool_call_id": "b", "content": "missing", "tool_is_error": True},
                {"role": "tool", "tool_call_id": "a", "content": "shipped"},
                {"role": "assistant", "content": "One found"},
            ],
        }
    )
    evidence = prepare_evidence([_source("traffic", trace)])
    assert not evidence.issues
    assert evidence.counts.requests == 1
    assert evidence.counts.model_calls == 2
    assert evidence.counts.tool_calls == 2
    assert evidence.counts.replayable == 0
    first, last = evidence.calls
    assert evidence.requests[0].call_ids == (first.call_id, last.call_id)
    assert first.status == "tool_call" and last.status == "complete"
    assert [(a.tool_call_id, a.result, a.failed) for a in first.actions] == [
        ("a", "shipped", False),
        ("b", "missing", True),
    ]
    assert len(evidence.call_messages(first.call_id)) == 1
    assert len(evidence.call_messages(last.call_id)) == 4


def test_repeated_tool_identity_keeps_distinct_completed_pairs() -> None:
    """A repeated tool call ID can be reused after its earlier result was recorded."""
    probe: JsonObject = {
        "role": "assistant",
        "tool_calls": [
            {"id": "call", "type": "function", "function": {"name": "probe", "arguments": "{}"}}
        ],
    }
    trace = _normalize(
        {
            "trace_id": "session",
            "messages": [
                {"role": "user", "content": "Check twice"},
                probe,
                {"role": "tool", "tool_call_id": "call", "content": "first"},
                probe,
                {"role": "tool", "tool_call_id": "call", "content": "second"},
                {"role": "assistant", "content": "Checked twice"},
            ],
        }
    )
    evidence = prepare_evidence([_source("chat", trace)])
    assert [a.result for c in evidence.calls for a in c.actions] == ["first", "second"]
    assert not evidence.issues


def test_compacted_model_input_stays_independent_of_the_full_trace() -> None:
    """An inline policy update or omitted tool result cannot be reinserted from history."""
    trace = _normalize(json.loads(json.dumps(_conversation())))
    fields = trace.spans[-1].attributes
    fields.pop(INPUT_HISTORY_PREFIX_KEY)
    compacted = [
        {"role": "system", "content": "New rules"},
        {"role": "user", "content": trace.task},
        {"role": "assistant", "content": "Summary."},
    ]
    fields[INPUT_MESSAGES_KEY] = json.dumps(compacted)
    fields["gen_ai.tool.definitions"] = [{"name": "other"}]
    rebuilt = Trace.model_validate(
        {**trace.model_dump(), "message_history": trace.message_history[:2]}
    )
    evidence = prepare_evidence([_source("capture", rebuilt)])
    assert len(evidence.requests) == 1
    first, last = evidence.calls
    assert evidence.call_messages(first.call_id) == trace.message_history[:2]
    assert evidence.call_messages(last.call_id) == tuple(compacted)
    assert evidence.inputs[-1].tools == [{"name": "other"}]
    assert not evidence.inputs[-1].context
    assert first.actions[0].result == "18C"


def test_repeated_user_after_an_incomplete_reply_starts_an_independent_request() -> None:
    """An identical message at a later cutoff is a new user request."""
    trace = _chat("retry", "truncated", "retry", "complete")
    trace.spans[0].attributes["exp.capture.completed"] = False
    evidence = prepare_evidence([_source("capture", trace)])
    assert [r.status for r in evidence.requests] == ["incomplete", "complete"]
    assert evidence.requests[0].call_ids == (evidence.calls[0].call_id,)
    assert evidence.requests[1].call_ids == (evidence.calls[1].call_id,)


def test_absent_schemas_are_not_filled_from_a_different_invocation() -> None:
    """A trace inventory can contain tools a particular model did not receive."""
    trace = _normalize(
        {
            "id": "session",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Look up orders",
                        "parameters": {"type": "object"},
                    },
                }
            ],
            "messages": [
                {"role": "user", "content": "First"},
                {"role": "assistant", "content": "Yes"},
                {"role": "user", "content": "Second"},
                {"role": "assistant", "content": "Done"},
            ],
        }
    )
    trace.spans[1].attributes.pop("exp.request.tools")
    evidence = prepare_evidence([_source("capture", trace)])
    assert trace.tools and evidence.inputs[0].tools
    assert evidence.inputs[-1].tools is None


def test_no_actor_input_is_invented_from_a_trace_prompt() -> None:
    """Prompt-only span labels cannot stand in for the actual actor request."""
    trace = _chat("question", "answer")
    trace.spans[0].attributes.pop(INPUT_HISTORY_PREFIX_KEY)
    rebuilt = Trace.model_validate({**trace.model_dump(), "message_history": ()})
    evidence = prepare_evidence([_source("capture", rebuilt)])
    assert not evidence.counts.replayable
    assert evidence.issues[0].code == "missing_input"
    assert any(i.input_id == evidence.calls[0].input_id and i.missing for i in evidence.inputs)


def test_untrusted_identity_isolated_and_trusted_copies_reconciled() -> None:
    """Two shared occurrences and an independent request produce one normalized input."""
    trace = _chat("Question", "Yes")
    duplicate = _chat("Question", "Yes")
    independent = _chat("Question", "No")
    sources = (
        _source("first", trace, namespace="shared"),
        _source("copy", duplicate, namespace="shared"),
        _source("unrelated", independent),
    )
    evidence = prepare_evidence(sources)
    evidence.verify_sources(sources)
    assert len(evidence.traces) == 3
    assert len(evidence.requests) == len(evidence.calls) == 2
    assert len(evidence.requests[0].trace_refs) == 2
    assert len(evidence.inputs) == len(evidence.groups) == 1
    assert evidence.calls[0].output != evidence.calls[1].output
    assert evidence.counts.conversations == 2
    assert not evidence.issues


def test_conflicting_identity_and_synthetic_ids_do_not_collapse() -> None:
    """Conflicts are explicit and positional anonymous records retain multiplicity."""
    explicit = _chat("prompt", "first")
    anonymous = _chat("prompt", "first", identity="prepare-record-0-digest")
    evidence = prepare_evidence(
        [
            _source("a", explicit, anonymous, namespace="shared"),
            _source("b", _chat("prompt", "second"), anonymous, namespace="shared"),
        ]
    )
    assert evidence.counts.requests == 4
    assert len(evidence.issues) == 1
    assert evidence.issues[0].code == "identity_conflict"
    assert "second" not in evidence.issues[0].model_dump_json()


def test_shared_identity_requires_model_and_failure_evidence_to_agree() -> None:
    """The same output from another model or a partial capture is a separate record."""

    def labelled(model: str) -> Trace:
        """Use one source key across model snapshots."""
        return _normalize(
            {
                "id": "same",
                "provider": "openai",
                "model": model,
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Yes"},
                ],
            }
        )

    partial = labelled("alpha")
    partial.spans[0].attributes["exp.capture.completed"] = False
    evidence = prepare_evidence(
        [
            _source("a", labelled("alpha"), namespace="shared"),
            _source("b", labelled("beta"), namespace="shared"),
            _source("c", partial, namespace="shared"),
        ]
    )
    assert len(evidence.requests) == 3
    assert [c.model_id for c in evidence.calls] == ["alpha", "beta", "alpha"]
    assert [c.status for c in evidence.calls] == ["complete", "complete", "incomplete"]
    assert [i.code for i in evidence.issues] == ["identity_conflict", "identity_conflict"]


def test_reused_chat_id_keeps_distinct_replies_in_the_same_source(tmp_path: Path) -> None:
    """A conflicting record is addressable separately while retaining its declared lineage."""
    path = tmp_path / "records.json"
    records = [
        {
            "id": "same",
            "messages": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": answer},
            ],
        }
        for answer in ("first", "second", "first")
    ]
    path.write_text(json.dumps(records), encoding="utf-8")
    with ExitStack() as stack:
        collection = prepare_collection(
            PrepareInput(path=path, source="chat-json"),
            redaction=RedactionPolicy(),
            policy="test",
            transformations=(),
            stack=stack,
        )
        evidence = collection.evidence
        assert collection.report.duplicate_records == 1
    assert len(evidence.requests) == len(evidence.calls) == 2
    assert (
        len(evidence.groups) == evidence.counts.conversations == evidence.counts.unique_inputs == 1
    )
    assert [issue.code for issue in evidence.issues] == ["identity_conflict"]
    assert evidence.calls[0].output != evidence.calls[1].output


def test_masked_values_do_not_create_cross_source_leakage_links() -> None:
    """Two distinct inputs may look alike after masking without becoming duplicates."""
    a, b = _chat("first@example.com", "yes"), _chat("other@example.com", "yes")
    scrub = CorpusRedactor(RedactionPolicy(mode="D"), "f" * 64)
    evidence = prepare_evidence([_source("a", a), _source("b", b)], sanitize=scrub)
    assert b"example.com" not in canonical_json_bytes(evidence)
    assert len(evidence.groups) == len(evidence.inputs) == 2
    assert all(i.redacted and not i.exact for i in evidence.inputs)
    assert evidence.call_messages(evidence.calls[0].call_id) == evidence.call_messages(
        evidence.calls[1].call_id
    )


def test_observed_final_answers_and_temporal_boundaries() -> None:
    """A truncated input cannot qualify for exact replay or create a leakage link."""
    short = _chat("prompt", "first")
    short.spans[0].attributes["exp.capture.truncated"] = True
    full = _chat("prompt", "other", identity="full")
    evidence = prepare_evidence([_source("a", short, full)])
    assert evidence.counts.replayable == 1
    assert evidence.counts.unique_inputs == 1
    assert len(evidence.groups) == 2
    assert evidence.issues[0].code == "truncated_input"


def test_shared_histories_grow_linearly_with_emitted_calls() -> None:
    """The index keeps only one prefix node per observed message."""
    sizes = []
    for n in (20, 80):
        data: JsonValue = json.loads(json.dumps(_long_conversation(n)))
        assert isinstance(data, dict)
        trace = _normalize(data)
        evidence = prepare_evidence([_source("capture", trace)])
        sizes.append(len(canonical_json_bytes(evidence)))
        assert len(evidence.histories) == len(trace.message_history)
    assert sizes[1] < 5 * sizes[0]


def test_compact_spans_preserve_repeated_outputs_and_actual_tools() -> None:
    """A later schema change and an omitted schema must survive a full evidence round trip."""
    trace = _chat("one", "yes", "two", "yes", "three", "yes", "four", "yes")
    for i, span in enumerate(trace.spans):
        if i != 2:
            span.attributes["gen_ai.tool.definitions"] = [{"name": "a" if i < 2 else "b"}]
    packed = trace.compact()
    assert packed.spans[1].attribute_refs["gen_ai.tool.definitions"] == 0
    first = prepare_evidence([_source("input", trace)])
    second = prepare_evidence([_source("input", packed)])
    assert first.inputs == second.inputs
    assert first.calls == second.calls
    assert first.requests == second.requests
    assert first.groups == second.groups
    assert [item.tools for item in second.inputs] == [
        [{"name": "a"}],
        [{"name": "a"}],
        None,
        [{"name": "b"}],
    ]
