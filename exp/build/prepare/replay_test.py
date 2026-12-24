"""Check eligibility and isolation of in-memory replay inputs."""

import pytest

from exp.build.prepare.replay import ReplayInput, classify_replay_inputs
from exp.common.core.artifacts import JsonObject, SourceIdentity
from exp.common.traces import INPUT_HISTORY_PREFIX_KEY, INPUT_MESSAGES_KEY, Trace
from exp.common.traces.ingest import CHAT_JSON_SOURCE


def _chat(*messages: JsonObject) -> ReplayInput:
    """Return one plain exchange followed by the requested records."""
    return ReplayInput(
        trace_id="chat",
        messages=(
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "welcome"},
            *messages,
        ),
    )


@pytest.mark.parametrize(
    "tool",
    [
        {"role": "assistant", "tool_calls": [{"function": {"name": "lookup"}}]},
        {"role": "assistant", "function_call": {"name": "lookup"}},
        {"role": "tool", "content": "result"},
        {"role": "function", "content": "result"},
        {"role": "assistant", "content": [{"type": "tool_use", "name": "lookup"}]},
        {"role": "user", "content": [{"type": "tool_result", "content": "result"}]},
        {"role": "assistant", "content": "", "finish_reason": "tool_calls"},
        {"role": "assistant", "function_call": {}},
    ],
)
def test_tool_anywhere_excludes_whole_trace(tool: JsonObject) -> None:
    """Late actions never leave a prefix eligible for replay or mining."""
    corpus = classify_replay_inputs([_chat(tool)])
    assert not corpus.traces
    assert corpus.exclusions[0].trace_id == "chat"
    assert corpus.exclusions[0].reason == "tool_call"
    assert corpus.replayable_count == corpus.draft_count == 0


def test_incomplete_reply_and_unanswered_requests_are_drafts() -> None:
    """Keep counts for truncated turns and prompts after a complete exchange."""
    trace = _chat(
        {"role": "user", "content": "why?"},
        {"role": "assistant", "content": "because", "finish_reason": "length"},
        {"role": "user", "content": "more"},
    )
    corpus = classify_replay_inputs(iter([trace]))
    assert not corpus.exclusions
    assert corpus.replayable_count == 1
    assert corpus.draft_count == 2


def test_empty_reply_is_not_an_answer() -> None:
    """Blank model output gives a draft instead of a successful trial."""
    corpus = classify_replay_inputs(
        [
            _chat(
                {"role": "user", "content": "still here?"},
                {"role": "assistant", "content": "   "},
            )
        ]
    )
    assert corpus.draft_count == corpus.replayable_count == 1


def test_in_progress_and_interrupted_replies_stay_unanswered() -> None:
    """Even nonempty streamed text can be partial evidence."""
    corpus = classify_replay_inputs(
        [
            _chat(
                {"role": "user", "content": "half"},
                {"role": "assistant", "content": "partial", "status": "in_progress"},
                {"role": "user", "content": "again"},
                {"role": "assistant", "content": "partial", "interrupted": True},
            )
        ]
    )
    assert corpus.draft_count == 2
    assert corpus.replayable_count == 1


def test_preparation_copies_and_redacts_text_only() -> None:
    """Typed text parts survive while authentication fields and source mutations do not."""
    source = _chat({"role": "user", "content": [{"type": "text", "text": "api_key=abc123secret"}]})
    corpus = classify_replay_inputs([source])
    assert "abc123secret" not in corpus.model_dump_json()
    assert "abc123secret" in source.model_dump_json()
    source.messages[0]["content"] = "mutated"
    assert corpus.traces[0].messages[0].content == "hello"


def test_no_silent_loss_of_non_text_evidence() -> None:
    """An unsupported image cannot turn a multimodal request into an unrelated text task."""
    trace = _chat(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "read this"},
                {"type": "image_url", "image_url": {"url": "https://example.invalid"}},
            ],
        }
    )
    assert classify_replay_inputs([trace]).exclusions[0].reason == "unsupported_content"


def test_duplicate_source_ids_are_ambiguous() -> None:
    """Different occurrences must carry different source identities."""
    with pytest.raises(ValueError, match="trace_id"):
        classify_replay_inputs([_chat(), _chat()])


def _normalized(source: ReplayInput) -> Trace:
    """Run the actual chat importer with no file or project."""
    result = CHAT_JSON_SOURCE.normalize(
        [source.model_dump(mode="json", exclude_none=True)],
        source=SourceIdentity(kind="file", source_id="recording"),
    )
    assert not result.issues
    return result.traces[0]


def test_canonical_chat_replays_entire_shared_history_and_last_answer() -> None:
    """History prefixes stop before the last reply, which comes from the output span."""
    source = _chat(
        {"role": "user", "content": "follow up"}, {"role": "assistant", "content": "last"}
    )
    normalized = _normalized(source)
    assert len(normalized.message_history) == 3
    corpus = classify_replay_inputs([normalized])
    assert corpus.traces[0].trace_id == normalized.trace_id
    assert corpus.replayable_count == 2
    assert corpus.traces[0].answer_at(2) == "last"
    assert corpus.traces[0].messages == classify_replay_inputs([source]).traces[0].messages


def test_canonical_tools_cannot_be_lost_by_flattening_spans() -> None:
    """A tool result at the end still excludes the entire canonical trace."""
    source = _chat(
        {"role": "user", "content": "look it up"},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "one", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "one", "content": "done"},
    )
    corpus = classify_replay_inputs([_normalized(source)])
    assert corpus.exclusions[0].reason == "tool_call"
    assert not corpus.traces


def test_interrupted_canonical_output_cannot_supply_a_reference() -> None:
    """An incomplete capture with partial response text remains draft-only."""
    trace = _normalized(_chat())
    trace.spans[0].attributes["exp.capture.completed"] = False
    corpus = classify_replay_inputs([trace])
    assert corpus.draft_count == 1
    assert corpus.replayable_count == 0


def test_inline_span_reads_never_change_source_messages() -> None:
    """The canonical adapter cannot append a model output into its caller's input list."""
    trace = _normalized(_chat())
    attributes = trace.spans[0].attributes
    del attributes[INPUT_HISTORY_PREFIX_KEY]
    attributes[INPUT_MESSAGES_KEY] = [*trace.message_history]
    inline = trace.model_copy(update={"message_history": ()})
    before = inline.model_dump_json()
    assert classify_replay_inputs([inline]).replayable_count == 1
    assert inline.model_dump_json() == before
