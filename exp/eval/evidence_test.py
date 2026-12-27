"""Validate partial and external attempt evidence without running it."""

import json
from pathlib import Path

import pytest

from exp.eval import evidence
from exp.eval.evidence import RecordedRollout, read_rollouts


@pytest.mark.parametrize(
    "text",
    [
        '{"rollout_id":"a","rollout_id":"b"}',
        '{"rollout_id":"a","reward":1e400}',
        '{"rollout_id":"a","state":{"x":NaN}}',
        '{"rollout_id":"a","status":"error","reward":0}',
        '{"rollout_id":"a","messages":[{"role":"tool","tool_call_id":"orphan"}]}',
        '{"rollout_id":"a","state":{"api_key":"forbidden"}}',
        '[{"rollout_id":"a"},{"rollout_id":"a"}]',
        "[]",
    ],
)
def test_read_invalid_attempt(tmp_path: Path, text: str) -> None:
    """Reject lossy decoding, incomplete identities and unsafe content."""
    path = tmp_path / "input.json"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_rollouts(path)


def test_missing_tool_results_must_be_explicit() -> None:
    """Require an acknowledgement before accepting a partial trajectory."""
    messages = [{"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "read"}}]}]
    with pytest.raises(ValueError, match="missing tool"):
        RecordedRollout.model_validate({"rollout_id": "a", "messages": messages})
    record = RecordedRollout.model_validate(
        {"rollout_id": "a", "messages": messages, "unavailable": ["tools"]}
    )
    assert record.answer is None


def test_rollout_batch_limits_apply_equally_to_json_and_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two individually valid records can together exceed the single-record limit."""
    monkeypatch.setattr(evidence, "MAX_RECORD_BYTES", 1024)
    monkeypatch.setattr(evidence, "MAX_BATCH_BYTES", 2048)
    rows = [{"rollout_id": key, "final_answer": "x" * 600} for key in ("one", "two")]
    array = tmp_path / "batch.json"
    lines = tmp_path / "batch.jsonl"
    array.write_text(" \n" + json.dumps(rows))
    lines.write_text("\n".join(json.dumps(row) for row in rows))
    assert 1024 < array.stat().st_size < 2048
    assert read_rollouts(array) == read_rollouts(lines)
    array.write_text(json.dumps([{"rollout_id": "one", "final_answer": "x" * 1200}]))
    with pytest.raises(ValueError, match="record|rollout size"):
        read_rollouts(array)
    array.write_text(json.dumps(rows * 2))
    with pytest.raises(ValueError, match="2048 bytes"):
        read_rollouts(array)


def test_judgments_share_publication_limit_and_strict_decoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Large verdicts do not change rollout limits or relax syntax checking."""
    monkeypatch.setattr(evidence, "MAX_RECORD_BYTES", 4)
    monkeypatch.setattr(evidence, "MAX_BATCH_BYTES", 32)
    document = b'{"id":123}'
    assert evidence.decode_judgment(document) == {"id": 123}
    with pytest.raises(ValueError, match="record"):
        evidence.decode_json(document)
    with pytest.raises(ValueError, match="Judgment"):
        evidence.decode_judgment(document + b" " * 32)
    with pytest.raises(ValueError, match="unique keys"):
        evidence.decode_judgment(b'{"id":1,"id":2}')
