"""Validate partial and external attempt evidence without running it."""

from pathlib import Path

import pytest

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
