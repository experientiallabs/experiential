"""Transport the original response token identity independently of teacher tokenization."""

from types import SimpleNamespace

from exp.optimize.model.rl.data_test import Tokenizer
from exp.optimize.model.rl.rollout import attach_teacher_context


def test_teacher_context_preserves_response_ids() -> None:
    """Verify that adding the teacher prefix leaves the continuation unchanged."""
    sample = SimpleNamespace(
        tokens=[1, 8, 900, 7],
        response_length=2,
        train_metadata=None,
        metadata={"teacher_prompt": "abc", "example_id": "i", "feedback_source": "test"},
    )
    attach_teacher_context(sample, Tokenizer())
    assert sample.train_metadata == {"teacher_prompt_ids": [97, 98, 99], "response_ids": [900, 7]}
