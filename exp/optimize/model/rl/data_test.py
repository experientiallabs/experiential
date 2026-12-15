"""Trace prompt separation and deterministic recovery at a prefetched epoch boundary."""

from exp.optimize.model.rl.data import FeedbackRow, RandomCursor, render_views


class Tokenizer:
    """Render readable prompt text and encode it deterministically for tests."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> str:
        """Join message contents so the privileged prompt is directly inspectable."""
        return "\n".join(item["content"] for item in conversation)

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Encode plain text as stable byte IDs for the test fixture."""
        return list(text.encode())


def test_teacher_only_evidence_and_resumed_rows() -> None:
    """Keep privileged evidence out of student prompts and resume the seeded cursor."""
    row = FeedbackRow.model_validate(
        {
            "example_id": "1",
            "student_messages": [{"role": "user", "content": "Total?"}],
            "previous_response": "Four",
            "feedback": "Use all five samples",
        }
    )
    student, teacher = render_views(row, Tokenizer())
    assert student == "Total?"
    assert "Use all five samples" in teacher and "Four" in teacher
    source = RandomCursor(7, 23)
    sequence = source.take(29)
    assert len(set(sequence[:7])) == 7
    assert RandomCursor(7, 23, 6).take(20) == sequence[6:26]
