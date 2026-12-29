"""Human-readable TOML input for verified analysis question banks."""

import tomllib
from pathlib import Path

from pydantic import ValidationError

from exp.build.analyze.tagging.contracts import QuestionBank


def load_question_bank(path: Path) -> QuestionBank:
    """Load one ordered question bank from a local UTF-8 TOML file.

    Each ``[[questions]]`` table declares ``id``, ``purpose``, ``level`` and ``text``.
    Error questions may also specify a reviewed ``family_id``.

    Args:
        path: File declaring a bank_id, positive version and question tables.

    Returns:
        The exact supplied bank, validated as for direct Python input.

    Raises:
        ValueError: The file is unreadable, invalid or empty.
    """
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError(
            "Cannot read question bank. Check the path and UTF-8 TOML syntax."
        ) from None
    try:
        bank = QuestionBank.model_validate(data)
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_url=False)[0]
        # An unknown key in a validation location is arbitrary source text.
        path_parts = error["loc"][:-1] if error["type"] == "extra_forbidden" else error["loc"]
        field = ".".join(map(str, path_parts)) or "bank"
        raise ValueError(f"Invalid question bank. Check {field}. {error['msg']}") from None
    if not bank.questions:
        raise ValueError("Empty question bank. Add at least one [[questions]] entry.")
    return bank
