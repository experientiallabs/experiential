"""Read trusted Analyze question files without printing private prompt text."""

import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

from pydantic import Field, ValidationError

from exp.common.core.artifacts import JsonObject

type QuestionText = Annotated[str, Field(pattern=r"\S")]


@contextmanager
def question_file(path: Path, kind: str) -> Iterator[JsonObject]:
    """Read and validate one TOML vocabulary before any model dispatch.

    Args:
        path: Packaged example or explicit path chosen by the caller.
        kind: Public name of the affected question bank.

    Yields:
        Parsed TOML for the bank's typed loader.

    Raises:
        ValueError: The file cannot be read, parsed or validated.
    """
    try:
        with path.open("rb") as stream:
            document = tomllib.load(stream)
    except (OSError, ValueError, RecursionError):
        raise ValueError(
            f"Cannot read {kind} vocabulary at {path}. Check the path and UTF-8 TOML syntax."
        ) from None
    try:
        yield document
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_context=False, include_url=False)[0]
        loc = error["loc"]
        if error["type"] == "extra_forbidden":
            loc = loc[:-1]
        field = ".".join(map(str, loc)) or "question bank"
        raise ValueError(
            f"Invalid {kind} vocabulary at {path} ({field}). {error['msg']}. "
            f"Check the example {kind} vocabulary."
        ) from None
