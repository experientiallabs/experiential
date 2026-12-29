"""The commit observation a settlement carries: when its first byte could reach the caller.

The data plane stamps ``first_visible_at`` when the winning attempt committed,
``commit_reason`` for what had held it after ``first_token_at`` (hidden
reasoning, a held tool call, the refusal window) and ``commit_hold_ms`` between
the two. ``first_token_at`` counts private output, so this is the true time to
first visible byte. Observation only: nothing here decides anything, and the
fields reach a host only when its settle names ``first_visible_at``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from datetime import datetime
from typing import TypedDict

from exp.common.core.artifacts import JsonObject

COMMIT_REASONS = frozenset({"immediate", "private_reasoning", "held_tool_call", "refusal_window"})
"""What can hold a committed attempt's first visible byte after its first token."""


class CommitObservation(TypedDict):
    """When the winning attempt's first byte could reach the caller, and what held it."""

    first_visible_at: datetime | None
    commit_reason: str | None
    commit_hold_ms: int | None


def commit_observation_from_settlement(data: JsonObject | None) -> CommitObservation:
    """Return the settlement's commit observation, each part ``None`` when absent or malformed.

    The data plane stamps ``first_visible_at`` when the attempt committed (its
    first byte could reach the caller), ``commit_reason`` for what had held it
    after ``first_token_at`` (hidden reasoning, a held tool call, the refusal
    window), and ``commit_hold_ms`` between the two. ``first_token_at`` counts
    private output, so this is the true time to first visible byte. An engine
    that predates the fields, or an attempt that never committed, reports none.

    Args:
        data: Parsed native settlement payload; ``None`` (a cancelled sweep) reports none.

    Returns:
        The three observed fields.
    """
    raw_at = None if data is None else data.get("first_visible_at")
    visible: datetime | None = None
    if isinstance(raw_at, str):
        try:
            visible = datetime.fromisoformat(raw_at)
        except ValueError:
            visible = None
    reason = None if data is None else data.get("commit_reason")
    hold = None if data is None else data.get("commit_hold_ms")
    return {
        "first_visible_at": visible,
        "commit_reason": reason if isinstance(reason, str) and reason in COMMIT_REASONS else None,
        "commit_hold_ms": hold
        if isinstance(hold, int) and not isinstance(hold, bool) and hold >= 0
        else None,
    }


def names_keyword(callable_object: Callable[..., object], name: str) -> bool:
    """Whether ``callable_object`` names keyword ``name`` itself (``**kwargs`` does not count).

    The stricter probe for an observation-only keyword: a host that forwards
    ``**kwargs`` to an older ledger would otherwise receive a keyword its inner
    call rejects. An unreadable signature is read as not naming it.
    """
    try:
        signature = inspect.signature(callable_object)
    except (TypeError, ValueError):
        return False
    parameter = signature.parameters.get(name)
    return parameter is not None and parameter.kind in (
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )


def commit_observation_kwargs(
    settle: Callable[..., object], data: JsonObject | None
) -> dict[str, datetime | str | int | None]:
    """The commit observation settle keywords for ``settle``, empty unless it names them.

    Same seam as :func:`upstream_provider_kwarg`, stricter: only a host whose
    ledger names ``first_visible_at`` itself receives the three fields (see
    :func:`names_keyword`), so the settle protocols need not list them and an
    older ledger, or a ``**kwargs`` wrapper around one, settles exactly as before.
    """
    if not names_keyword(settle, "first_visible_at"):
        return {}
    observed = commit_observation_from_settlement(data)
    return {
        "first_visible_at": observed["first_visible_at"],
        "commit_reason": observed["commit_reason"],
        "commit_hold_ms": observed["commit_hold_ms"],
    }
