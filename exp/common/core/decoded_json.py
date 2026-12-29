"""JSON objects a request decode parsed itself, admitted without a second node walk.

Pydantic checks a ``JsonValue`` tree by calling a Python discriminator on every
node, which dominates decoding a coding-agent body (dozens of tools with nested
JSON schemas). A tree that ``json.loads`` produced can only hold JSON values, and
pydantic's check admits every one of them unchanged (NaN and infinities
included), so inside a decode that parsed the body itself the walk is redundant.
A :data:`DecodedJsonObject` field skips it only within :func:`decoded_json_scope`
and only while the operator switch :data:`TRUST_DECODED_JSON_ENV` is on; any other
construction validates exactly like a plain ``JsonObject``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Annotated, cast

from pydantic import ValidatorFunctionWrapHandler, WrapValidator

from exp.common.core.artifacts import JsonObject

TRUST_DECODED_JSON_ENV = "EXP_GATEWAY_TRUST_DECODED_JSON"
_ON_VALUES = frozenset({"1", "true", "on", "yes"})

_decoded: ContextVar[bool] = ContextVar("exp_decoded_json", default=False)


def trust_decoded_json(environ: Mapping[str, str] | None = None) -> bool:
    """Whether the operator turned on the decode fast path for this process.

    Args:
        environ: The environment to read; ``None`` reads ``os.environ``.

    Returns:
        True when :data:`TRUST_DECODED_JSON_ENV` holds an on value. Off by default.
    """
    raw = (os.environ if environ is None else environ).get(TRUST_DECODED_JSON_ENV, "")
    return raw.strip().lower() in _ON_VALUES


@contextmanager
def decoded_json_scope(enabled: bool) -> Iterator[None]:
    """Mark validation inside this block as reading ``json.loads`` output.

    Args:
        enabled: Whether to admit decoded objects without a walk; a False scope
            changes nothing.

    Yields:
        None, for the duration of one decode.
    """
    token = _decoded.set(enabled)
    try:
        yield
    finally:
        _decoded.reset(token)


def _admit(value: object, handler: ValidatorFunctionWrapHandler) -> JsonObject:
    """Admit a decoded object as is, else validate it as a plain ``JsonObject``."""
    if _decoded.get() and type(value) is dict:
        # json.loads output holds only JSON values, which the walk would admit as is.
        return cast("JsonObject", value)
    return cast("JsonObject", handler(value))


DecodedJsonObject = Annotated[JsonObject, WrapValidator(_admit)]
