"""Codex native Responses tools and history, translated for a foreign wire, once per admission.

A route without a native Responses rung gets Codex's native tool declarations
translated to function tools and its native history items converted to ordinary
assistant tool calls and tool results (:mod:`codex_tools`). Admission shapes one
request many times: once per rung while ranking the rungs, once for the route,
and again after each narrowing, degrade or coercion probe. Every pass used to
repeat the whole translation, which for a long agent session (thousands of
history items, megabytes of tool output) is most of the pass.

:func:`native_translation` is the translation as a pure function of its inputs,
returning the provider-request updates and disclosures it produces. Inside
:func:`admission_scope` the newest result is kept in a one-entry slot per
thread and replayed while every input is the very same object (identity, never
equality: the request contracts are frozen models). The slot is cleared when the
outermost scope exits, so no history outlives the admission that built it.
Outside a scope nothing is cached. ``EXP_GATEWAY_NATIVE_TRANSLATION_MEMO=0``
turns the reuse off.
"""

from __future__ import annotations

import contextlib
import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from exp.runtime.gateway.contracts import GatewayNamedToolChoice
from exp.runtime.gateway.tool_contracts import GatewayCustomToolChoice
from exp.runtime.gateway.tool_search.contracts import gateway_tool_search_name
from exp.runtime.models.providers.codex_tools import (
    convert_native_history,
    translate_native_tools,
    translated_tool_choice,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from exp.runtime.gateway.contracts import GatewayMessage, GatewayRequest

MEMO_ENV: Final = "EXP_GATEWAY_NATIVE_TRANSLATION_MEMO"
"""Set to ``0`` to translate on every shaping pass (the reuse's off switch)."""

TOOL_CHOICE_CLEARED: Final = "tool_choice->cleared(no_serviceable_tool)"
"""Disclosure for a required or named tool choice left with no translated tool."""


@dataclass(frozen=True)
class NativeTranslation:
    """What one translation adds to a provider request.

    Attributes:
        updates: Provider-request field updates in the order they are applied.
        disclosures: Ignored-parameter disclosures in the order they are owed.
    """

    updates: tuple[tuple[str, object], ...]
    disclosures: tuple[str, ...]


@dataclass(frozen=True)
class _Entry:
    """One remembered translation and the exact input objects it was built from.

    Attributes:
        inputs: The inputs, held so identity comparison stays valid.
        result: The translation built from them.
    """

    inputs: tuple[object, ...]
    result: NativeTranslation


class _Slot(threading.local):
    """Per-thread scope depth and the newest translation of the current admission.

    Attributes:
        depth: Nesting depth of :func:`admission_scope` on this thread.
        entry: The newest translation, or None outside a scope.
    """

    depth: int = 0
    entry: _Entry | None = None


_SLOT = _Slot()


def memo_enabled() -> bool:
    """Whether translations are reused inside an admission (``MEMO_ENV`` is not ``0``)."""
    return os.environ.get(MEMO_ENV, "").strip() != "0"


@contextlib.contextmanager
def admission_scope() -> Iterator[None]:
    """Reuse translations of one request within this block, and drop them when it ends.

    Scopes nest; the outermost exit clears the slot, so a long history is never
    held past the admission that translated it.

    Yields:
        None.
    """
    _SLOT.depth += 1
    try:
        yield
    finally:
        _SLOT.depth -= 1
        if _SLOT.depth == 0:
            _SLOT.entry = None


def native_translation(
    request: GatewayRequest,
    current_messages: Sequence[GatewayMessage],
    current_choice: object,
    *,
    history: bool,
) -> NativeTranslation:
    """Translate native tools and history for a foreign wire, reusing this admission's result.

    Args:
        request: The request being shaped.
        current_messages: Its messages after earlier shaping in the same pass.
        current_choice: Its tool choice after earlier shaping in the same pass.
        history: Whether the messages carry native history items.

    Returns:
        The provider-request updates and disclosures, identical to a fresh translation.
    """
    inputs = (
        request.messages,
        current_messages,
        request.tools,
        request.provider_native_tools,
        request.native_tool_translation,
        request.tool_choice,
        current_choice,
        history,
    )
    reuse = _SLOT.depth > 0 and memo_enabled()
    entry = _SLOT.entry
    if (
        reuse
        and entry is not None
        and all(held is given for held, given in zip(entry.inputs, inputs, strict=True))
    ):
        return entry.result
    result = _translate(request, current_messages, current_choice, history=history)
    if reuse:
        _SLOT.entry = _Entry(inputs=inputs, result=result)
    return result


def apply_native_translation(
    translation: NativeTranslation, provider_updates: dict[str, object], ignored: list[str]
) -> None:
    """Apply a translation to one shaping pass (a fresh reverse-map dict per pass).

    Args:
        translation: The translation to apply.
        provider_updates: The pass's provider-request updates, written in place.
        ignored: The pass's disclosures, extended in place without duplicates.
    """
    for name, value in translation.updates:
        provider_updates[name] = dict(value) if isinstance(value, dict) else value
    for disclosure in translation.disclosures:
        if disclosure not in ignored:
            ignored.append(disclosure)


def _translate(
    request: GatewayRequest,
    current_messages: Sequence[GatewayMessage],
    current_choice: object,
    *,
    history: bool,
) -> NativeTranslation:
    """The translation itself, in the order the shaping pass has always applied it."""
    updates: list[tuple[str, object]] = []
    disclosures: list[str] = []
    translation = translate_native_tools(request)
    native_mapping = translation.mapping
    if request.provider_native_tools:
        updates += [("tools", translation.tools), ("provider_native_tools", ())]
        if isinstance(current_choice, GatewayCustomToolChoice):
            updates.append(("tool_choice", translated_tool_choice(current_choice, native_mapping)))
        disclosures += translation.disclosures
        if not translation.tools and (
            request.tool_choice == "required"
            or isinstance(request.tool_choice, GatewayNamedToolChoice)
        ):
            updates.append(("tool_choice", None))
            disclosures.append(TOOL_CHOICE_CLEARED)
    if history:
        converted, history_disclosures = convert_native_history(
            current_messages,
            native_mapping,
            tool_search_name=gateway_tool_search_name(tool.name for tool in request.tools),
        )
        updates.append(("messages", converted))
        disclosures += history_disclosures
    if native_mapping:
        updates.append(("native_tool_translation", native_mapping.as_dict()))
    return NativeTranslation(updates=tuple(updates), disclosures=tuple(disclosures))
