"""Display-safe descriptions of failures caused by untrusted catalog artifacts.

A per-model catalog artifact (:mod:`exp.common.models.catalog_manifest`) is
untrusted input that can carry credentials anywhere, and the text describing
why one is refused reaches host NACK receipts and logs. Everything here names
an artifact-authored value only by a bounded content fingerprint and keeps a
validation error's location, type and a message that cannot quote the input.
"""

from __future__ import annotations

import enum
import functools
import hashlib
import types
import typing
from collections.abc import Collection, Mapping
from typing import Literal

from pydantic import BaseModel, ValidationError

JSON_INTEGER_REQUIRED = "json_integer_required"
"""The error type a manifest version field that is not a JSON integer raises."""

JSON_INTEGER_REQUIRED_DESCRIPTION = "manifest version fields must be integers"
"""Its fixed, value-free description (also what a refusal reports for it)."""

_NAMED_VALUES_LIMIT = 3
"""Most artifact-authored values one refusal detail describes before summarizing the rest."""


def fingerprint(value: str) -> str:
    """Describe one untrusted artifact string without echoing it.

    An artifact is untrusted input that can carry credentials, and refusal
    details reach host NACK receipts and logs, so an unvetted value is named
    only by a short content hash and its length (enough to correlate, never
    to recover the value, and bounded however long the input is).
    """
    digest = hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()[:12]
    return f"<sha256:{digest}, {len(value)} chars>"


def describe_values(values: Collection[str], trusted: Collection[str] = ()) -> str:
    """Name a bounded list of artifact values, echoing only ones the host already knows.

    Args:
        values: Untrusted values from an artifact, in display order.
        trusted: Values the host itself authored (its own manifest's model
            ids), which may be named verbatim.

    Returns:
        A display-safe, bounded, comma-separated description.
    """
    shown = [
        repr(value) if value in trusted else fingerprint(value)
        for value in list(values)[:_NAMED_VALUES_LIMIT]
    ]
    remaining = len(values) - len(shown)
    if remaining > 0:
        shown.append(f"and {remaining} more")
    return ", ".join(shown)


class ValueFreeError(ValueError):
    """A failure this module raises with an authored message that names no artifact value."""


_VALUE_FREE_ERROR_TYPES = frozenset(
    {
        "missing",
        "extra_forbidden",
        "frozen_field",
        "frozen_instance",
        "invalid_key",
        "model_type",
        "model_attributes_type",
        "dataclass_type",
        "dataclass_exact_type",
        "none_required",
        "greater_than",
        "greater_than_equal",
        "less_than",
        "less_than_equal",
        "multiple_of",
        "finite_number",
        "too_short",
        "too_long",
        "iterable_type",
        "string_type",
        "string_sub_type",
        "string_unicode",
        "string_too_short",
        "string_too_long",
        "string_pattern_mismatch",
        "string_not_ascii",
        "enum",
        "dict_type",
        "list_type",
        "tuple_type",
        "set_type",
        "set_item_not_hashable",
        "frozen_set_type",
        "bool_type",
        "bool_parsing",
        "int_type",
        "int_parsing",
        "int_parsing_size",
        "int_from_float",
        "float_type",
        "float_parsing",
        "bytes_type",
        "bytes_too_short",
        "bytes_too_long",
        "literal_error",
        "date_type",
        "time_type",
        "datetime_type",
        "timezone_naive",
        "timezone_aware",
        "is_instance_of",
        "is_subclass_of",
        "union_tag_not_found",
        "url_type",
        "url_too_long",
        "url_scheme",
        "uuid_type",
        "decimal_type",
        "decimal_parsing",
    }
)
"""Built-in pydantic error types whose message is fixed or names only schema facts.

Every other type keeps no message: a custom validator (``value_error``,
``assertion_error``, any ``PydanticCustomError`` type) can format artifact
values into its text, and several built-in types (``union_tag_invalid``, the
``*_parsing`` types carrying a parser ``error``, ``json_invalid``) quote part
of the input. Their entries are reported by location, type and the fixed
description in :data:`_FIXED_ERROR_DESCRIPTIONS`.
"""

_FIXED_ERROR_DESCRIPTIONS: Mapping[str, str] = {
    "value_error": "the value fails a validation rule",
    "assertion_error": "the value fails a validation assertion",
    "union_tag_invalid": "the discriminator names no known variant",
    "json_invalid": "the value is not valid JSON",
    JSON_INTEGER_REQUIRED: JSON_INTEGER_REQUIRED_DESCRIPTION,
}
"""Fixed descriptions for error types whose own message may quote the input."""

_DEFAULT_ERROR_DESCRIPTION = "the value is not valid"
"""The description of any error type neither allowlisted nor described above."""


@functools.cache
def _location_vocabulary(roots: tuple[type[BaseModel], ...]) -> frozenset[str]:
    """Location segments the reader itself defines: field names, aliases and type tags.

    A validation error's location also carries mapping keys (deployment
    aliases, connection names, pool ids), which an artifact authors, so any
    segment outside this vocabulary is fingerprinted rather than shown.
    """
    vocabulary: set[str] = {"[key]"}
    seen: set[object] = set()
    pending: list[object] = list(roots)
    while pending:
        annotation = pending.pop()
        if annotation in seen:
            continue
        seen.add(annotation)
        if isinstance(annotation, type) and issubclass(annotation, BaseModel):
            vocabulary.add(annotation.__name__)
            for name, field in annotation.model_fields.items():
                vocabulary.add(name)
                if field.alias:
                    vocabulary.add(field.alias)
                pending.append(field.annotation)
            continue
        if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
            vocabulary.update(str(member.value) for member in annotation)
            continue
        if isinstance(annotation, type):
            vocabulary.add(annotation.__name__)
            continue
        if isinstance(annotation, typing.TypeAliasType):
            pending.append(annotation.__value__)
            continue
        origin = typing.get_origin(annotation)
        if origin is typing.Annotated:
            # Only the annotated type; the metadata (constraints, validators) is not a type.
            pending.append(typing.get_args(annotation)[0])
            continue
        if origin is Literal:
            vocabulary.update(str(item) for item in typing.get_args(annotation))
            continue
        if origin is not None and origin is not types.UnionType:
            pending.append(origin)
        pending.extend(typing.get_args(annotation))
    return frozenset(vocabulary)


def _display_safe_location(
    location: tuple[str | int, ...], roots: tuple[type[BaseModel], ...]
) -> str:
    """Join a validation error's location, fingerprinting every artifact-authored key."""
    vocabulary = _location_vocabulary(roots)
    return ".".join(
        str(item) if isinstance(item, int) or item in vocabulary else fingerprint(item)
        for item in location
    )


def display_safe_error(error: Exception, roots: tuple[type[BaseModel], ...]) -> str:
    """Describe a parse or validation failure without echoing artifact-authored values.

    An artifact can carry credentials (connection headers, keys) anywhere, and
    this text reaches host NACK receipts and logs. For a pydantic
    ``ValidationError`` each error keeps its location (mapping keys an
    artifact authored are fingerprinted), its type, and its message only when
    that type's message cannot carry a value (:data:`_VALUE_FREE_ERROR_TYPES`);
    any other type, a custom validator's above all, gets a fixed description.
    ``input``, ``ctx`` and the documentation URL are never kept. Any other
    exception is named by type alone unless this module authored it
    value-free, since catalog normalization formats aliases into its errors.

    Args:
        error: The failure to describe.
        roots: The models the failing document was validated against; their
            field names, aliases and type tags are the location segments shown
            verbatim.

    Returns:
        A display-safe one-line description.
    """
    if isinstance(error, ValueFreeError):
        return str(error)
    if not isinstance(error, ValidationError):
        return f"{type(error).__name__} while building the catalog"
    parts = []
    for detail in error.errors(include_url=False, include_context=False, include_input=False):
        kind = detail["type"]
        message = (
            detail["msg"]
            if kind in _VALUE_FREE_ERROR_TYPES
            else _FIXED_ERROR_DESCRIPTIONS.get(kind, _DEFAULT_ERROR_DESCRIPTION)
        )
        location = _display_safe_location(tuple(detail["loc"]), roots) or "<root>"
        parts.append(f"{location}: {message} [{kind}]")
    return f"{error.error_count()} validation error(s) for {error.title}: " + "; ".join(parts)
