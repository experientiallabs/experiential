"""Local preparation policies for credential removal and scoped pseudonyms."""

from __future__ import annotations

import json
import re
from typing import Literal, Self

from pydantic import JsonValue, field_validator, model_validator

from exp.common.core.artifacts import (
    SECRET_REDACTION_PLACEHOLDER,
    ContractModel,
    JsonObject,
    Sha256,
    canonical_json_bytes,
    redact_recorded_json,
    sha256_json,
)
from exp.common.traces.ingest.trace_extensions import REQUEST_TOOLS_KEY

type Category = Literal["email", "phone", "name", "order", "account", "ip", "address"]

# Structured keys can supply information absent from the text, for example
# a numeric order number. Match whole keys so protocol field names survive.
_FIELDS: dict[str, Category] = {
    "email": "email",
    "email_address": "email",
    "phone": "phone",
    "phone_number": "phone",
    "full_name": "name",
    "customer_name": "name",
    "first_name": "name",
    "last_name": "name",
    "order": "order",
    "order_id": "order",
    "order_number": "order",
    "account": "account",
    "account_id": "account",
    "account_number": "account",
    "ip": "ip",
    "ip_address": "ip",
    "address": "address",
    "street_address": "address",
}
_PATTERNS: dict[Category, re.Pattern[str]] = {
    "email": re.compile(r"(?<![\w.+%-])[\w.+%-]+@[\w-]+(?:\.[\w-]+)+"),
    "ip": re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?!\w|\.\d)"),
    "order": re.compile(
        r"(?i)\border(?:[ _-]?(?:id|number))?\s*[:#=]?\s*(?P<value>(?=[\w-]*\d)[\w-]+)\b"
    ),
    "account": re.compile(
        r"(?i)\baccount(?:[ _-]?(?:id|number))?\s*[:#=]?\s*(?P<value>(?=[\w-]*\d)[\w-]+)\b"
    ),
    "phone": re.compile(
        r"(?<![\w.-])(?:\+?\d{1,3}[-. ]?)?\(?\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}(?![\w-]|\.\d)"
    ),
    "name": re.compile(
        r"\b(?!(?:Mail|Email|Call|Contact|Refund|Pay|Send|Dear|Hi|Hello|Visit)\b)"
        r"[A-Z][a-z]{1,40}(?:[ '-][A-Z][a-z]{1,40}){1,3}\b(?![@+%-]|\.\w)"
    ),
    "address": re.compile(
        r"(?i)\b\d{1,6} (?:[\w.-]+ ){1,5}(?:street|st|road|rd|drive|dr|avenue|ave|lane|ln)\b"
    ),
}


_TOOL_DECLARATION_PATHS = frozenset(
    ("spans", None, "attributes", key, None)
    for key in (REQUEST_TOOLS_KEY, "gen_ai.tool.definitions")
)


class RedactionPolicy(ContractModel):
    """Select preparation transformations beyond mandatory credential removal.

    Attributes:
        mode: B for explicitly selected categories (default), C for automatic
            pseudonyms, D for removal of detected identifiers.
        categories: Additional categories for B, empty by default.
    """

    mode: Literal["B", "C", "D"] = "B"
    categories: tuple[Category, ...] = ()

    @field_validator("categories")
    @classmethod
    def _canonical(cls, values: tuple[Category, ...]) -> tuple[Category, ...]:
        """Make duplicate or reordered options equivalent."""
        return tuple(sorted(set(values)))

    @model_validator(mode="after")
    def _check_mode(self) -> Self:
        """Prevent accidental narrowing of an automatic policy."""
        if self.mode != "B" and self.categories:
            raise ValueError("use --redact categories only with redaction mode B")
        return self

    @property
    def effective_categories(self) -> tuple[Category, ...]:
        """Return every active category in deterministic detector order."""
        return tuple(key for key in _PATTERNS if self.mode != "B" or key in self.categories)


class CorpusRedactor:
    """Apply one deterministic policy to all inputs in a content-addressed corpus.

    Detection is heuristic. The scope separates pseudonyms between different
    input collections. Tokens support linkage within a corpus and must be
    treated as private evidence.
    """

    def __init__(self, policy: RedactionPolicy, scope: Sha256) -> None:
        """Bind a policy and source-collection digest without retaining original values."""
        self._mode = policy.mode
        self._categories = policy.effective_categories
        self._scope = scope

    def _replacement(self, category: Category, value: str) -> str:
        """Use the same opaque token for an exact category and value in this corpus."""
        if self._mode == "D":
            return SECRET_REDACTION_PLACEHOLDER
        digest = sha256_json([self._scope, category, value])
        return f"[{category.upper()}_{digest[:20]}]"

    def _text(self, value: str) -> tuple[str, int]:
        """Mask recognized spans once, preferring an earlier match on overlaps."""
        matches: list[tuple[int, int, Category]] = []
        for category in self._categories:
            for match in _PATTERNS[category].finditer(value):
                start, end = match.span("value" if match.lastgroup else 0)
                matches.append((start, end, category))
        if not matches:
            return value, 0
        parts: list[str] = []
        offset = count = 0
        for start, end, category in sorted(matches, key=lambda item: (item[0], -item[1])):
            if start < offset:
                continue
            parts.append(value[offset:start])
            parts.append(self._replacement(category, value[start:end]))
            count += 1
            offset = end
        parts.append(value[offset:])
        return "".join(parts), count

    def _scrub(
        self,
        value: JsonValue,
        category: Category | None = None,
        *,
        path: tuple[str | None, ...] = (),
        is_function: bool = False,
    ) -> tuple[JsonValue, int]:
        """Apply detectors to nested payloads, including JSON-encoded tool arguments.

        Args:
            value: JSON payload to scrub.
            category: Identifier category implied by the containing field.
            path: Position in the trace, with ``None`` marking a list element.
            is_function: Whether this object defines a function in the declared tools.

        Returns:
            Scrubbed payload and the number of replacements.

        Raises:
            ValueError: Redaction would merge two object keys.
        """
        if isinstance(value, dict):
            is_tool = path in _TOOL_DECLARATION_PATHS and value.get("type") == "function"
            result: JsonObject = {}
            count = 0
            for key, item in value.items():
                label, changes = self._text(key)
                if label in result or (label != key and label in value):
                    raise ValueError(
                        "redaction would merge object keys, review the selected categories"
                    )
                field = _FIELDS.get(key.casefold())
                if (
                    key == "name"
                    and not is_function
                    and not any(
                        k in value
                        for k in (
                            "role",
                            "arguments",
                            "parameters",
                            "input_schema",
                            "span_id",
                            "type",
                            "properties",
                        )
                    )
                ):
                    field = "name"
                result[label], changed = self._scrub(
                    item,
                    field,
                    path=(*path, key),
                    is_function=is_tool and key == "function",
                )
                count += changes + changed
            return result, count
        if isinstance(value, list):
            items: list[JsonValue] = []
            count = 0
            for child in value:
                cleaned, changed = self._scrub(child, category, path=(*path, None))
                items.append(cleaned)
                count += changed
            return items, count
        if value is None or isinstance(value, bool) or value == SECRET_REDACTION_PLACEHOLDER:
            return value, 0
        if category in self._categories and value != "":
            return self._replacement(category, str(value)), 1
        if not isinstance(value, str):
            return value, 0
        if value.lstrip().startswith(("{", "[")):
            try:
                decoded: JsonValue = json.loads(value)
            except (ValueError, RecursionError):
                decoded = None
            if isinstance(decoded, dict | list):
                clean, count = self._scrub(decoded, path=path)
                if count:
                    return canonical_json_bytes(clean).decode(), count
                return value, 0
        return self._text(value)

    def __call__(self, value: JsonValue) -> tuple[JsonValue, int]:
        """Apply the shared credential boundary first and count all replacements."""
        clean, credentials = redact_recorded_json(value)
        if not self._categories:
            return clean, credentials
        scrubbed, changes = self._scrub(clean)
        return scrubbed, credentials + changes
