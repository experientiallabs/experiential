"""Fit actor evidence against the selected SystemOne window, including the question bank."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from exp.common.core.artifacts import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    redact_recorded_json,
    sha256_json,
)
from exp.common.project.request_budget import validate_recorded_request
from exp.runtime.gateway.decisions_contracts import (
    MAX_DECISION_INPUT_BYTES,
    DecisionQuestion,
    DecisionRequest,
    NoulQuestion,
)
from exp.runtime.gateway.reservation_tokenizer import count_reservation_tokens
from exp.runtime.models.gateway import GatewayModel

# The gateway tokenizer and the decision provider can count the same text
# differently. Reserve room for that drift as well as the fixed protocol cost.
_TOKENIZER_MARGIN = 0.15
_DIGITS = re.compile(r"[0-9]{2,3}")
# Preserve both ends of the governing instructions when reducing an oversized action.
_MIN_ANCHOR_CHARS = 512


def _digit_overhead(text: str) -> int:
    """Budget for providers that tokenize decimal runs one digit at a time.

    The gateway BPE groups up to three digits per token. Long series of
    measurements can exceed the usual text margin on a different tokenizer.
    """
    return sum(len(group) - 1 for group in _DIGITS.findall(text))


@dataclass(frozen=True, slots=True)
class Packet:
    """One fully specified decision call with no retained source references.

    Attributes:
        data: Sanitized state sent with the questions.
        digest: Exact input identity for receipts and offline reconstruction.
        shortened: Whether evidence was reduced for context capacity.
    """

    data: JsonObject
    digest: str
    shortened: bool


class Window:
    """Reuse the exact prompt overhead across all calls for one pinned question bank."""

    def __init__(self, model: GatewayModel, alias: str, questions: dict[str, str]) -> None:
        """Reserve the model's framing allowance, complete questions and wire structure."""
        bank: dict[str, DecisionQuestion] = {
            key: NoulQuestion(instructions=value) for key, value in questions.items()
        }
        body = DecisionRequest(state={}, questions=bank).provider_body(alias)
        encoded = canonical_json_bytes(body)
        self._decision_questions = bank
        self.questions = questions
        self._bank = sha256_json(questions)
        framing = model.tariff(len(bank)).input_framing_tokens
        reserve = max(framing, math.ceil(model.context_tokens * _TOKENIZER_MARGIN))
        remaining = model.context_tokens - count_reservation_tokens(encoded.decode())
        self._tokens = remaining - reserve
        self._numeric_tokens = remaining - framing
        if self._tokens <= 0:
            raise ValueError("Actor questions exceed capacity. Choose a larger decision model.")

    def fits(self, data: JsonObject) -> bool:
        """Check encoded size and BPE tokens, leaving margin for JSON boundaries."""
        # The gateway counts the complete decision including separators and defaults.
        try:
            DecisionRequest(state=data, questions=self._decision_questions)
        except ValueError:
            return False
        # A provider can expand nested records and tag arrays into prompt
        # text. Budget for the formatted state, keeping the wire data intact.
        text = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        tokens = count_reservation_tokens(text)
        if tokens > self._tokens:
            return False
        return (
            tokens * 3 <= self._numeric_tokens
            or tokens + _digit_overhead(text) <= self._numeric_tokens
        )

    def intact(self, data: JsonObject, *, shortened: bool = False) -> Packet | None:
        """Validate the exact evidence, returning None only for an oversized payload.

        An unsafe recording raises ValueError before any result substitution.
        """
        validate_recorded_request(data)
        if not self.fits(data):
            return None
        return Packet(data, sha256_json([self._bank, data]), shortened)

    def fit_action(self, data: JsonObject) -> Packet | None:
        """Bound one selected action. Request timelines never use field clipping."""
        try:
            if packet := self.intact(data):
                return packet
            best = _clip_fields(data, 0)
            if not self.fits(best):
                return None
            lo, hi = 0, min(MAX_DECISION_INPUT_BYTES, 8 * self._tokens)
            while lo < hi:
                limit = (lo + hi + 1) // 2
                candidate = _clip_fields(data, limit)
                if self.fits(candidate):
                    lo = limit
                    best = candidate
                else:
                    hi = limit - 1
            cleaned, changes = redact_recorded_json(best)
            if not isinstance(cleaned, dict):
                return None
            if changes:
                cleaned["redacted"] = True
            return self.intact(cleaned, shortened=True)
        except (ValueError, RecursionError, OverflowError):
            return None


def reference_excerpt(value: JsonValue) -> JsonValue:
    """Bound cross-action references so a large diagnostic cannot fill the window again."""
    return _clip(value, 1024, "references")


def _clip_fields(data: JsonObject, limit: int) -> JsonObject:
    """Apply a field budget without changing the recorded request."""
    result: JsonObject = {"shortened": True}
    for key, value in data.items():
        size = limit
        if key in {"objective", "instructions"}:
            size = max(size, _MIN_ANCHOR_CHARS)
        result[key] = _clip(value, size, key)
    return result


def _clip(value: JsonValue, limit: int, key: str) -> JsonValue:
    """Shorten complete payload fields without breaking the outer trajectory schema."""
    if key in {
        "arguments",
        "result",
        "references",
        "previous_observations",
        "schema",
        "instructions",
        "objective",
        "description",
    }:
        text = value if isinstance(value, str) else canonical_json_bytes(value).decode()
        if len(text) <= limit:
            return value
        half = limit // 2
        if not half:
            return "[omitted]"
        if isinstance(value, str) and not text.lstrip().startswith(("{", "[")):
            return text[:half] + " [omitted] " + text[-half:]
        # Never join unrelated JSON fragments into what could look like
        # one record with duplicate keys or a changed field assignment.
        return {
            "beginning": text[:half],
            "omitted_characters": len(text) - 2 * half,
            "end": text[-half:],
        }
    if isinstance(value, list):
        return [_clip(v, limit, key) for v in value]
    if isinstance(value, dict):
        return {k: _clip(v, limit, k) for k, v in value.items()}
    return value
