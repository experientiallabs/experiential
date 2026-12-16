# Copyright (c) 2026 Experiential Labs. All rights reserved.

"""Exact reservation counts for long prompts, reused segment by segment across requests.

A coding-agent session resends its whole conversation on every turn, so the
reservation tokenizer re-encodes an unchanged prefix of hundreds of kilobytes
per request. This module cuts the counted text into segments at
pre-tokenization resets (a newline directly followed by a letter; see
:func:`exp.runtime.gateway.reservation_tokenizer.reservation_token_bound` for
why no o200k pre-token spans one), so the BPE count of the whole is exactly
the sum of the segment counts. Segment boundaries depend only on the text
before them, so a session's unchanged prefix reproduces the same segments on
its next turn, and each segment's count is remembered under the SHA-256 of its
UTF-8 bytes. Hashing a segment costs about one sixtieth of encoding it.

The memo holds digests and integers only, never prompt text. It is bounded in
entries (:data:`SEGMENT_MEMO_MAX_ENTRIES`, least recently used evicted first)
and in age (:data:`SEGMENT_MEMO_MAX_AGE_SECONDS`), and the operator switch
:data:`SEGMENT_MEMO_ENV` turns it on (it ships off). With the switch off, or
for text shorter than two segments, the count is a single encode exactly as
before. Either way the result is identical: the memo changes cost, never the
number.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping

SEGMENT_MEMO_ENV = "EXP_GATEWAY_RESERVATION_SEGMENT_MEMO"
"""Operator switch: ``1``/``true``/``on``/``yes`` counts long prompts through the memo."""

SEGMENT_CHARACTERS = 1 << 16
"""Target segment length. A segment ends at the last reset at or before this many
characters past its start; with no reset in reach it runs to the end of the text."""

SEGMENT_MEMO_MAX_ENTRIES = 32_768
"""Remembered segments per process (about 2 GB of prompt text at the target length,
held as a 32-byte digest and an integer each, a few megabytes in all)."""

SEGMENT_MEMO_MAX_AGE_SECONDS = 600.0
"""A remembered count older than this is recounted (and re-remembered)."""

_RESET_SEARCH_NEWLINES = 4_096
"""Newlines inspected backwards from a segment's far edge for a reset point."""

_ON_VALUES = frozenset({"1", "true", "on", "yes"})


def segment_memo_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Whether the operator turned the segment memo on for this process.

    Args:
        environ: The environment to read; ``None`` reads ``os.environ``.

    Returns:
        True when :data:`SEGMENT_MEMO_ENV` holds an on value.
    """
    raw = (os.environ if environ is None else environ).get(SEGMENT_MEMO_ENV, "")
    return raw.strip().lower() in _ON_VALUES


def segments(text: str, size: int = SEGMENT_CHARACTERS) -> Iterator[str]:
    """Yield ``text`` cut at pre-tokenization resets into pieces of about ``size``.

    Every cut is an index ``i`` with ``text[i - 1] == "\\n"`` and ``text[i]`` a
    letter, so the BPE counts of the pieces sum to the count of ``text``. A cut
    is the last such index in ``(start, start + size]``; with none there the
    rest of the text is one piece. Each boundary depends only on the text
    before it, so two texts sharing a prefix share its leading pieces.
    """
    start = 0
    while len(text) - start > size:
        cut = _last_reset(text, start, start + size)
        if cut <= start:
            break
        yield text[start:cut]
        start = cut
    if start < len(text):
        yield text[start:]


def _last_reset(text: str, start: int, limit: int) -> int:
    """Return the largest reset index in ``(start, limit]``, or ``start`` when none is near."""
    end = limit
    for _ in range(_RESET_SEARCH_NEWLINES):
        newline = text.rfind("\n", start, end)
        if newline < 0:
            return start
        if text[newline + 1].isalpha():
            return newline + 1
        end = newline
    return start


class SegmentCountMemo:
    """Bounded map from segment digest to its exact BPE count, safe across threads.

    Only digests and integers are held, in insertion order (a hit does not
    refresh an entry), so the oldest entry is always first: every count first
    drops entries older than ``max_age_seconds``, and an insert past
    ``max_entries`` drops the oldest. Hit and miss totals feed the gateway
    metrics snapshot.
    """

    def __init__(
        self,
        *,
        max_entries: int = SEGMENT_MEMO_MAX_ENTRIES,
        max_age_seconds: float = SEGMENT_MEMO_MAX_AGE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Start empty with the given bounds."""
        self._max_entries = max_entries
        self._max_age = max_age_seconds
        self._clock = clock
        self._entries: OrderedDict[bytes, tuple[int, float]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        """Remembered segments, expired ones included until the next count drops them."""
        return len(self._entries)

    def count(
        self, text: str, counter: Callable[[str], int], size: int = SEGMENT_CHARACTERS
    ) -> int:
        """Return ``counter(text)``, computed as the sum of remembered segment counts.

        Args:
            text: The text to count.
            counter: The exact BPE counter for one piece of text (it runs with
                the GIL released, so it is never called under the memo lock).
            size: Target segment length.

        Returns:
            Exactly ``counter(text)``.
        """
        self._expire()
        total = 0
        for piece in segments(text, size):
            key = hashlib.sha256(piece.encode("utf-8", "surrogatepass")).digest()
            remembered = self._lookup(key)
            if remembered is None:
                remembered = counter(piece)
                self._remember(key, remembered)
            total += remembered
        return total

    def _lookup(self, key: bytes) -> int | None:
        """The remembered count under ``key`` when fresh, counting the hit or miss."""
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and now - entry[1] <= self._max_age:
                self.hits += 1
                return entry[0]
            if entry is not None:
                del self._entries[key]
            self.misses += 1
            return None

    def _remember(self, key: bytes, tokens: int) -> None:
        """Keep ``tokens`` under ``key``, evicting past the entry bound."""
        now = self._clock()
        with self._lock:
            self._entries.pop(key, None)
            self._entries[key] = (tokens, now)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def _expire(self) -> None:
        """Drop every entry older than the age bound (they are all at the front)."""
        cutoff = self._clock() - self._max_age
        with self._lock:
            while self._entries:
                key, (_, stamped) = next(iter(self._entries.items()))
                if stamped >= cutoff:
                    break
                del self._entries[key]

    def counters(self) -> tuple[int, int]:
        """Return the (hits, misses) totals since process start."""
        with self._lock:
            return self.hits, self.misses


SEGMENT_MEMO = SegmentCountMemo()
"""The process-wide memo the reservation tokenizer counts long prompts through."""


def count_exact(text: str, counter: Callable[[str], int]) -> int:
    """Return ``counter(text)``, through :data:`SEGMENT_MEMO` when the switch is on.

    Text of at most two segments is counted directly: a single encode is as
    cheap as hashing it, and nothing is remembered.
    """
    if len(text) <= 2 * SEGMENT_CHARACTERS or not segment_memo_enabled():
        return counter(text)
    return SEGMENT_MEMO.count(text, counter)
