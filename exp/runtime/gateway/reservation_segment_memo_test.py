# Copyright (c) 2026 Experiential Labs. All rights reserved.

"""Tests for the exact, digest-keyed reservation segment memo."""

from __future__ import annotations

import base64
import gc
import json
import random
from pathlib import Path

import pytest

from exp.runtime.gateway import reservation_segment_memo
from exp.runtime.gateway.reservation_segment_memo import (
    SEGMENT_MEMO_ENV,
    SegmentCountMemo,
    count_exact,
    segment_memo_enabled,
    segments,
)
from exp.runtime.gateway.reservation_tokenizer import (
    count_reservation_tokens,
    reservation_token_bound,
)


def _adversarial_texts(rng: random.Random) -> list[str]:
    """Texts built to break additivity if a cut ever lands inside a pre-token."""
    alphabet = [
        "a", "Z", "é", "ß", "深", "度", "学", "习", "😀", "👩‍💻", "́", " ", "  ", "\t",
        "\n", "\r\n", "\n\n", "'s", "'LL", "0", "123", "4567", "{", "}", "\":", ",", "//",
        "\\n", "=", "+/", "\ud800",
    ]  # fmt: skip
    texts = [
        "".join(rng.choice(alphabet) for _ in range(rng.randint(2_000, 9_000))) for _ in range(40)
    ]
    # Dense resets of every flavor next to whitespace runs and punctuation.
    starts = ["a", " a", "\ta", "1a", "é", "深", "", " "]
    texts.append("\n".join(rng.choice(starts) for _ in range(6_000)))
    texts.append(base64.b64encode(rng.randbytes(30_000)).decode())  # no newline at all
    texts.append("x" * 20_000 + "\n" + "y" * 20_000)
    texts.append("\n" * 5_000 + "a" + " \n" * 5_000)
    return texts


def _real_texts() -> list[str]:
    """Source code and JSON from this repository, joined the way the counter joins chunks."""
    root = Path(__file__).resolve().parents[2]
    files = sorted(root.rglob("*.py"))[:120]
    code = "\n".join(path.read_text(encoding="utf-8") for path in files)
    payload = json.dumps(
        [
            {"role": "tool", "content": path.read_text(encoding="utf-8")[:4_000]}
            for path in files[:60]
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return [code, payload, code[: len(code) // 3] + "\n" + payload]


@pytest.mark.parametrize("size", [64, 257, 1_024, 4_096])
def test_segment_counts_sum_to_the_full_count(size: int) -> None:
    """Additivity at resets: the memo's sum equals one encode of the whole text."""
    rng = random.Random(size)
    for text in _adversarial_texts(rng) + _real_texts():
        pieces = list(segments(text, size))
        assert "".join(pieces) == text
        full = count_reservation_tokens(text)
        assert sum(count_reservation_tokens(piece) for piece in pieces) == full
        memo = SegmentCountMemo()
        assert memo.count(text, count_reservation_tokens, size) == count_reservation_tokens(text)
        # A second count of the same text is all hits and still exact.
        hits_before = memo.hits
        assert memo.count(text, count_reservation_tokens, size) == count_reservation_tokens(text)
        assert memo.hits - hits_before == len(pieces)


def test_a_growing_conversation_reuses_its_unchanged_prefix() -> None:
    """Appending a turn re-encodes only the tail segments."""
    base = _real_texts()[0]
    memo = SegmentCountMemo()
    memo.count(base, count_reservation_tokens, 4_096)
    misses = memo.misses
    grown = base + "\nassistant turn with new text " * 40
    assert memo.count(grown, count_reservation_tokens, 4_096) == count_reservation_tokens(grown)
    assert memo.misses - misses <= 2
    assert memo.hits >= len(list(segments(base, 4_096))) - 1


def test_memo_holds_only_digests_and_integers() -> None:
    """No prompt text is retained: every key is a 32-byte digest, every value an int pair."""
    marker = "secret prompt text\n" * 2_000
    memo = SegmentCountMemo()
    memo.count(marker, count_reservation_tokens, 1_024)
    for key, (tokens, stamped) in memo._entries.items():
        assert isinstance(key, bytes) and len(key) == 32
        assert isinstance(tokens, int) and isinstance(stamped, float)
    del marker
    gc.collect()
    assert not any(isinstance(item, str) for item in gc.get_referents(memo._entries))


def test_entry_bound_evicts_the_oldest() -> None:
    """Past the entry bound the oldest digests leave first."""
    memo = SegmentCountMemo(max_entries=5)
    text = "\n".join(f"line{i} " + "w" * 60 for i in range(200))
    assert memo.count(text, count_reservation_tokens, 128) == count_reservation_tokens(text)
    assert len(memo) == 5
    first = next(segments(text, 128))
    misses = memo.misses
    memo.count(first, count_reservation_tokens, 128)
    assert memo.misses == misses + 1


def test_age_bound_recounts_and_drops_old_entries() -> None:
    """An entry older than the age bound is dropped and recounted."""
    now = [0.0]
    memo = SegmentCountMemo(max_age_seconds=10.0, clock=lambda: now[0])
    text = "\n".join(f"line{i} " + "w" * 60 for i in range(50))
    memo.count(text, count_reservation_tokens, 256)
    entries = len(memo)
    now[0] = 11.0
    memo.count("short", count_reservation_tokens, 256)
    assert len(memo) == 1  # the old entries left; only the new one remains
    misses = memo.misses
    assert memo.count(text, count_reservation_tokens, 256) == count_reservation_tokens(text)
    assert memo.misses - misses == entries


def test_switch_ships_off_and_reads_on_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """The memo is off unless the operator turns it on."""
    assert not segment_memo_enabled({})
    assert not segment_memo_enabled({SEGMENT_MEMO_ENV: "0"})
    assert segment_memo_enabled({SEGMENT_MEMO_ENV: " On "})
    memo = SegmentCountMemo()
    monkeypatch.setattr(reservation_segment_memo, "SEGMENT_MEMO", memo)
    text = _real_texts()[0]
    monkeypatch.delenv(SEGMENT_MEMO_ENV, raising=False)
    assert count_exact(text, count_reservation_tokens) == count_reservation_tokens(text)
    assert len(memo) == 0
    monkeypatch.setenv(SEGMENT_MEMO_ENV, "1")
    assert count_exact(text, count_reservation_tokens) == count_reservation_tokens(text)
    assert len(memo) > 0


def test_bound_is_unchanged_with_the_memo_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reservation bound is the same number with the switch on or off."""
    text = _real_texts()[2]
    monkeypatch.delenv(SEGMENT_MEMO_ENV, raising=False)
    off = [reservation_token_bound(text, exact_characters=w) for w in (len(text), len(text) // 2)]
    monkeypatch.setenv(SEGMENT_MEMO_ENV, "1")
    monkeypatch.setattr(reservation_segment_memo, "SEGMENT_MEMO", SegmentCountMemo())
    on = [reservation_token_bound(text, exact_characters=w) for w in (len(text), len(text) // 2)]
    assert on == off
