"""Tests for durable text canonicalization."""

from __future__ import annotations

import random

import pytest

from exp.common.core.text import normalize_durable_text


def _reference(value: str) -> str:
    """The original per-character loop, kept as the behavioral oracle."""
    normalized: list[str] = []
    index = 0
    while index < len(value):
        code_point = ord(value[index])
        if code_point == 0:
            normalized.append("�")
        elif 0xD800 <= code_point <= 0xDBFF:
            if index + 1 < len(value) and 0xDC00 <= (low := ord(value[index + 1])) <= 0xDFFF:
                normalized.append(chr(0x10000 + ((code_point - 0xD800) << 10) + (low - 0xDC00)))
                index += 1
            else:
                normalized.append("�")
        elif 0xDC00 <= code_point <= 0xDFFF:
            normalized.append("�")
        else:
            normalized.append(value[index])
        index += 1
    return "".join(normalized)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "plain ascii",
        "emoji \U0001f600 and accents é",
        "nul\x00inside",
        "😀 valid pair",
        "lone high \ud83d end",
        "lone low \ude00 end",
        "\ude00😀",
        "\ud83d😀",
        "trailing high\ud800",
        "existing � kept",
    ],
)
def test_matches_the_reference_loop(value: str) -> None:
    """Compare text normalization against the character-by-character reference."""
    assert normalize_durable_text(value) == _reference(value)


def test_matches_the_reference_loop_on_random_text() -> None:
    """Check normalization parity over randomized Unicode inputs."""
    rng = random.Random(1585)
    alphabet = ["a", "\x00", "\ud800", "\udbff", "\udc00", "\udfff", "\ud83d", "\ude00", "é", "�"]
    for _ in range(2000):
        value = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
        assert normalize_durable_text(value) == _reference(value)


def test_clean_text_is_returned_unchanged_without_a_copy() -> None:
    """Reuse the original object when the text is already valid."""
    value = "clean text \U0001f600" * 10
    assert normalize_durable_text(value) is value
