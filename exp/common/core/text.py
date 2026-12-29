"""Text canonicalization for UTF-8 files, transports, and durable JSON stores."""

from __future__ import annotations

import re

_REPLACEMENT_CHARACTER = "\N{REPLACEMENT CHARACTER}"
# Any code point that needs rewriting: NUL or any UTF-16 surrogate half.
_EXCEPTIONAL = re.compile("[\x00\ud800-\udfff]")
# Alternation order matters: a valid pair is matched before a lone half, so a
# high surrogate followed by a low one folds instead of becoming two U+FFFD.
_REWRITE = re.compile("\x00|[\ud800-\udbff][\udc00-\udfff]|[\ud800-\udfff]")


def _rewrite(match: re.Match[str]) -> str:
    """Decode a surrogate pair or substitute one replacement character for an isolated half."""
    text = match.group(0)
    if len(text) == 2:
        return chr(0x10000 + ((ord(text[0]) - 0xD800) << 10) + (ord(text[1]) - 0xDC00))
    return _REPLACEMENT_CHARACTER


def normalize_durable_text(value: str) -> str:
    """Replace code points that cannot safely cross every EXP persistence boundary.

    PostgreSQL JSONB rejects embedded NULs and lone UTF-16 surrogates; UTF-8 filesystem and HTTP
    clients reject surrogates as well. A valid surrogate pair is folded into its Unicode scalar.

    Returns ``value`` itself when nothing needs replacing. Both passes are
    regex scans in C: the earlier per-character Python loop walked every
    string of a dirty capture document (about 250 ms per megabyte, on the
    admission path, under the GIL).
    """
    if _EXCEPTIONAL.search(value) is None:
        return value
    return _REWRITE.sub(_rewrite, value)
