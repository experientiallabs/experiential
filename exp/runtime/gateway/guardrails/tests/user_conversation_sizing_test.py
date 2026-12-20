"""The excerpt sizing returns exactly what the plain binary search returned."""

from __future__ import annotations

import random
from dataclasses import dataclass

import pytest

from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
from exp.runtime.gateway.guardrails.user_conversation import (
    UserConversationWindow,
    render_user_turns,
)

# Characters whose rendering widens: JSON escapes, the translated line
# separators, multi-byte UTF-8 (2, 3 and 4 bytes) and plain ASCII.
_ALPHABET = 'a b c . , \n " \\ \t \x00 \x1f \u0085     é ß 中 文 🙂 𝄞'.split(" ") + [" "]


class _Oracle(UserConversationWindow):
    """The window with the excerpt search as it was: one render per halving."""

    def _largest_excerpt(self, excerpt, kept, ceiling):  # noqa: ANN001, ANN202
        low, high, best = 0, ceiling, None
        while low <= high:
            size = (low + high) // 2
            if self._fits((excerpt(size), *kept)):
                best, low = size, size + 1
            else:
                high = size - 1
        return best


@dataclass(frozen=True)
class _Capped(UserConversationWindow):
    """A subclass condition the base overflow cannot see (the hosted max_text_bytes)."""

    max_text_bytes: int = 0

    def _fits(self, turns: tuple[str, ...]) -> bool:
        return (
            super()._fits(turns) and len(render_user_turns(turns).encode()) <= self.max_text_bytes
        )


@dataclass(frozen=True)
class _CappedOracle(_Capped, _Oracle):
    pass


def _text(rng: random.Random, length: int) -> str:
    weights = [30 if c in "abc .," else 1 for c in _ALPHABET]
    return "".join(rng.choices(_ALPHABET, weights=weights, k=length))


def _request(rng: random.Random) -> GatewayRequest:
    messages: list[GatewayMessage] = []
    for _ in range(rng.randint(0, 12)):
        messages.append(GatewayMessage(role="user", content=_text(rng, rng.randint(0, 3000))))
        messages.append(GatewayMessage(role="assistant", content="ok"))
    messages.append(GatewayMessage(role="user", content=_text(rng, rng.randint(0, 40_000))))
    return GatewayRequest(surface=GatewayApiSurface.CHAT_COMPLETIONS, messages=tuple(messages))


def _kept(window: UserConversationWindow, request: GatewayRequest) -> object:
    try:
        return tuple(m.content for m in window.project_input(request).messages)
    except ValueError as error:
        return ("error", str(error))


@pytest.mark.parametrize("seed", range(40))
def test_the_kept_turns_are_byte_identical_to_the_binary_search(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(6):
        request = _request(rng)
        tokens = rng.choice([60, 200, 700, 1500, 4096, 9000])
        max_bytes = rng.choice([10**9, tokens * 2, tokens * 4])
        if not max_bytes >= 40:
            continue
        new = UserConversationWindow(tokens, max_bytes, "id")
        old = _Oracle(tokens, max_bytes, "id")
        assert _kept(new, request) == _kept(old, request)
        cap = rng.randint(64, tokens * 3)
        capped = _Capped(tokens, max_bytes, "id", max_text_bytes=cap)
        capped_old = _CappedOracle(tokens, max_bytes, "id", max_text_bytes=cap)
        assert _kept(capped, request) == _kept(capped_old, request)


def test_the_sizing_renders_about_half_as_often_as_the_binary_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Long current turns under a 4096-token budget: far fewer renders, same result."""
    from exp.runtime.gateway.guardrails import user_conversation

    counts: list[int] = []
    real = user_conversation.render_user_turns

    def counting(turns: tuple[str, ...]) -> str:
        counts.append(1)
        return real(turns)

    monkeypatch.setattr(user_conversation, "render_user_turns", counting)
    new = old = 0
    for seed in range(10):
        rng = random.Random(seed)
        request = GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=(GatewayMessage(role="user", content=_text(rng, 200_000)),),
        )
        counts.clear()
        UserConversationWindow(4096, 10**9, "id").project_input(request)
        new += len(counts)
        counts.clear()
        _Oracle(4096, 10**9, "id").project_input(request)
        old += len(counts)
    assert new * 1.8 <= old


_SNIPPETS = (
    'def handler(event):\n    return {"status": 200, "body": json.dumps(event)}\n',
    '{"path": "C:\\\\Users\\\\dev\\\\src\\\\main.rs", "line": 42, "msg": "bad \\"}\\""}',
    "\x1b[31merror\x1b[0m: cannot find value `x` in this scope\n  --> src/lib.rs:10:5\n",
    "tab\tseparated\tcolumns\r\nwith CRLF line endings\r\n",
    "用户报告说页面加载很慢，请检查数据库查询。\n",
    "Résumé — naïve café façade 🙂🚀 𝄞\u2028line separator\u2029paragraph\u0085next\n",
    "    assert payload == {'a': [1, 2, 3], 'b': None}  # trailing comment\n",
    "-----BEGIN DIFF-----\n- old\n+ new\n\\ No newline at end of file\n",
)


def _agent_text(rng: random.Random, length: int) -> str:
    parts: list[str] = []
    while sum(map(len, parts)) < length:
        parts.append(rng.choice(_SNIPPETS))
    return "".join(parts)[:length]


@pytest.mark.parametrize("seed", range(20))
def test_agent_shaped_sessions_keep_byte_identical_turns(seed: int) -> None:
    """Code, JSON, paths, ANSI output and mixed scripts, as coding agents send them."""
    rng = random.Random(1000 + seed)
    messages: list[GatewayMessage] = []
    for _ in range(rng.randint(1, 25)):
        messages.append(
            GatewayMessage(role="user", content=_agent_text(rng, rng.randint(0, 20_000)))
        )
        messages.append(GatewayMessage(role="assistant", content="done"))
    messages.append(GatewayMessage(role="user", content=_agent_text(rng, rng.randint(1, 200_000))))
    request = GatewayRequest(surface=GatewayApiSurface.CHAT_COMPLETIONS, messages=tuple(messages))
    for tokens in (4096, 30_000):
        new = UserConversationWindow(tokens, 4_000_000, "id")
        old = _Oracle(tokens, 4_000_000, "id")
        assert _kept(new, request) == _kept(old, request)
        cap = rng.randint(256, tokens * 3)
        assert _kept(_Capped(tokens, 4_000_000, "id", max_text_bytes=cap), request) == _kept(
            _CappedOracle(tokens, 4_000_000, "id", max_text_bytes=cap), request
        )
