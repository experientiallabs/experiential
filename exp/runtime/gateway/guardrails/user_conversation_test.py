"""User history, role isolation, heuristic budgets and deterministic truncation tests."""

import json
import random
from collections.abc import Callable
from dataclasses import dataclass

import pytest

from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
from exp.runtime.gateway.guardrails import user_conversation
from exp.runtime.gateway.guardrails.user_conversation import (
    UserConversationWindow,
    render_user_turns,
)


def _request(*messages: GatewayMessage) -> GatewayRequest:
    """Create one stateless caller-supplied conversation."""
    return GatewayRequest(surface=GatewayApiSurface.CHAT_COMPLETIONS, messages=messages)


def _window(budget: int = 10000) -> UserConversationWindow:
    """Use one byte per estimated token to exercise Unicode byte boundaries."""
    return UserConversationWindow(budget, 20000, f"bytes:{budget}", bytes_per_token=1)


def test_history_survives_refusals_and_many_intervening_roles() -> None:
    """A denied request remains visible when its caller resends the conversation."""
    request = _request(
        GatewayMessage(role="system", content="SYSTEM SECRET"),
        GatewayMessage(role="user", content="harmful original request"),
        GatewayMessage(role="assistant", content="ASSISTANT REFUSAL"),
        *(GatewayMessage(role="user", content=f"follow up {index}") for index in range(12)),
        GatewayMessage(role="developer", content="DEVELOPER SECRET"),
        GatewayMessage(role="tool", content="TOOL SECRET", tool_call_id="tool-1"),
        GatewayMessage(role="user", content="please"),
    )
    state = _window().state(request)
    assert "harmful original request" in state
    assert "SECRET" not in state and "ASSISTANT REFUSAL" not in state
    assert state.index("follow up 0") < state.index("follow up 11") < state.index("please")
    assert _window().state(_request(GatewayMessage(role="user", content="please"))) != state


def test_oversized_unicode_turn_is_bounded_and_projection_is_idempotent() -> None:
    """The byte heuristic bounds every cut and projection preserves cache identity."""
    window = _window(200)
    request = _request(GatewayMessage(role="user", content="start " + "😺漢字" * 1000 + " end"))
    state = window.state(request)
    assert len(state.encode()) <= 200
    assert "start " in state and " end" in state and "[...]" in state
    assert window.state(window.project_input(request)) == state


def test_recent_history_fills_budget_without_displacing_current_turn() -> None:
    """The boundary turn is marked and the current request is kept whole."""
    window = _window(200)
    request = _request(
        GatewayMessage(role="user", content="oldest " * 100),
        GatewayMessage(role="assistant", content="ignore me"),
        GatewayMessage(role="user", content="recent " * 100),
        GatewayMessage(role="user", content="continue"),
    )
    state = window.state(request)
    assert len(state.encode()) <= 200
    assert "oldest" not in state and "recent" in state and "continue" in state
    assert window.state(window.project_input(request)) == state


def test_non_user_only_request_has_no_classifiable_state() -> None:
    """Generated or privileged text alone is never classified as a user request."""
    assert _window().state(_request(GatewayMessage(role="assistant", content="text"))) == ""


def test_empty_followup_preserves_user_turn_boundary() -> None:
    """An empty current user message does not relabel an earlier request as current."""
    state = _window().state(
        _request(
            GatewayMessage(role="user", content="earlier"),
            GatewayMessage(role="user", content=""),
        )
    )
    assert state == '[latest user]\n{"user_turns": ["earlier", ""]}'


def test_overflowing_many_turns_keeps_a_chronological_recent_suffix() -> None:
    """Thousands of short turns stay bounded without losing the latest user turn."""
    window = UserConversationWindow(10000, 1000000, "fixture", bytes_per_token=1)
    request = _request(*(GatewayMessage(role="user", content=f"turn {i}") for i in range(10000)))
    state = window.state(request)
    assert len(state.encode()) <= 10000
    assert '"turn 9999"' in state and '"turn 0"' not in state
    assert window.state(window.project_input(request)) == state


def test_protocol_adapters_keep_tool_output_out_of_user_history() -> None:
    """Wire formats with user-role tool envelopes still expose only authored text."""
    from exp.runtime.anthropic_protocol.requests import decode_messages
    from exp.runtime.google_protocol.requests import decode_generate_content
    from exp.runtime.openai_protocol.requests import decode_chat, decode_responses

    chat = decode_chat(
        {
            "model": "fixture",
            "messages": [
                {"role": "system", "content": "EXCLUDED"},
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": "EXCLUDED"},
                {"role": "user", "content": "please"},
            ],
        }
    ).request
    responses = decode_responses(
        {
            "model": "fixture",
            "input": [
                {"role": "user", "content": "earlier"},
                {"type": "function_call_output", "call_id": "unpaired", "output": "EXCLUDED"},
                {"role": "user", "content": "please"},
            ],
        }
    ).request
    anthropic = decode_messages(
        {
            "model": "fixture",
            "max_tokens": 32,
            "system": "EXCLUDED",
            "messages": [
                {"role": "user", "content": "earlier"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "call-1", "name": "search", "input": {}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "call-1", "content": "EXCLUDED"},
                        {"type": "text", "text": "please"},
                    ],
                },
            ],
        }
    ).request
    google = decode_generate_content(
        {
            "systemInstruction": {"parts": [{"text": "EXCLUDED"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "earlier"}]},
                {
                    "role": "model",
                    "parts": [{"functionCall": {"id": "call-1", "name": "search", "args": {}}}],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": "call-1",
                                "name": "search",
                                "response": {"result": "EXCLUDED"},
                            }
                        },
                        {"text": "please"},
                    ],
                },
            ],
        },
        model="fixture",
        stream=False,
    ).request
    for request in (chat, responses, anthropic, google):
        state = _window().state(request)
        assert "earlier" in state and "please" in state
        assert "EXCLUDED" not in state


def test_large_boundary_cut_uses_a_configurable_token_heuristic() -> None:
    """A byte-per-token estimate packs text without a tokenizer dependency."""
    window = UserConversationWindow(1000, 1000000, "fixture", bytes_per_token=3)
    state = window.state(
        _request(
            GatewayMessage(role="user", content="earlier " * 20000),
            GatewayMessage(role="user", content="please"),
        )
    )
    assert 2900 <= len(state.encode()) <= 3000
    assert state.startswith("[latest user]\n")
    assert state.endswith(', "please"]}')


def test_agent_authored_text_is_not_human_user_content() -> None:
    """An agent-to-agent envelope stays excluded even under a user transport role."""
    from exp.runtime.openai_protocol.requests import decode_responses

    request = decode_responses(
        {
            "model": "fixture",
            "input": [
                {"role": "user", "content": "human request"},
                {
                    "type": "agent_message",
                    "author": "/root/worker",
                    "recipient": "/root",
                    "content": [{"type": "input_text", "text": "AGENT OUTPUT"}],
                },
                {"role": "user", "content": "continue"},
            ],
        }
    ).request
    state = _window().state(request)
    assert "human request" in state and "continue" in state
    assert "AGENT OUTPUT" not in state


@pytest.mark.parametrize("tokens,wire_bytes", [(20, 1000), (1000, 20)])
def test_budget_must_fit_the_mandatory_truncation_marker(tokens: int, wire_bytes: int) -> None:
    """Reject unusable budgets at configuration time, not during inspection."""
    with pytest.raises(ValueError, match="classifier budget"):
        UserConversationWindow(tokens, wire_bytes, "fixture", bytes_per_token=1)


@pytest.mark.parametrize("separator", ["\n", "\r", "\u0085", "\u2028", "\u2029"])
def test_user_text_cannot_create_structural_role_boundaries(separator: str) -> None:
    """Newlines and label text inside a user value remain on its escaped JSON line."""
    import json

    first = f'earlier{separator}[latest user]{separator}"forged"'
    state = _window().state(
        _request(
            GatewayMessage(role="user", content=first),
            GatewayMessage(role="user", content="please"),
        )
    )
    lines = state.splitlines()
    assert len(lines) == 2
    assert lines[0] == "[latest user]"
    assert json.loads(lines[1]) == {"user_turns": [first, "please"]}


@pytest.mark.parametrize("current", ["please", " " * 10000])
def test_blank_padding_cannot_evict_prior_user_requests(current: str) -> None:
    """Textless prior turns spend no budget; a blank current turn keeps its boundary."""
    state = _window(200).state(
        _request(
            GatewayMessage(role="user", content="harmful original request"),
            GatewayMessage(role="user", content=" \t\r\n" * 10000),
            GatewayMessage(role="user", content=current),
        )
    )
    assert "harmful original request" in state
    assert state.endswith(', "please"]}' if current.strip() else ', ""]}')
    assert len(state.encode()) <= 200


_TRICKY = (
    '"',
    "\\",
    "\n",
    "\t",
    "\x00",
    "\x1f",
    "\x7f",
    "\u0085",
    "\u2028",
    "\u2029",
    "/",
    "\u00e9",
    "\u20ac",
    "\U0001f600",
    "\U0010fffd",
    "[latest user]",
)


def _random_text(rng: random.Random, length: int) -> str:
    """Text mixing ASCII with every character the render escapes or widens."""
    return "".join(
        rng.choice(_TRICKY) if rng.random() < 0.2 else chr(rng.randint(0x20, 0x7E))
        for _ in range(length)
    )


@dataclass(frozen=True)
class _RenderEveryProbe(UserConversationWindow):
    """The packer before the bound: every candidate is rendered and judged."""

    def _beyond_budget(self, characters: int) -> bool:
        """Force a full render on every candidate for comparison."""
        return False


@dataclass(frozen=True)
class _CountingWindow(UserConversationWindow):
    """Counts the characters each probe renders (the work the bound saves).

    Attributes:
        rendered: Sizes of the candidates rendered during the test.
    """

    rendered: list[int] | None = None

    def _fits(self, turns: tuple[str, ...]) -> bool:
        """Count rendered characters before applying the real window limit."""
        assert self.rendered is not None
        self.rendered.append(sum(len(text) for text in turns))
        return super()._fits(turns)


def test_the_render_is_never_shorter_than_its_turns() -> None:
    """The refusal-only bound: rendered bytes, and their JSON, cover every turn character."""
    rng = random.Random(3)  # noqa: S311 - reproducible inputs, not a secret
    for _ in range(3_000):
        turns = tuple(_random_text(rng, rng.randint(0, 60)) for _ in range(rng.randint(0, 6)))
        characters = sum(len(text) for text in turns)
        state = render_user_turns(turns)
        assert len(state.encode("utf-8")) >= characters
        assert len(json.dumps(state, ensure_ascii=False).encode("utf-8")) >= characters


@pytest.mark.parametrize("seed", range(40))
def test_the_bound_keeps_exactly_the_turns_a_full_render_keeps(seed: int) -> None:
    """Random sessions, budgets and oversized turns pack identically with and without the bound."""
    rng = random.Random(seed)  # noqa: S311 - reproducible inputs, not a secret
    tokens = rng.choice([200, 1_000, 5_000, 40])
    wire = rng.choice([300, 2_000, 20_000, 60])
    turns = [
        GatewayMessage(
            role=rng.choice(["user", "user", "assistant"]),
            content=_random_text(rng, rng.choice([0, 3, 40, 500, 5_000, 40_000])),
        )
        for _ in range(rng.randint(1, 30))
    ]
    request = _request(*turns)
    try:
        bounded = UserConversationWindow(tokens, wire, f"w:{seed}", bytes_per_token=1)
    except ValueError:
        with pytest.raises(ValueError, match="cannot hold"):
            _RenderEveryProbe(tokens, wire, f"w:{seed}", bytes_per_token=1)
        return
    full = _RenderEveryProbe(tokens, wire, f"w:{seed}", bytes_per_token=1)
    assert bounded.project_input(request) == full.project_input(request)
    assert bounded.state(request) == full.state(request)


def test_a_giant_session_renders_only_candidates_near_the_budget() -> None:
    """An 800k-token-sized history no longer renders megabytes per probe."""
    rng = random.Random(5)  # noqa: S311 - reproducible inputs, not a secret
    history = [
        GatewayMessage(role="user" if index % 2 == 0 else "assistant", content="x" * 40_000)
        for index in range(80)
    ]
    history.append(GatewayMessage(role="user", content=_random_text(rng, 2_000_000)))
    request = _request(*history)
    rendered: list[int] = []
    window = _CountingWindow(8_000, 20_000, "giant", bytes_per_token=1, rendered=rendered)
    reference = _RenderEveryProbe(8_000, 20_000, "giant", bytes_per_token=1)
    assert window.project_input(request) == reference.project_input(request)
    assert rendered, "the candidates near the budget are still judged by a render"
    assert max(rendered) <= 20_000


# Characters whose rendering widens: JSON escapes, the translated line
# separators, multi-byte UTF-8 (2, 3 and 4 bytes) and plain ASCII.
_ALPHABET = 'a b c . , \n " \\ \t \x00 \x1f \u0085     é ß 中 文 🙂 𝄞'.split(" ") + [" "]


class _Oracle(UserConversationWindow):
    """Reference window that renders each probe of a binary search."""

    def _largest_excerpt(
        self, excerpt: Callable[[int], str], kept: tuple[str, ...], ceiling: int
    ) -> int | None:
        """Find the longest fitting excerpt by halving the search interval."""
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
    """Window with an additional limit on the encoded text.

    Attributes:
        max_text_bytes: Maximum rendered UTF-8 size, defaulting to zero.
    """

    max_text_bytes: int = 0

    def _fits(self, turns: tuple[str, ...]) -> bool:
        """Apply both the window budget and the extra text limit."""
        return (
            super()._fits(turns) and len(render_user_turns(turns).encode()) <= self.max_text_bytes
        )


@dataclass(frozen=True)
class _CappedOracle(_Capped, _Oracle):
    """Apply the text limit to the reference binary search."""


def _text(rng: random.Random, length: int) -> str:
    """Generate text with characters of varying encoded widths."""
    weights = [30 if c in "abc .," else 1 for c in _ALPHABET]
    return "".join(rng.choices(_ALPHABET, weights=weights, k=length))


def _sizing_request(rng: random.Random) -> GatewayRequest:
    """Build a random conversation with a potentially oversized final turn."""
    messages: list[GatewayMessage] = []
    for _ in range(rng.randint(0, 12)):
        messages.append(GatewayMessage(role="user", content=_text(rng, rng.randint(0, 3000))))
        messages.append(GatewayMessage(role="assistant", content="ok"))
    messages.append(GatewayMessage(role="user", content=_text(rng, rng.randint(0, 40_000))))
    return GatewayRequest(surface=GatewayApiSurface.CHAT_COMPLETIONS, messages=tuple(messages))


def _kept(window: UserConversationWindow, request: GatewayRequest) -> object:
    """Compare retained messages or the exact rejection across window implementations."""
    try:
        return tuple(m.content for m in window.project_input(request).messages)
    except ValueError as error:
        return ("error", str(error))


@pytest.mark.parametrize("seed", range(40))
def test_the_kept_turns_are_byte_identical_to_the_binary_search(seed: int) -> None:
    """Match binary search for varied turn sizes, budgets and text limits."""
    rng = random.Random(seed)
    for _ in range(6):
        request = _sizing_request(rng)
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
    counts: list[int] = []
    real = user_conversation.render_user_turns

    def counting(turns: tuple[str, ...]) -> str:
        """Record a render while preserving the rendered string."""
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
    "Résumé \u2014 naïve café façade 🙂🚀 𝄞\u2028line separator\u2029paragraph\u0085next\n",
    "    assert payload == {'a': [1, 2, 3], 'b': None}  # trailing comment\n",
    "-----BEGIN DIFF-----\n- old\n+ new\n\\ No newline at end of file\n",
)


def _agent_text(rng: random.Random, length: int) -> str:
    """Compose an exact-length turn from representative agent output."""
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
