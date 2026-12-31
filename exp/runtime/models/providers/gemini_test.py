"""Tests for native Gemini response conversion and usage accounting."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import cast

import pytest
from pydantic import JsonValue

from exp.common.core.artifacts import JsonObject
from exp.common.models import (
    BillingSource,
    EmbeddingClient,
    ModelClient,
    ModelMessage,
    ModelRequest,
    ModelSnapshot,
    ToolCall,
    ToolChoice,
    Usage,
)
from exp.common.models.catalog_prices import GatewayTokenPrices
from exp.common.models.token_cost import schedule_usage_cost_nano_usd
from exp.runtime.google_protocol.requests import decode_generate_content
from exp.runtime.models.providers.errors import (
    ProviderRefusalError,
    ProviderRefusalSignal,
    ProviderResponseError,
)
from exp.runtime.models.providers.gemini import GeminiClient, gemini_generate_response
from exp.runtime.models.providers.gemini_requests import gemini_generate_request
from exp.runtime.models.providers.messages_payloads import gemini_generate_content_stream_payload
from exp.runtime.models.providers.openai_compatible_test import _request
from exp.runtime.models.providers.openai_compatible_test import _snapshot as _provider_snapshot
from exp.runtime.openai_protocol.requests import decode_chat
from exp.runtime.transport.contracts import JsonHttpResponse
from exp.runtime.transport.factory import run_then_close_pooled_client
from exp.runtime.transport.scripted import ScriptedJsonTransport


def _snapshot() -> ModelSnapshot:
    """Return a frozen Gemini identity fixture."""
    return ModelSnapshot(
        billing_source=BillingSource.CUSTOMER_MANAGED,
        provider="gemini",
        model_id="gemini-fixture",
        revision="fixture-revision",
        capabilities_sha256="a" * 64,
        connection_sha256="a" * 64,
    )


def _completed_usage(usage: JsonObject) -> Usage:
    """Parse usage from one completed generateContent payload.

    Args:
        usage: Native ``usageMetadata`` object.

    Returns:
        Observed provider-neutral usage.

    Raises:
        ProviderResponseError: A usage field is present but not a non-negative integer.
    """
    response = gemini_generate_response(
        {
            "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
            "usageMetadata": usage,
        },
        configured_model=_snapshot(),
        latency_seconds=0.1,
    )
    observed = response.economics.usage
    assert observed is not None
    return observed


def test_absent_thoughts_leave_output_at_candidates_token_count() -> None:
    """A present proto3 usage object supplies a measured zero for omitted thoughts."""
    usage = _completed_usage(
        {
            "promptTokenCount": 11,
            "candidatesTokenCount": 5,
            "cachedContentTokenCount": 2,
        }
    )
    assert usage == Usage(
        input_tokens=11, output_tokens=5, cached_input_tokens=2, reasoning_tokens=0
    )
    prices = GatewayTokenPrices(
        input_nano_usd_per_million_tokens=1_000_000_000,
        cached_input_nano_usd_per_million_tokens=1_000_000_000,
        cache_creation_input_nano_usd_per_million_tokens=1_000_000_000,
        cache_creation_1h_input_nano_usd_per_million_tokens=1_000_000_000,
        output_nano_usd_per_million_tokens=2_000_000_000,
        reasoning_nano_usd_per_million_tokens=9_000_000_000,
    )
    assert schedule_usage_cost_nano_usd(prices, usage) == 21_000


def test_absent_gemini_usage_metadata_remains_unknown() -> None:
    """The provider-specific scalar default does not manufacture an entire usage object."""
    response = gemini_generate_response(
        {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]},
        configured_model=_snapshot(),
        latency_seconds=0.1,
    )
    assert response.economics.usage is None


def test_thoughts_fold_into_billed_output_tokens() -> None:
    """Google's thoughtsTokenCount is additive, so billed output is the sum."""
    usage = _completed_usage(
        {
            "promptTokenCount": 11,
            "candidatesTokenCount": 5,
            "cachedContentTokenCount": 2,
            "thoughtsTokenCount": 3,
            "totalTokenCount": 19,
        }
    )
    assert usage == Usage(
        input_tokens=11, output_tokens=8, cached_input_tokens=2, reasoning_tokens=3
    )


def test_zero_thoughts_keep_output_at_candidates_token_count() -> None:
    """A reported zero thoughts count is valid and does not change output."""
    usage = _completed_usage(
        {
            "promptTokenCount": 11,
            "candidatesTokenCount": 5,
            "cachedContentTokenCount": 2,
            "thoughtsTokenCount": 0,
        }
    )
    assert usage == Usage(
        input_tokens=11, output_tokens=5, cached_input_tokens=2, reasoning_tokens=0
    )


@pytest.mark.parametrize("bad", ("3", True, -1, 1.5, []))
def test_malformed_thoughts_token_count_is_a_provider_response_error(bad: JsonValue) -> None:
    """A present thoughtsTokenCount that is not a non-negative integer fails closed.

    Args:
        bad: Malformed provider value that must not become a billed token count.
    """
    usage: JsonObject = {
        "promptTokenCount": 11,
        "candidatesTokenCount": 5,
        "cachedContentTokenCount": 2,
        "thoughtsTokenCount": bad,
    }
    with pytest.raises(ProviderResponseError, match="thoughtsTokenCount"):
        _completed_usage(usage)


def test_input_and_cached_counts_stay_subsets_of_prompt_tokens() -> None:
    """Prompt and cached-content counters stay unchanged when thoughts fold in."""
    usage = _completed_usage(
        {
            "promptTokenCount": 12,
            "candidatesTokenCount": 6,
            "cachedContentTokenCount": 4,
            "thoughtsTokenCount": 3,
        }
    )
    assert usage.input_tokens == 12
    assert usage.cached_input_tokens == 4
    assert usage.output_tokens == 9


@pytest.mark.parametrize("thoughts", (None, 0, 3))
def test_completed_and_streamed_gemini_usage_agree(thoughts: int | None) -> None:
    """Completed Python and native SSE responses bill the same additive output total.

    Args:
        thoughts: Thinking count reported separately by Gemini, or omitted.
    """
    native = pytest.importorskip("exp_gateway_native")
    usage: JsonObject = {
        "promptTokenCount": 11,
        "candidatesTokenCount": 5,
        "cachedContentTokenCount": 2,
        "totalTokenCount": 16 + (thoughts or 0),
    }
    if thoughts is not None:
        usage["thoughtsTokenCount"] = thoughts
    observed = _completed_usage(usage)
    payload: JsonObject = {
        "candidates": [{"content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
        "usageMetadata": usage,
    }
    frame = f"data: {json.dumps(payload)}\n\n"
    result: JsonObject = json.loads(
        native.normalize_stream_fixture("gemini_generate_content", json.dumps([frame]))
    )
    assert result["failure"] is None
    events = result["events"]
    assert isinstance(events, list)
    usage_events = [
        event for event in events if isinstance(event, dict) and event.get("kind") == "usage"
    ]
    assert usage_events == [
        {
            "kind": "usage",
            "input_tokens": 11,
            "output_tokens": 5 + (thoughts or 0),
            "cached_input_tokens": 2,
            "reasoning_tokens": thoughts or 0,
        }
    ]
    assert observed == Usage(
        input_tokens=11,
        output_tokens=5 + (thoughts or 0),
        cached_input_tokens=2,
        reasoning_tokens=thoughts or 0,
    )


@pytest.mark.parametrize("asynchronous", (False, True))
def test_gemini_completion_bills_thoughts_over_loopback(asynchronous: bool) -> None:
    """Actual HTTP completions expose the provider's combined output usage.

    Args:
        asynchronous: Whether to exercise the public async completion entrypoint.
    """
    requests: list[tuple[str, str | None, JsonObject]] = []

    class Handler(BaseHTTPRequestHandler):
        """Serve one deterministic Gemini response without external provider traffic."""

        def do_POST(self) -> None:
            """Capture the real request and return separate text and thinking counters."""
            payload: JsonObject = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("x-goog-api-key"), payload))
            body = json.dumps(
                {
                    "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                    "usageMetadata": {
                        "promptTokenCount": 11,
                        "candidatesTokenCount": 5,
                        "thoughtsTokenCount": 3,
                        "cachedContentTokenCount": 2,
                        "totalTokenCount": 19,
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            """Suppress fixture-only HTTP access logs.

            Args:
                format: Standard-library log format, intentionally unused.
                args: Standard-library log arguments, intentionally unused.
            """

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = GeminiClient(
                model=_snapshot(),
                api_key="fixture-key",
                base_url=f"http://127.0.0.1:{server.server_port}/v1beta",
            )
            request = ModelRequest(messages=(ModelMessage(role="user", content="Hello"),))
            response = (
                asyncio.run(run_then_close_pooled_client(client.complete_async(request)))
                if asynchronous
                else client.complete(request)
            )
            assert response.output.content == "ok"
            assert response.economics.usage == Usage(
                input_tokens=11, output_tokens=8, cached_input_tokens=2, reasoning_tokens=3
            )
            assert len(requests) == 1
            path, key, payload = requests[0]
            assert path == "/v1beta/models/gemini-fixture:generateContent"
            assert key == "fixture-key"
            assert payload["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]
        finally:
            server.shutdown()
            thread.join(timeout=5)
            assert not thread.is_alive()


def test_a_function_call_keeps_its_thought_signature_for_the_next_turn() -> None:
    """The signed call carries its signature; Gemini's unsigned sibling has none."""
    response = gemini_generate_response(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {"name": "lookup", "args": {"q": "a"}},
                                "thoughtSignature": "c2lnbmF0dXJlLWE=",
                            },
                            {"functionCall": {"name": "lookup", "args": {"q": "b"}}},
                        ]
                    }
                }
            ]
        },
        configured_model=_snapshot(),
        latency_seconds=0.1,
    )
    assert response.output is not None
    calls = response.output.tool_calls
    assert [call.provider_thought_signature for call in calls] == ["c2lnbmF0dXJlLWE=", None]


def test_a_non_text_thought_signature_is_a_provider_response_error() -> None:
    """A signature that is not nonempty text cannot be replayed and fails loud."""
    with pytest.raises(ProviderResponseError):
        gemini_generate_response(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"functionCall": {"name": "lookup"}, "thoughtSignature": 7}]
                        }
                    }
                ]
            },
            configured_model=_snapshot(),
            latency_seconds=0.1,
        )


def test_gateway_wire_profile_exposes_googles_decisions_endpoint() -> None:
    """A Gemini connection serves the OpenAI-shaped decisions surface on Google's wire."""
    client = GeminiClient(model=_snapshot(), api_key="secret-canary")
    profile = client.gateway_wire_profile()
    assert (
        profile.google_decisions_url == "https://generativelanguage.googleapis.com/v1beta/decisions"
    )
    assert profile.openai_decisions_url is None
    assert profile.decisions_url is None
    assert profile.headers["x-goog-api-key"] == "secret-canary"


def test_gemini_uses_native_function_calls_usage_identity_and_embeddings() -> None:
    """Gemini retains its content parts, model version, and batch embedding shape."""
    transport = ScriptedJsonTransport(
        [
            JsonHttpResponse(
                status_code=200,
                body={
                    "modelVersion": "gemini-2.5-pro-001",
                    "candidates": [
                        {
                            "content": {
                                "parts": [
                                    {"text": "Working."},
                                    {
                                        "functionCall": {
                                            "id": "call-new",
                                            "name": "create_ticket",
                                            "args": {"priority": "urgent"},
                                        }
                                    },
                                ]
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 12,
                        "candidatesTokenCount": 6,
                        "thoughtsTokenCount": 14,
                        "cachedContentTokenCount": 4,
                    },
                },
            ),
            JsonHttpResponse(
                status_code=200,
                body={
                    "embeddings": [
                        {"values": [3.0, 4.0]},
                        {"values": [0.0, 2.0]},
                    ]
                },
            ),
        ]
    )
    client = GeminiClient(
        model=_provider_snapshot("gemini", "gemini-2.5-pro"),
        api_key="fixture-gemini-key",
        base_url="https://gemini.fixture/v1beta",
        transport=transport,
    )

    response = client.complete(_request(tool_choice=ToolChoice(name="create_ticket")))
    embeddings = client.embed(("first", "second"))

    assert isinstance(client, ModelClient)
    assert isinstance(client, EmbeddingClient)
    assert response.model.model_id == "gemini-2.5-pro-001"
    assert response.output.content == "Working."
    assert response.output.tool_calls == (
        ToolCall(call_id="call-new", name="create_ticket", arguments={"priority": "urgent"}),
    )
    assert response.economics.usage == Usage(
        input_tokens=12,
        output_tokens=20,
        cached_input_tokens=4,
        reasoning_tokens=14,
    )
    assert tuple(item.values for item in embeddings) == ((0.6, 0.8), (0.0, 1.0))
    generate_url, headers, generate_payload = transport.requests[0]
    assert generate_url == "https://gemini.fixture/v1beta/models/gemini-2.5-pro:generateContent"
    assert headers["x-goog-api-key"] == "fixture-gemini-key"
    assert generate_payload["toolConfig"] == {
        "functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["create_ticket"]}
    }
    assert transport.requests[1][0].endswith(":batchEmbedContents")


def test_gemini_prompt_block_is_a_refusal_not_a_malformed_response() -> None:
    """Treat a blocked prompt with no candidates as a refusal."""
    blocked: JsonObject = {
        "promptFeedback": {
            "blockReason": "PROHIBITED_CONTENT",
            "safetyRatings": [
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "probability": "HIGH"}
            ],
        },
        "usageMetadata": {"promptTokenCount": 42, "totalTokenCount": 42},
    }
    with pytest.raises(ProviderRefusalError) as blocked_error:
        gemini_generate_response(
            blocked,
            configured_model=_provider_snapshot("gemini", "gemini-fixture"),
            latency_seconds=0.1,
        )
    assert blocked_error.value.signal is ProviderRefusalSignal.SAFETY
    with pytest.raises(ProviderRefusalError) as other_error:
        gemini_generate_response(
            {"promptFeedback": {"blockReason": "OTHER"}},
            configured_model=_provider_snapshot("gemini", "gemini-fixture"),
            latency_seconds=0.1,
        )
    assert other_error.value.signal is ProviderRefusalSignal.PROVIDER_REFUSAL
    # Ratings-only feedback and the enum default are not blocks: the
    # candidate contract still applies to those responses.
    for feedback in (
        {"safetyRatings": [{"category": "HARM_CATEGORY_HATE_SPEECH", "probability": "LOW"}]},
        {"blockReason": "BLOCK_REASON_UNSPECIFIED"},
    ):
        with pytest.raises(ProviderResponseError, match="no candidates"):
            gemini_generate_response(
                {"promptFeedback": feedback, "candidates": []},
                configured_model=_provider_snapshot("gemini", "gemini-fixture"),
                latency_seconds=0.1,
            )


def test_gemini_prompt_block_reason_must_be_text() -> None:
    """Reject malformed non-text block reasons."""
    for bad in ([], {}, 3):
        with pytest.raises(ProviderResponseError, match="blockReason must be a non-empty string"):
            gemini_generate_response(
                {"promptFeedback": {"blockReason": bad}},
                configured_model=_provider_snapshot("gemini", "gemini-fixture"),
                latency_seconds=0.1,
            )


_FALLBACK_CALL_ID_RE = re.compile(r"^gemini-call-([0-9a-f]+)-(\d+)$")


def _parse_fallback_call_id(call_id: str) -> tuple[str, int]:
    """Split a synthesized Gemini fallback tool-call ID into its token and index.

    Args:
        call_id: Synthesized ``gemini-call-<token>-<index>`` identifier.

    Returns:
        The per-response hex token and integer part or tool index.
    """
    match = _FALLBACK_CALL_ID_RE.fullmatch(call_id)
    assert match is not None, f"expected gemini-call-<hex>-<index>, got {call_id!r}"
    return match.group(1), int(match.group(2))


def test_gemini_missing_call_id_produces_unique_per_response_fallback_ids() -> None:
    """Two separate Gemini responses omitting functionCall.id never collide on gemini-call-0."""
    first = gemini_generate_response(
        {"candidates": [{"content": {"parts": [{"functionCall": {"name": "a", "args": {}}}]}}]},
        configured_model=_snapshot(),
        latency_seconds=0.1,
    )
    second = gemini_generate_response(
        {
            "candidates": [
                {"content": {"parts": [{"functionCall": {"id": "", "name": "b", "args": {}}}]}}
            ]
        },
        configured_model=_snapshot(),
        latency_seconds=0.1,
    )
    first_id = first.output.tool_calls[0].call_id
    second_id = second.output.tool_calls[0].call_id
    first_token, first_index = _parse_fallback_call_id(first_id)
    second_token, second_index = _parse_fallback_call_id(second_id)
    assert len(first_token) == 12
    assert len(second_token) == 12
    assert (first_index, second_index) == (0, 0)
    assert first_token != second_token
    assert first_id != second_id
    assert first_id != "gemini-call-0"
    assert second_id != "gemini-call-0"


def test_gemini_parallel_tool_calls_share_response_token_with_distinct_indices() -> None:
    """Parallel calls in one response share one per-response token with distinct indices."""
    response = gemini_generate_response(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"functionCall": {"name": "first", "args": {"x": 1}}},
                            {"functionCall": {"name": "second", "args": {"x": 2}}},
                        ]
                    }
                }
            ]
        },
        configured_model=_snapshot(),
        latency_seconds=0.1,
    )
    calls = response.output.tool_calls
    assert len(calls) == 2
    token_0, index_0 = _parse_fallback_call_id(calls[0].call_id)
    token_1, index_1 = _parse_fallback_call_id(calls[1].call_id)
    assert token_0 == token_1
    assert (index_0, index_1) == (0, 1)
    assert calls[0].call_id != calls[1].call_id


def test_gemini_explicit_call_id_is_preserved_verbatim() -> None:
    """An upstream functionCall.id stays untouched while omitted siblings get fallback IDs."""
    response = gemini_generate_response(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "functionCall": {
                                    "id": "upstream-call-99",
                                    "name": "first",
                                    "args": {},
                                }
                            },
                            {"functionCall": {"name": "second", "args": {}}},
                        ]
                    }
                }
            ]
        },
        configured_model=_snapshot(),
        latency_seconds=0.1,
    )
    calls = response.output.tool_calls
    assert calls[0].call_id == "upstream-call-99"
    token, index = _parse_fallback_call_id(calls[1].call_id)
    assert len(token) == 12
    assert index == 1


def test_gemini_fallback_call_ids_replay_cleanly_across_turns() -> None:
    """Minted per-response fallback IDs round-trip cleanly across multi-turn replays."""
    turn_1 = gemini_generate_response(
        {
            "candidates": [
                {"content": {"parts": [{"functionCall": {"name": "lookup", "args": {"k": "1"}}}]}}
            ]
        },
        configured_model=_snapshot(),
        latency_seconds=0.1,
    )
    turn_2 = gemini_generate_response(
        {
            "candidates": [
                {"content": {"parts": [{"functionCall": {"name": "fetch", "args": {"k": "2"}}}]}}
            ]
        },
        configured_model=_snapshot(),
        latency_seconds=0.1,
    )
    call_1 = turn_1.output.tool_calls[0]
    call_2 = turn_2.output.tool_calls[0]
    assert call_1.call_id != call_2.call_id

    # Direct Python client replay through gemini_generate_request (both replay_call_ids modes).
    model_request = ModelRequest(
        messages=(
            ModelMessage(role="user", content="start"),
            ModelMessage(role="assistant", assistant_action=turn_1.output),
            ModelMessage(role="tool", content="val-1", tool_call_id=call_1.call_id),
            ModelMessage(role="assistant", assistant_action=turn_2.output),
            ModelMessage(role="tool", content="val-2", tool_call_id=call_2.call_id),
        )
    )
    for replay_ids in (False, True):
        built = gemini_generate_request("gemini-2.5-pro", model_request, replay_call_ids=replay_ids)
        contents = cast("list[JsonObject]", built["contents"])
        assert len(contents) == 5
        turn_1_resp = cast(
            "JsonObject", cast("list[JsonObject]", contents[2]["parts"])[0]["functionResponse"]
        )
        turn_2_resp = cast(
            "JsonObject", cast("list[JsonObject]", contents[4]["parts"])[0]["functionResponse"]
        )
        assert turn_1_resp["name"] == "lookup"
        assert turn_1_resp["response"] == {"content": "val-1"}
        assert turn_2_resp["name"] == "fetch"
        assert turn_2_resp["response"] == {"content": "val-2"}
        if replay_ids:
            assert turn_1_resp["id"] == call_1.call_id
            assert turn_2_resp["id"] == call_2.call_id
        else:
            assert "id" not in turn_1_resp
            assert "id" not in turn_2_resp

    # OpenAI Chat multi-turn replay through decode_chat and Gemini stream payload builder.
    chat_decoded = decode_chat(
        {
            "model": "gemini-alias",
            "messages": [
                {"role": "user", "content": "start"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_1.call_id,
                            "type": "function",
                            "function": {"name": "lookup", "arguments": '{"k":"1"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": call_1.call_id, "content": "val-1"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_2.call_id,
                            "type": "function",
                            "function": {"name": "fetch", "arguments": '{"k":"2"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": call_2.call_id, "content": "val-2"},
            ],
        }
    )
    chat_stream_payload = gemini_generate_content_stream_payload(
        "gemini-2.5-pro", chat_decoded.request
    )
    chat_contents = cast("list[JsonObject]", chat_stream_payload["contents"])
    assert len(chat_contents) == 5

    # Google generateContent multi-turn replay echoing gateway-minted fallback IDs.
    google_decoded = decode_generate_content(
        {
            "contents": [
                {"role": "user", "parts": [{"text": "start"}]},
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "id": call_1.call_id,
                                "name": "lookup",
                                "args": {"k": "1"},
                            }
                        }
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": call_1.call_id,
                                "name": "lookup",
                                "response": {"content": "val-1"},
                            }
                        }
                    ],
                },
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "id": call_2.call_id,
                                "name": "fetch",
                                "args": {"k": "2"},
                            }
                        }
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": call_2.call_id,
                                "name": "fetch",
                                "response": {"content": "val-2"},
                            }
                        }
                    ],
                },
            ]
        },
        model="gemini-alias",
        stream=False,
    )
    replayed_ids = [
        message.tool_call_id
        for message in google_decoded.request.messages
        if message.role == "tool"
    ]
    assert replayed_ids == [call_1.call_id, call_2.call_id]
    google_stream_payload = gemini_generate_content_stream_payload(
        "gemini-2.5-pro", google_decoded.request
    )
    google_contents = cast("list[JsonObject]", google_stream_payload["contents"])
    assert (
        cast(
            "JsonObject",
            cast("list[JsonObject]", google_contents[2]["parts"])[0]["functionResponse"],
        )["id"]
        == call_1.call_id
    )
    assert (
        cast(
            "JsonObject",
            cast("list[JsonObject]", google_contents[4]["parts"])[0]["functionResponse"],
        )["id"]
        == call_2.call_id
    )


def test_native_gemini_stream_mints_distinct_fallback_ids_that_replay_cleanly() -> None:
    """Two native Rust Gemini streams without functionCall.id produce distinct replayable IDs."""
    native = pytest.importorskip("exp_gateway_native")

    def _stream_call_id(name: str) -> str:
        """Decode one native Gemini SSE tool-call turn omitting functionCall.id.

        Args:
            name: Function name emitted in the single tool call part.

        Returns:
            The ``call_id`` minted by the native stream normalizer.
        """
        frame = (
            "data: "
            + json.dumps(
                {
                    "candidates": [
                        {
                            "content": {"parts": [{"functionCall": {"name": name, "args": {}}}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2},
                }
            )
            + "\n\n"
        )
        result: JsonObject = json.loads(
            native.normalize_stream_fixture("gemini_generate_content", json.dumps([frame]))
        )
        assert result["failure"] is None
        events = cast("list[JsonObject]", result["events"])
        started = next(event for event in events if event.get("kind") == "tool_call_started")
        call_id = started["call_id"]
        assert isinstance(call_id, str)
        return call_id

    id_1 = _stream_call_id("first_tool")
    id_2 = _stream_call_id("second_tool")
    token_1, index_1 = _parse_fallback_call_id(id_1)
    token_2, index_2 = _parse_fallback_call_id(id_2)
    assert (index_1, index_2) == (0, 0)
    assert token_1 != token_2
    assert id_1 != id_2
    assert id_1 != "gemini-call-0"

    decoded = decode_chat(
        {
            "model": "gemini-alias",
            "messages": [
                {"role": "user", "content": "run both"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": id_1,
                            "type": "function",
                            "function": {"name": "first_tool", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": id_1, "content": "r1"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": id_2,
                            "type": "function",
                            "function": {"name": "second_tool", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": id_2, "content": "r2"},
            ],
        }
    )
    payload = gemini_generate_content_stream_payload("gemini-2.5-pro", decoded.request)
    assert len(cast("list[JsonObject]", payload["contents"])) == 5
