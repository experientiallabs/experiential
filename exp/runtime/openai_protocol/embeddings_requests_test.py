"""Tests for text, token and batch embedding request decoding."""

from __future__ import annotations

import pytest
from pydantic import JsonValue

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.contracts import GatewayApiSurface
from exp.runtime.openai_protocol.embeddings_requests import decode_embeddings
from exp.runtime.openai_protocol.errors import OpenAIProtocolError


def test_embeddings_decoder_preserves_supported_fields() -> None:
    """Embeddings conversion keeps the alias, inputs, dimensions, encoding, and attribution."""
    decoded = decode_embeddings(
        {
            "model": "text-embedding-3-small",
            "input": "hello world",
            "dimensions": 256,
            "encoding_format": "float",
            "user": "end-user-7",
        }
    )

    assert decoded.alias == "text-embedding-3-small"
    assert decoded.request.surface == GatewayApiSurface.EMBEDDINGS
    assert decoded.request.inputs == ("hello world",)
    assert decoded.request.dimensions == 256
    assert decoded.request.encoding_format == "float"
    assert decoded.request.user == "end-user-7"


def test_embeddings_decoder_accepts_a_list_of_inputs() -> None:
    """An array of texts decodes in order with defaults for the optional fields."""
    decoded = decode_embeddings({"model": "m", "input": ["first", "second"]})

    assert decoded.request.inputs == ("first", "second")
    assert decoded.request.dimensions is None
    assert decoded.request.encoding_format is None
    assert decoded.request.user is None


def test_embeddings_decoder_rejects_unknown_and_streaming_fields() -> None:
    """A field outside the closed embeddings manifest is a named 400, never silently dropped."""
    with pytest.raises(OpenAIProtocolError) as rejection:
        decode_embeddings({"model": "m", "input": "x", "stream": True})
    assert rejection.value.status_code == 400
    assert "stream" in rejection.value.detail.message


@pytest.mark.parametrize(
    ("value", "expected"),
    [([0, 42, 100257], ((0, 42, 100257),)), ([[1, 2], [3]], ((1, 2), (3,)))],
)
def test_embeddings_decoder_accepts_token_inputs(
    value: JsonValue, expected: tuple[tuple[int, ...], ...]
) -> None:
    """A flat token sequence is one input; a token batch retains its item order."""
    decoded = decode_embeddings({"model": "m", "input": value})
    assert decoded.request.inputs == expected
    assert len(decoded.request.inputs) == len(expected)


def test_embeddings_decoder_accepts_explicit_nonstreaming() -> None:
    """An explicit false is equivalent to omitting stream, not a streaming request."""
    ordinary = decode_embeddings({"model": "m", "input": [[1, 2], [3]]})
    explicit = decode_embeddings({"model": "m", "input": [[1, 2], [3]], "stream": False})
    assert explicit == ordinary


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_embeddings_decoder_rejects_nonboolean_stream(value: JsonValue) -> None:
    """Only the JSON boolean false can spell the non-streaming compatibility option."""
    with pytest.raises(OpenAIProtocolError) as rejection:
        decode_embeddings({"model": "m", "input": "hello", "stream": value})
    assert rejection.value.status_code == 400
    assert rejection.value.detail.param == "stream"


@pytest.mark.parametrize(
    "value",
    [[True], [False, 2], [1.0], [-1], [[1], []], [[True]], [[1.5]], ["a", 1], ["a", [1]], [1, [2]]],
)
def test_embeddings_decoder_rejects_malformed_token_inputs(value: JsonValue) -> None:
    """Token inputs never coerce booleans, floats, negative IDs, or heterogeneous batches."""
    with pytest.raises(OpenAIProtocolError) as rejection:
        decode_embeddings({"model": "m", "input": value})
    assert rejection.value.status_code == 400
    assert (rejection.value.detail.param or "").startswith("input")


@pytest.mark.parametrize("field", ["temperature", "tools", "prompt_cache_key", "gateway", "typo"])
def test_embeddings_decoder_retains_strict_unknown_fields(field: str) -> None:
    """Accepting stream false does not make unrelated request fields silently disappear."""
    with pytest.raises(OpenAIProtocolError) as rejection:
        decode_embeddings({"model": "m", "input": "hello", field: False})
    assert rejection.value.status_code == 400
    assert rejection.value.detail.param == field


def test_embeddings_decoder_rejects_empty_and_malformed_inputs() -> None:
    """Empty strings, an empty array, a missing input, and bad options each fail with a param."""
    cases: tuple[tuple[JsonObject, str], ...] = (
        ({"model": "m", "input": ""}, "input"),
        ({"model": "m", "input": []}, "input"),
        ({"model": "m"}, "input"),
        ({"model": "m", "input": "x", "dimensions": 0}, "dimensions"),
        ({"model": "m", "input": "x", "encoding_format": "weird"}, "encoding_format"),
    )
    for payload, param in cases:
        with pytest.raises(OpenAIProtocolError) as rejection:
            decode_embeddings(payload)
        assert rejection.value.status_code == 400
        assert param in (rejection.value.detail.param or "")
