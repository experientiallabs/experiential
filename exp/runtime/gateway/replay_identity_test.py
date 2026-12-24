"""Deterministic request identity for native non-conversational decisions."""

from __future__ import annotations

import hashlib

import pytest

from exp.common.core.artifacts import JsonObject, canonical_json_bytes, sha256_json
from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
from exp.runtime.gateway.decisions_contracts import ChoiceQuestion, DecisionRequest, NoulQuestion
from exp.runtime.gateway.images_contracts import ImagesRequest
from exp.runtime.gateway.replay_identity import (
    caller_operation_sha256,
    canonical_request_sha256,
    provider_replay_authority,
    shared_provider_replay_authority,
)
from exp.runtime.google_protocol.requests import decode_generate_content
from exp.runtime.openai_protocol.requests import decode_responses


def test_request_only_instructions_are_distinct_from_a_developer_input_item() -> None:
    """Changing instruction placement changes provider input and continuation history."""
    temporary = decode_responses(
        {"model": "alias", "instructions": "Be brief.", "input": "Hello"}
    ).request
    persistent = decode_responses(
        {
            "model": "alias",
            "input": [
                {"role": "developer", "content": "Be brief."},
                {"role": "user", "content": "Hello"},
            ],
        }
    ).request
    assert temporary.model_dump() == persistent.model_dump()
    assert canonical_request_sha256(temporary) != canonical_request_sha256(persistent)


def test_caller_operation_uses_only_the_standard_opt_in_key() -> None:
    """Correlation identifiers are not retry keys; the digest namespace stays byte-identical."""
    plain = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="hello"),),
    )
    assert caller_operation_sha256(plain) is None
    keyed = plain.model_copy(update={"idempotency_key": "fixture-key"})
    assert (
        caller_operation_sha256(keyed)
        == hashlib.sha256(b"gateway-caller-operation-v1\0fixture-key").hexdigest()
    )


def test_an_unlabeled_image_keeps_its_original_identity() -> None:
    """Adding an optional OpenAI identifier preserves older image request digests."""
    request = ImagesRequest(prompt="hello")
    historical_body = request.model_dump(mode="json", exclude={"safety_identifier"})
    assert canonical_request_sha256(request) == sha256_json(historical_body)
    labeled = ImagesRequest(prompt="hello", safety_identifier="caller")
    assert canonical_request_sha256(labeled) == sha256_json(
        {**historical_body, "safety_identifier": "caller"}
    )


def test_decision_identity_is_plain_canonical_json_independent_of_mapping_order() -> None:
    """State and question ordering do not create a different content fingerprint."""
    noul = NoulQuestion(instructions={"test": "clear", "language": "日本語"})
    choice = ChoiceQuestion(instructions="Select", criteria={"yes": "allowed", "no": None})
    request = DecisionRequest(state={"b": [2, 1], "a": "你好"}, questions={"n": noul, "c": choice})
    reordered = DecisionRequest(
        state={"a": "你好", "b": [2, 1]},
        questions={
            "c": ChoiceQuestion(instructions="Select", criteria={"no": None, "yes": "allowed"}),
            "n": NoulQuestion(instructions={"language": "日本語", "test": "clear"}),
        },
    )
    assert canonical_request_sha256(request) == sha256_json(request)
    assert canonical_request_sha256(request) == canonical_request_sha256(reordered)
    assert canonical_request_sha256(request) == canonical_request_sha256(
        DecisionRequest.model_validate_json(request.model_dump_json())
    )
    serialized = canonical_json_bytes(request)
    assert b'"surface":"decisions"' in serialized
    assert b'"messages"' not in serialized
    assert b'"idempotency_key"' not in serialized
    assert b'"input_token_reservation"' not in serialized


@pytest.mark.parametrize(
    "change",
    [
        {"state": {"value": 2}},
        {"questions": {"renamed": {"type": "noul", "instructions": "Accept?"}}},
        {"questions": {"check": {"type": "noul", "instructions": "Reject?"}}},
        {
            "questions": {
                "check": {"type": "noul", "instructions": "Accept?", "criteria": {"true": "valid"}}
            }
        },
        {
            "questions": {
                "check": {
                    "type": "choice",
                    "instructions": "Accept?",
                    "criteria": {"a": None, "b": None},
                }
            }
        },
        {
            "questions": {
                "check": {"type": "score", "instructions": "Accept?", "criteria": ["low", "high"]}
            }
        },
    ],
)
def test_decision_identity_changes_with_provider_significant_content(change: JsonObject) -> None:
    """State, identifiers, instructions, question types, and criteria all join the hash."""
    request = DecisionRequest(
        state={"value": 1}, questions={"check": NoulQuestion(instructions="Accept?")}
    )
    changed = DecisionRequest.model_validate({**request.model_dump(mode="json"), **change})
    assert canonical_request_sha256(request) != canonical_request_sha256(changed)


def test_score_criteria_order_is_significant() -> None:
    """Unlike object key order, ordered score criteria change the provider request."""
    request = DecisionRequest.model_validate(
        {
            "state": "record",
            "questions": {
                "score": {"type": "score", "instructions": "Rate", "criteria": ["low", "high"]}
            },
        }
    )
    reordered = DecisionRequest.model_validate(
        {
            "state": "record",
            "questions": {
                "score": {"type": "score", "instructions": "Rate", "criteria": ["high", "low"]}
            },
        }
    )
    assert canonical_request_sha256(request) != canonical_request_sha256(reordered)


def test_provider_preferences_join_request_identity() -> None:
    """A reused operation key with a different ``provider`` object is a different request.

    The caller's OpenRouter routing preferences (order, only, data_collection,
    zdr) change which upstream serves the same body, so they join the digest;
    a request without the object keeps its exact pre-existing identity.
    """
    from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest

    def request(preferences: JsonObject | None) -> GatewayRequest:
        """Build a Chat request with controlled replay fields."""
        return GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=(GatewayMessage(role="user", content="hi"),),
            provider_preferences=preferences,
        )

    bare = request(None)
    assert canonical_request_sha256(bare) == sha256_json(bare)
    strict = canonical_request_sha256(request({"zdr": True, "data_collection": "deny"}))
    loose = canonical_request_sha256(request({"zdr": True, "data_collection": "allow"}))
    ordered = canonical_request_sha256(request({"zdr": True, "order": ["Azure"]}))
    assert len({canonical_request_sha256(bare), strict, loose, ordered}) == 4
    assert strict == canonical_request_sha256(request({"data_collection": "deny", "zdr": True}))


def test_web_search_joins_request_identity_without_its_results() -> None:
    """The caller's search ask changes identity; the fetched results never do."""
    from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
    from exp.runtime.gateway.web_search.contracts import GatewayWebSearch

    def request(search: GatewayWebSearch | None) -> GatewayRequest:
        """Vary the supplied Chat fields while keeping the conversation fixed."""
        return GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=(GatewayMessage(role="user", content="hi"),),
            web_search=search,
        )

    bare = request(None)
    assert canonical_request_sha256(bare) == sha256_json(bare)
    plugin = canonical_request_sha256(request(GatewayWebSearch(declared_as="plugin")))
    narrow = canonical_request_sha256(
        request(GatewayWebSearch(declared_as="plugin", max_results=2))
    )
    assert len({canonical_request_sha256(bare), plugin, narrow}) == 3
    # The search object is excluded from plain serialization, so bodies digest alike.
    assert sha256_json(request(GatewayWebSearch(declared_as="plugin"))) == sha256_json(bare)


def test_chat_nested_thinking_budget_changes_replay_identity() -> None:
    """Changing a retained budget cannot replay an answer computed under another bound."""
    from exp.runtime.openai_protocol.requests import decode_chat

    requests = [
        decode_chat(
            {
                "model": "coding",
                "messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled", "budget_tokens": budget},
            }
        ).request
        for budget in (1024, 2048)
    ]
    assert canonical_request_sha256(requests[0]) != canonical_request_sha256(requests[1])


def test_generate_content_include_thoughts_changes_replay_identity() -> None:
    """Asking for thought summaries changes the visible answer, so it changes identity."""

    def _decoded(config: JsonObject) -> GatewayRequest:
        """One minimal generateContent request carrying ``config`` as its generationConfig."""
        return decode_generate_content(
            {"contents": [{"role": "user", "parts": [{"text": "hi"}]}], "generationConfig": config},
            model="coding",
            stream=False,
        ).request

    plain = _decoded({})
    off = _decoded({"thinkingConfig": {"includeThoughts": False}})
    on = _decoded({"thinkingConfig": {"includeThoughts": True}})
    assert canonical_request_sha256(plain) == canonical_request_sha256(off) == sha256_json(plain)
    assert canonical_request_sha256(on) != canonical_request_sha256(plain)


def test_a_minted_call_id_joins_replay_identity() -> None:
    """A history that omitted a call id digests apart from one that spelled the same id."""
    body: JsonObject = {
        "contents": [
            {"role": "user", "parts": [{"text": "q"}]},
            {"role": "model", "parts": [{"functionCall": {"name": "f", "args": {}}}]},
            {"role": "user", "parts": [{"functionResponse": {"name": "f", "response": {}}}]},
        ]
    }
    minted = decode_generate_content(body, model="coding", stream=False).request
    minted_id = minted.messages[1].tool_calls[0].call_id
    spelled = minted.model_copy(
        update={
            "messages": (
                minted.messages[0],
                minted.messages[1].model_copy(
                    update={
                        "tool_calls": (
                            minted.messages[1]
                            .tool_calls[0]
                            .model_copy(update={"call_id_minted": False}),
                        )
                    }
                ),
                minted.messages[2],
            )
        }
    )
    assert spelled.messages[1].tool_calls[0].call_id == minted_id
    assert canonical_request_sha256(minted) != canonical_request_sha256(spelled)


def test_shared_replay_authority_equals_the_fresh_walk_and_reuses_it_per_request() -> None:
    """The shared envelope is the fresh one; a new request's tuples are walked afresh."""
    first = GatewayRequest(
        surface=GatewayApiSurface.RESPONSES,
        messages=(
            GatewayMessage(role="user", content="hi"),
            GatewayMessage(
                role="assistant", content="ok", provider_item_id="msg_1", provider_output_index=0
            ),
        ),
    )
    shared = shared_provider_replay_authority(first)
    assert shared == provider_replay_authority(first)
    shaped = first.model_copy(update={"service_tier": "priority"})
    again = shared_provider_replay_authority(shaped)
    assert again == provider_replay_authority(shaped)
    assert shared is not None and again is not None
    assert again["provider_replay"] is shared["provider_replay"]
    other = first.model_copy(
        update={
            "messages": (
                GatewayMessage(
                    role="assistant", content="x", provider_item_id="m", provider_output_index=0
                ),
            )
        }
    )
    fresh = shared_provider_replay_authority(other)
    assert fresh == provider_replay_authority(other)
    assert fresh is not None and fresh["provider_replay"] is not shared["provider_replay"]
