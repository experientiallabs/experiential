"""Admission is unchanged by its reuse of equal rungs' work and by the raw-body crossing.

Every test admits the same request twice through the real control plane: once
as the data plane does now (the body as bytes, equal rungs sharing one payload
build and one reply copy, one tokenizer pass, the reasoning history stripped
once per request), and once through a reference with all of that reuse turned
off (the body inside the JSON argument, a fresh build, preflight and tokenizer
pass for every rung and count, a copy of every payload in the reply, and every
historical strip pass run). The replies must match exactly once shared
payloads are expanded, and so must the reservation the first attempt takes and
any refusal. Routes mix wire encodings (Anthropic Messages on two credentials,
an OpenAI-compatible wire on two credentials, OpenAI Responses) across the
Messages, Chat Completions and Responses surfaces.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

import exp.runtime.gateway.native_bridge as native_bridge_module
import exp.runtime.gateway.native_reasoning as native_reasoning_module
from exp.common.core.artifacts import JsonObject
from exp.common.models import GatewayEquivalenceCertification, ModelCapabilities
from exp.common.models.catalog import GatewayDeploymentCapabilities, GatewayTokenPrices
from exp.runtime.gateway import attempt_tokens, native_admission_reply, rung_probe
from exp.runtime.gateway.attempt_tokens import worst_case_input_tokens
from exp.runtime.gateway.catalog_authority import (
    ConnectionConfig,
    upsert_connection,
    upsert_singleton_deployment,
)
from exp.runtime.gateway.contracts import AuthorizationSnapshot, GatewayRequest
from exp.runtime.gateway.lifecycle import load_gateway_components
from exp.runtime.gateway.lifecycle_test import _configured_gateway
from exp.runtime.gateway.management import GatewayManagement
from exp.runtime.gateway.native_accounting import NativeBridgeError
from exp.runtime.gateway.native_admission_reply import UPSTREAM_PAYLOAD_FROM
from exp.runtime.gateway.native_bridge import NativeControlPlane
from exp.runtime.gateway.native_bridge_test import (
    _admit_started,
    _carrier_tool_turn,
    _chat_body,
    _seal_settled_tool_turn,
)
from exp.runtime.gateway.native_components import NativeGatewayComponents
from exp.runtime.gateway.native_image_output import image_aware_stream_payload
from exp.runtime.gateway.reasoning_carrier import ReasoningHistoryPrefix
from exp.runtime.gateway.reservation_tokenizer import reservation_token_bound
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.tests.certified_pool_fixture_test import upsert_certified_pool
from exp.runtime.models.providers import preflight_gateway_request
from exp.runtime.models.providers.base import GatewayWireProfile

MIXED_PROVIDERS = ("anthropic", "anthropic", "openai-compatible", "openai-compatible", "openai")
"""Two Messages-wire rungs, two OpenAI-compatible rungs (distinct keys each), one Responses rung."""

_PER_REQUEST_KEYS = frozenset({"request_id", "idempotency_key", "attempt_id"})
"""Reply members that name the admission itself, never its content."""


def configure_pool(
    root: Path,
    providers: tuple[str, ...],
    *,
    compatible_base_url: str = "http://127.0.0.1:9/v1",
) -> str:
    """Create one certified pool of one deployment per provider entry, each on its own key.

    Args:
        root: Gateway root to initialize.
        providers: Catalog provider of each rung, in authored order.
        compatible_base_url: Endpoint of every OpenAI-compatible rung.

    Returns:
        The raw key granted the ``coding`` alias.
    """
    manager = GatewayManagement(root)
    manager.initialize()
    normalized = None
    aliases: list[str] = []
    for index, provider in enumerate(providers):
        alias = f"rung{index}"
        aliases.append(alias)
        upsert_connection(
            root,
            name=f"{alias}-provider",
            connection=ConnectionConfig(
                provider=provider,
                base_url=compatible_base_url if provider == "openai-compatible" else None,
                api_key_env=f"TEST_KEY_{index}",
            ),
            replace=False,
        )
        normalized, _snapshot, _changed = upsert_singleton_deployment(
            root,
            deployment_alias=alias,
            connection_name=f"{alias}-provider",
            provider_model={"anthropic": "claude-opus-4-8", "openai": "gpt-5.4"}.get(
                provider, "glm-5.3"
            ),
            exact_model_id="model-revision-exact",
            revision=None,
            capabilities=ModelCapabilities(
                maximum_output_tokens=64_000,
                context_window_tokens=1_000_000,
                supports_tools=True,
            ),
            gateway_capabilities=GatewayDeploymentCapabilities(
                supports_streaming=True, supports_streaming_tool_arguments=True
            ),
            prices=GatewayTokenPrices(),
            pricing_source=None,
            replace=False,
        )
    assert normalized is not None
    normalized, snapshot, _changed = upsert_certified_pool(
        root,
        pool_id="coding",
        exact_model_id="model-revision-exact",
        deployment_aliases=tuple(aliases),
        certification=GatewayEquivalenceCertification(
            certification_id="certification-pool",
            provenance="operator-reviewed deployment manifests",
            evidence_sha256="a" * 64,
            certified_at=datetime(2026, 8, 18, tzinfo=UTC),
        ),
        expected_catalog_sha256=normalized.identity_sha256(),
        replace=False,
    )
    manager.activate_direct_alias(
        alias_id="coding",
        alias_name="coding",
        revision_id="revision-pool-one",
        pool_id="coding",
        snapshot_ref=f"catalog-snapshots/{snapshot.name}",
        catalog_sha256=normalized.identity_sha256(),
    )
    manager.create_identity(identity_id="default", display_name="Default")
    manager.add_grant(identity_id="default", alias_id="coding")
    return manager.issue_key(identity_id="default", key_id="key-one").raw_key


def pool_environment(count: int) -> dict[str, str]:
    """One distinct provider key per rung of a :func:`configure_pool` root."""
    return {f"TEST_KEY_{index}": f"secret-{index}" for index in range(count)}


def _stale_strip(request: GatewayRequest) -> GatewayRequest:
    """The strip as it ran before it returned an unchanged request as is: always a copy."""
    last_user = max(
        (index for index, message in enumerate(request.messages) if message.role == "user"),
        default=-1,
    )
    messages = list(request.messages)
    for index, message in enumerate(messages):
        if index > last_user:
            continue
        retained = tuple(
            block
            for block in message.provider_reasoning
            if block.kind not in {"sealed_reasoning_content", "reasoning_content"}
        )
        if retained != message.provider_reasoning:
            messages[index] = message.model_copy(update={"provider_reasoning": retained})
    return request.model_copy(update={"messages": tuple(messages)})


@contextmanager
def reference_admission(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[int]]:
    """Turn every admission reuse off, as admission ran before it reused anything.

    Yields:
        A list that grows by one per tokenizer pass, for pass counting.
    """
    passes: list[int] = []
    with monkeypatch.context() as patch:

        def build(
            _memo: rung_probe.AdmissionMemo,
            profile: GatewayWireProfile,
            request: GatewayRequest,
            capabilities: ModelCapabilities | None,
            provider: str,
        ) -> JsonObject:
            """Build every rung's payload afresh."""
            return image_aware_stream_payload(profile, request, capabilities, provider)

        def preflight(
            _memo: rung_probe.AdmissionMemo,
            request: GatewayRequest,
            capabilities: GatewayDeploymentCapabilities,
            *,
            model_capabilities: ModelCapabilities | None,
            public_stream: bool | None,
            route_provider: str,
            emulated_capabilities: frozenset[str],
        ) -> None:
            """Preflight every rung afresh."""
            preflight_gateway_request(
                request,
                capabilities,
                model_capabilities=model_capabilities,
                public_stream=public_stream,
                route_provider=route_provider,
                emulated_capabilities=emulated_capabilities,
            )

        def bound(_memo: attempt_tokens.PromptTokenMemo, text: str) -> int:
            """Tokenize every count afresh."""
            passes.append(len(text))
            return reservation_token_bound(text)

        def unseal(
            components: NativeGatewayComponents,
            authorization: AuthorizationSnapshot,
            request: GatewayRequest,
        ) -> tuple[GatewayRequest, GatewayRoute | None, ReasoningHistoryPrefix]:
            """Unseal, then strip again as the third historical pass did."""
            unsealed, route, history = original_unseal(components, authorization, request)
            return _stale_strip(unsealed), route, history

        original_unseal = native_bridge_module.unseal_reasoning_history
        patch.setattr(rung_probe.AdmissionMemo, "stream_payload", build)
        patch.setattr(rung_probe.AdmissionMemo, "preflight", preflight)
        patch.setattr(attempt_tokens.PromptTokenMemo, "bound", bound)
        patch.setattr(native_admission_reply, "shared_payload_route", list)
        patch.setattr(native_bridge_module, "strip_stale_reasoning_history", _stale_strip)
        patch.setattr(native_reasoning_module, "strip_stale_reasoning_history", _stale_strip)
        patch.setattr(native_bridge_module, "unseal_reasoning_history", unseal)
        yield passes


def expanded(reply: JsonObject) -> JsonObject:
    """Return ``reply`` with every shared payload written out on each rung that sends it."""
    route = cast("list[JsonObject]", reply["route"])
    entries: list[JsonObject] = []
    for entry in route:
        if UPSTREAM_PAYLOAD_FROM in entry:
            source = route[cast(int, entry[UPSTREAM_PAYLOAD_FROM])]
            entry = {key: value for key, value in entry.items() if key != UPSTREAM_PAYLOAD_FROM}
            entry["upstream_payload"] = source["upstream_payload"]
        entries.append(entry)
    return {**reply, "route": entries}


def _content(value: object) -> object:
    """Drop the members that identify one admission, recursively."""
    if isinstance(value, dict):
        return {key: _content(item) for key, item in value.items() if key not in _PER_REQUEST_KEYS}
    if isinstance(value, list):
        return [_content(item) for item in value]
    return value


def admit_bytes(control: NativeControlPlane, raw_key: str, body: str, surface: str) -> str:
    """Admit as the data plane does: the body as raw bytes beside the argument."""
    argument = json.dumps({"raw_key": raw_key, "surface": surface})
    return control.admit(argument, body.encode())


def admit_inline(control: NativeControlPlane, raw_key: str, body: str, surface: str) -> str:
    """Admit as a direct caller does: the body as text inside the argument."""
    return control.admit(json.dumps({"raw_key": raw_key, "body": body, "surface": surface}))


def _outcome(
    control: NativeControlPlane, admit: Callable[[], str]
) -> tuple[object, int | None, object]:
    """Run one admission; return its content, first reservation and first start reply.

    A refusal returns its public error instead.
    """
    try:
        text = admit()
    except NativeBridgeError as exc:
        return ("refused", exc.public_error_json), None, None
    reply = expanded(json.loads(text))
    request_id = cast(str, reply["request_id"])
    entry = control._accounting.entry(request_id)
    assert entry is not None
    started = json.loads(
        control.start_attempt(json.dumps({"request_id": request_id, "attempt_ordinal": 0}))
    )
    reserved = entry.reserved_input_tokens()
    # The reservation equals a fresh, memo-free count of the request it reserves.
    assert reserved == worst_case_input_tokens(entry.request)
    control.abandon(json.dumps({"request_id": request_id}))
    return _content(reply), reserved, _content(started)


def _claude_code_body(turns: int = 40) -> str:
    """A Claude Code-shaped Messages body: system blocks, tools, tool history, thinking."""
    messages: list[JsonObject] = [{"role": "user", "content": "Refactor the handler."}]
    for turn in range(turns):
        call_id = f"toolu_{turn:04d}"
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": f"Reading module {turn}."},
                    {
                        "type": "tool_use",
                        "id": call_id,
                        "name": "Read",
                        "input": {"path": f"src/module_{turn}.py"},
                    },
                ],
            }
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call_id,
                        "content": f"def handler_{turn}(event):\n    return event\n" * 40,
                    }
                ],
            }
        )
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Apply it.", "cache_control": {"type": "ephemeral"}}
            ],
        }
    )
    return json.dumps(
        {
            "model": "coding",
            "max_tokens": 16_000,
            "stream": True,
            "system": [
                {"type": "text", "text": "You are a coding agent. " * 200},
                {
                    "type": "text",
                    "text": "Workspace facts. " * 100,
                    "cache_control": {"type": "ephemeral"},
                },
            ],
            "tools": [
                {
                    "name": "Read",
                    "description": "Read one file. " * 30,
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                }
            ],
            "messages": messages,
        }
    )


def _chat_history_body(turns: int = 30) -> str:
    """A tool-using Chat Completions body with a long history."""
    messages: list[JsonObject] = [{"role": "system", "content": "You are a coding agent."}]
    messages.append({"role": "user", "content": "Refactor the handler."})
    for turn in range(turns):
        call_id = f"call_{turn}"
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "read", "arguments": f'{{"path":"m{turn}.py"}}'},
                    }
                ],
            }
        )
        messages.append(
            {"role": "tool", "tool_call_id": call_id, "content": "def f():\n    pass\n" * 40}
        )
    messages.append({"role": "user", "content": "Apply it."})
    return json.dumps(
        {
            "model": "coding",
            "stream": True,
            "max_completion_tokens": 8_000,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "read",
                        "description": "Read one file.",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                        },
                    },
                }
            ],
            "messages": messages,
        }
    )


def _responses_body(turns: int = 30) -> str:
    """A tool-using Responses body with function-call history."""
    items: list[JsonObject] = [{"role": "user", "content": "Refactor the handler."}]
    for turn in range(turns):
        call_id = f"call_{turn}"
        items.append(
            {
                "type": "function_call",
                "call_id": call_id,
                "name": "read",
                "arguments": f'{{"path":"m{turn}.py"}}',
            }
        )
        items.append(
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": "def f():\n    pass\n" * 40,
            }
        )
    items.append({"role": "user", "content": "Apply it."})
    return json.dumps(
        {
            "model": "coding",
            "stream": True,
            "instructions": "You are a coding agent.",
            "max_output_tokens": 8_000,
            "tools": [
                {
                    "type": "function",
                    "name": "read",
                    "description": "Read one file.",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                }
            ],
            "input": items,
        }
    )


@pytest.fixture
def mixed_pool(tmp_path: Path) -> tuple[NativeControlPlane, str]:
    """A control plane over the mixed-encoding pool."""
    raw_key = configure_pool(tmp_path, MIXED_PROVIDERS)
    control = NativeControlPlane(
        load_gateway_components(tmp_path, environment=pool_environment(len(MIXED_PROVIDERS)))
    )
    return control, raw_key


@pytest.mark.parametrize(
    ("surface", "body"),
    [
        ("messages", _claude_code_body()),
        ("chat", _chat_history_body()),
        ("responses", _responses_body()),
    ],
    ids=["messages", "chat", "responses"],
)
def test_reused_admission_matches_the_reference_on_a_mixed_route(
    mixed_pool: tuple[NativeControlPlane, str],
    monkeypatch: pytest.MonkeyPatch,
    surface: str,
    body: str,
) -> None:
    """Same reply, payloads, reservation and first start on every surface and wire."""
    control, raw_key = mixed_pool
    with reference_admission(monkeypatch) as passes:
        reference = _outcome(control, lambda: admit_inline(control, raw_key, body, surface))
    reference_passes = len(passes)
    text = admit_bytes(control, raw_key, body, surface)
    reply = json.loads(text)
    control.abandon(json.dumps({"request_id": reply["request_id"]}))
    reused = _outcome(control, lambda: admit_bytes(control, raw_key, body, surface))
    assert reused == reference
    route = cast("list[JsonObject]", reply["route"])
    dialects = {cast(str, entry["dialect"]) for entry in route}
    assert len(route) >= len(MIXED_PROVIDERS) - 1
    assert {"anthropic_messages", "openai_compatible"} <= dialects
    # Each Messages-wire and OpenAI-compatible pair shares one payload in the reply.
    shared = [entry for entry in route if UPSTREAM_PAYLOAD_FROM in entry]
    assert len(shared) == 2
    assert len(text) < len(json.dumps(expanded(reply)))
    if surface == "messages":
        # The start frame's count and the reservation were two passes; now one.
        assert reference_passes == 2


@pytest.mark.parametrize("surface", ["messages", "chat"])
def test_a_refusal_is_the_same_refusal(
    mixed_pool: tuple[NativeControlPlane, str],
    monkeypatch: pytest.MonkeyPatch,
    surface: str,
) -> None:
    """A request no rung can serve is refused with the identical public error."""
    control, raw_key = mixed_pool
    body = json.loads(_claude_code_body(2) if surface == "messages" else _chat_history_body(2))
    if surface == "messages":
        body["thinking"] = {"type": "enabled", "budget_tokens": 100_000_000}
    else:
        body["messages"].insert(2, {"role": "assistant", "content": None})
    text = json.dumps(body)
    with reference_admission(monkeypatch):
        reference = _outcome(control, lambda: admit_inline(control, raw_key, text, surface))
    reused = _outcome(control, lambda: admit_bytes(control, raw_key, text, surface))
    refusal = reference[0]
    assert isinstance(refusal, tuple) and refusal[0] == "refused"
    assert reused == reference


def test_reasoning_history_strips_the_same_way(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A continuation with stale and active sealed reasoning admits identically.

    The first carrier turn precedes a later user turn (stale: stripped before
    capture and dispatch); the second follows it (active: unsealed onto the
    issuing rung).
    """
    _manager, raw_key = _configured_gateway(
        tmp_path,
        base_url="https://api.fireworks.ai/inference/v1",
        capabilities=ModelCapabilities(supports_tools=True, maximum_output_tokens=128_000),
    )
    control = NativeControlPlane(
        load_gateway_components(tmp_path, environment={"TEST_PROVIDER_KEY": "fireworks-secret"})
    )
    first_carrier = _seal_settled_tool_turn(
        control,
        _admit_started(control, raw_key, _chat_body()),
        content="stale private reasoning",
        call_id="call-one",
        name="lookup",
        raw_arguments="{}",
    )
    stale_turn = _carrier_tool_turn(first_carrier, "call-one", "lookup", "{}")
    user: JsonObject = {"role": "user", "content": "hi"}
    later: JsonObject = {"role": "user", "content": "now the next task"}
    second_started = _admit_started(
        control, raw_key, json.dumps({"model": "coding", "messages": [user, *stale_turn, later]})
    )
    second_carrier = _seal_settled_tool_turn(
        control,
        second_started,
        content="active private reasoning",
        call_id="call-two",
        name="bash",
        raw_arguments="{}",
    )
    active_turn = _carrier_tool_turn(second_carrier, "call-two", "bash", "{}")
    body = json.dumps({"model": "coding", "messages": [user, *stale_turn, later, *active_turn]})
    with reference_admission(monkeypatch):
        reference = _outcome(control, lambda: admit_inline(control, raw_key, body, "chat"))
    reused = _outcome(control, lambda: admit_bytes(control, raw_key, body, "chat"))
    assert reused == reference
    sent = json.dumps(reused[0])
    assert "stale private reasoning" not in sent
    assert "active private reasoning" in sent
