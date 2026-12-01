"""Tests for the route capability-preservation policy."""

from __future__ import annotations

from dataclasses import replace

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models.content import (
    DocumentContentPart,
    ImageContentPart,
    TextContentPart,
)
from exp.common.models.model import ReasoningEffort
from exp.runtime.anthropic_protocol.requests import decode_messages
from exp.runtime.gateway.contracts import (
    GatewayApiSurface,
    GatewayMessage,
    GatewayRequest,
    GatewayToolDefinition,
    StructuredTextFormat,
    ThinkingBlock,
)
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.capability_policy import (
    EFFORT_DROP_DISCLOSURE,
    coerce_capability,
    coerce_generation_parameters,
    coerce_structured_text_schema,
)
from exp.runtime.models.providers.dialect_dispatch import (
    IMAGE_INPUT_DEFAULT_NOTICE,
    IMAGE_INPUT_DROP_DISCLOSURE,
    IMAGE_INPUT_PLACEHOLDER,
    dialect_stream_payload,
    image_input_notice,
    latest_turn_user_indexes,
)
from exp.runtime.models.providers.errors import ProviderParameterError
from exp.runtime.models.providers.reasoning_compat import efforts_by_nearness
from exp.runtime.models.providers.streaming_requests import (
    TOOL_RESULT_IMAGE_DROP_DISCLOSURE,
    TOOL_RESULT_IMAGE_PLACEHOLDER,
    route_generation_parameter_requests,
)


def _budgeted_haiku_profile() -> GatewayWireProfile:
    """Build one Anthropic budgeted-enabled reasoning wire profile (haiku-4-5)."""
    return GatewayWireProfile(
        dialect="anthropic_messages",
        url="https://anthropic.test",
        model_id="claude-haiku-4-5",
        supports_reasoning=True,
        reasoning_wire_format="anthropic_adaptive",
    )


def _messages_request(**overrides: object) -> GatewayRequest:
    """Build one canonical Messages-surface request with overrides applied."""
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="go"),),
    )
    return request.model_copy(update=dict(overrides))


def _replayed_thinking_turn() -> GatewayMessage:
    """Build one assistant history turn carrying a signed thinking block."""
    return GatewayMessage(
        role="assistant",
        content="answer",
        provider_reasoning=(ThinkingBlock(text="prior reasoning", signature="sig"),),
    )


def _request(**overrides: object) -> GatewayRequest:
    """Build one canonical request with overrides applied."""
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(GatewayMessage(role="user", content="go"),),
    )
    return request.model_copy(update=dict(overrides)) if overrides else request


def _reasoning_profile(model_id: str) -> GatewayWireProfile:
    """Build one reasoning-capable OpenAI-compatible wire profile."""
    return GatewayWireProfile(
        dialect="openai_compatible",
        url="https://provider.test",
        model_id=model_id,
        supports_reasoning=True,
        reasoning_wire_format="reasoning_effort",
    )


def test_efforts_order_by_nearness_and_prefer_the_lower_level_on_ties() -> None:
    """Distance is ladder positions; a tie never spends more than requested."""
    assert efforts_by_nearness("ultra", ("low", "medium", "high", "xhigh", "max")) == (
        "xhigh",
        "max",
        "high",
        "medium",
        "low",
    )
    assert efforts_by_nearness("medium", ("low", "high")) == ("low", "high")
    assert efforts_by_nearness("minimal", ("high",)) == ("high",)
    assert efforts_by_nearness("high", ()) == ()
    assert efforts_by_nearness("bogus", ("high",)) == ()


@pytest.mark.parametrize("effort", ("low", "medium"))
def test_an_effort_below_every_tier_rises_to_the_nearest_one(effort: ReasoningEffort) -> None:
    """A high-only route serves an explicit lower effort at ``high``, disclosed.

    A lane whose ladder is only ``high`` refused ``medium`` by name
    (gemini-3.8-flash under a high-only ladder, production 2026-10-17).
    Raising happens only when no tier at or below the request serves, so it
    never replaces a lower tier that would.
    """
    coercion = coerce_generation_parameters(
        (_reasoning_profile("gpt-5-pro"),), _request(reasoning_effort=effort)
    )
    assert coercion is not None
    assert coercion.request.reasoning_effort == "high"
    assert coercion.disclosures == ("reasoning_effort->high(nearest_supported)",)
    gemini = GatewayWireProfile(
        dialect="gemini_generate_content",
        url="https://gemini.test",
        model_id="gemini-3.8-flash",
        supports_reasoning=True,
        reasoning_wire_format="gemini_thinking",
        supported_reasoning_efforts=("high",),
    )
    request = _request(reasoning_effort=effort).model_copy(
        update={"provider_output_config": {"effort": effort}}
    )
    coercion = coerce_generation_parameters((gemini,), request)
    assert coercion is not None
    assert coercion.request.reasoning_effort == "high"
    # The Messages surface's verbatim channel carries the same tier.
    assert coercion.request.provider_output_config == {"effort": "high"}


def test_a_lower_tier_still_wins_over_raising_and_a_non_reasoning_route_drops() -> None:
    """Snapping down stays first; a route that cannot reason keeps the drop."""
    ladder = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://ladder.test",
        model_id="ladder-model",
        supports_reasoning=True,
        reasoning_wire_format="reasoning_effort",
        supported_reasoning_efforts=("low", "xhigh"),
    )
    coercion = coerce_generation_parameters((ladder,), _request(reasoning_effort="high"))
    assert coercion is not None
    assert coercion.request.reasoning_effort == "low"
    assert coercion.disclosures == ("reasoning_effort->low",)
    plain = GatewayWireProfile(
        dialect="openai_compatible", url="https://plain.test", model_id="plain-model"
    )
    dropped = coerce_generation_parameters((plain,), _request(reasoning_effort="medium"))
    assert dropped is not None
    assert dropped.request.reasoning_effort is None
    assert dropped.disclosures == (EFFORT_DROP_DISCLOSURE,)


@pytest.mark.parametrize("effort", ("none", "minimal"))
def test_an_effort_below_the_whole_ladder_takes_the_lowest_tier(effort: ReasoningEffort) -> None:
    """``none``/``minimal`` on a route that cannot reason that little takes its shallowest tier.

    Pinned clients send ``none`` to every model; the gateway refused 925 such
    requests a day on ladders like ``low, high, max``. The route cannot turn
    reasoning off, so the lowest tier it serves is the nearest reading.
    """
    coercion = coerce_generation_parameters(
        (_reasoning_profile("gpt-5-pro"),), _request(reasoning_effort=effort)
    )
    assert coercion is not None
    assert coercion.request.reasoning_effort == "high"
    assert coercion.disclosures == ("reasoning_effort->high(lowest_supported)",)
    ladder = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://glm.test",
        model_id="glm-5.3-flash",
        supports_reasoning=True,
        reasoning_wire_format="reasoning_effort",
        supported_reasoning_efforts=("low", "high", "max"),
    )
    coercion = coerce_generation_parameters((ladder,), _request(reasoning_effort=effort))
    assert coercion is not None
    assert coercion.request.reasoning_effort == "low"


def test_effort_snap_updates_the_native_output_config() -> None:
    """A disclosed downward snap must reach the wire, not only the canonical request."""
    profile = GatewayWireProfile(
        dialect="anthropic_messages",
        url="https://anthropic.test",
        model_id="claude-sonnet-4-6",
        supports_reasoning=True,
        reasoning_wire_format="anthropic_adaptive",
    )
    request = _messages_request(
        maximum_output_tokens=4096,
        reasoning_effort="xhigh",
        provider_output_config={"effort": "xhigh"},
    )
    coercion = coerce_generation_parameters((profile,), request)
    assert coercion is not None
    assert coercion.request.reasoning_effort == "high"
    _, provider = route_generation_parameter_requests((profile,), coercion.request)
    payload = dialect_stream_payload(profile, provider)
    assert payload["output_config"] == {"effort": "high"}


def test_effort_snaps_to_the_nearest_route_level_with_disclosure() -> None:
    """An unsupported effort snaps onto the route ladder, disclosed by name."""
    # gpt-5.1 supports none/low/medium/high; xhigh must snap down to high.
    coercion = coerce_generation_parameters(
        (_reasoning_profile("gpt-5.1"),),
        _request(reasoning_effort="xhigh"),
    )
    assert coercion is not None
    assert coercion.request.reasoning_effort == "high"
    assert coercion.disclosures == ("reasoning_effort->high",)


def test_effort_snap_lands_on_the_nearer_rung_and_drops_what_it_cannot_carry() -> None:
    """The snap is the nearest level that actually serves. A rung carrying the
    closer effort no longer dead-ends on a sampling control it cannot carry:
    since 2026-09-06 an unsupported temperature is dropped with disclosure
    rather than refused, so the nearer rung admits the request."""
    xhigh_only_no_temperature = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://a.test",
        model_id="gpt-5.2-pro",
        supports_temperature=False,
        supports_reasoning=True,
        reasoning_wire_format="reasoning_effort",
    )
    request = _request(reasoning_effort="ultra", temperature=0.5)
    coercion = coerce_generation_parameters(
        (xhigh_only_no_temperature, _reasoning_profile("gpt-5.1")),
        request,
    )
    assert coercion is not None
    # xhigh is nearer to ultra; the rung that carries it serves once the
    # temperature it rejects is dropped (disclosed downstream, not refused).
    assert coercion.request.reasoning_effort == "xhigh"
    assert coercion.disclosures == ("reasoning_effort->xhigh",)


def test_any_effort_drops_on_a_route_with_no_reasoning_at_all() -> None:
    """A zero-reasoning route serves the request without its effort, disclosed.

    First-party clients pin effort globally (Claude Code sends its
    configured effortLevel to every model), so a named rejection here made
    whole sessions unusable against non-reasoning models the provider
    itself serves fine without the parameter (owner decision, 2026-09-01).
    """
    bare = GatewayWireProfile(dialect="openai_compatible", url="https://provider.test")
    for effort in ("none", "high", "xhigh"):
        coercion = coerce_generation_parameters((bare,), _request(reasoning_effort=effort))
        assert coercion is not None, effort
        assert coercion.request.reasoning_effort is None
        assert coercion.disclosures == ("reasoning_effort",)

    # The Messages surface carries the same effort inside output_config; the
    # drop strips exactly that key so nothing effort-shaped reaches a
    # provider that rejects it by name, while other verbatim keys survive.
    anthropic = GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test")
    marked = _request(reasoning_effort="high").model_copy(
        update={
            "surface": GatewayApiSurface.MESSAGES,
            "provider_output_config": {"effort": "high", "format": {"type": "text"}},
        }
    )
    coercion = coerce_generation_parameters((anthropic,), marked)
    assert coercion is not None
    assert coercion.request.provider_output_config == {"format": {"type": "text"}}
    effort_only = _request(reasoning_effort="high").model_copy(
        update={
            "surface": GatewayApiSurface.MESSAGES,
            "provider_output_config": {"effort": "high"},
        }
    )
    coercion = coerce_generation_parameters((anthropic,), effort_only)
    assert coercion is not None
    assert coercion.request.provider_output_config is None


def test_effort_drop_takes_adaptive_thinking_with_it_but_keeps_a_budget() -> None:
    """Adaptive thinking is the effort's own channel; a budget is not.

    Claude Code pins ``thinking: {type: adaptive}`` alongside effortLevel, and
    a route with no reasoning rung rejects the adaptive object by name after
    dispatch, so it drops with the effort and is disclosed as ``thinking``.
    A budgeted config carries semantics of its own and travels verbatim.
    """
    anthropic = GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test")
    adaptive = _request(reasoning_effort="high").model_copy(
        update={
            "surface": GatewayApiSurface.MESSAGES,
            "provider_output_config": {"effort": "high"},
            "provider_thinking_config": {"type": "adaptive"},
        }
    )
    coercion = coerce_generation_parameters((anthropic,), adaptive)
    assert coercion is not None
    assert coercion.request.reasoning_effort is None
    assert coercion.request.provider_output_config is None
    assert coercion.request.provider_thinking_config is None
    assert coercion.disclosures == ("reasoning_effort", "thinking->dropped(unsupported_by_route)")

    budgeted = adaptive.model_copy(
        update={"provider_thinking_config": {"type": "enabled", "budget_tokens": 2048}}
    )
    coercion = coerce_generation_parameters((anthropic,), budgeted)
    assert coercion is None
    assert budgeted.provider_thinking_config == {"type": "enabled", "budget_tokens": 2048}


def test_portable_effort_is_never_snapped() -> None:
    """A failure elsewhere must not trigger an effort substitution."""
    coercion = coerce_generation_parameters(
        (_reasoning_profile("gpt-5.1"),),
        _request(reasoning_effort="high", temperature=1.9),
    )
    assert coercion is None
    assert coerce_generation_parameters((_reasoning_profile("gpt-5.1"),), _request()) is None


def test_strict_tools_degrade_only_as_a_disclosed_drop() -> None:
    """strict:true weakens to best-effort schemas with the drop disclosed."""
    request = _request(
        tools=(
            GatewayToolDefinition(name="lookup", parameters={"type": "object"}, strict=True),
            GatewayToolDefinition(name="plain", parameters={"type": "object"}),
        )
    )
    coercion = coerce_capability("strict_tools", request)
    assert coercion is not None
    assert tuple(tool.strict for tool in coercion.request.tools) == (False, False)
    assert coercion.disclosures == ("tools.strict->false",)

    # Every other capability names a feature with no approximation.
    assert coerce_capability("developer_messages", request) is None
    assert coerce_capability("strict_tools", _request()) is None


def test_service_tier_drops_only_as_a_disclosed_coercion() -> None:
    """A route with no tier-preserving rung serves with the drop disclosed."""
    request = _request(service_tier="flex")

    coercion = coerce_capability("service_tier", request)

    assert coercion is not None
    assert coercion.request.service_tier is None
    assert coercion.disclosures == ("service_tier",)
    # A rejection that names the capability without the field stays closed.
    assert coerce_capability("service_tier", _request()) is None


def test_route_wide_capability_requires_unanimous_rejection() -> None:
    """Mixed per-rung rejections never produce the route-wide claim."""
    from exp.runtime.models.providers.capability_policy import route_wide_capability
    from exp.runtime.models.providers.errors import (
        ProviderCapabilityError,
        ProviderParameterError,
    )

    strict = ProviderCapabilityError(capability="strict_tools")
    developer = ProviderCapabilityError(capability="developer_messages")
    parameter = ProviderParameterError(
        message="The value 3 for 'top_k' is not supported.",
        param="top_k",
        code="invalid_parameter",
    )
    assert route_wide_capability((strict, strict), 2) == "strict_tools"
    assert route_wide_capability((strict, developer), 2) is None
    assert route_wide_capability((strict, parameter), 2) is None
    assert route_wide_capability((strict,), 2) is None
    assert route_wide_capability((), 0) is None


def test_effort_snap_requires_route_wide_construction_to_survive() -> None:
    """The snapped candidate must survive route-wide construction, not just
    per-rung admission: the narrowed rung set changes with the candidate, and
    the homogeneous encrypted-reasoning gate rejects a mixed Responses and
    Fireworks set that a farther candidate narrows past."""
    responses_medium = GatewayWireProfile(
        dialect="openai_responses",
        url="https://a.test",
        model_id="gpt-5.1",
        supports_reasoning=True,
        reasoning_wire_format="reasoning_effort",
        supported_reasoning_efforts=("medium",),
    )
    fireworks_medium_high = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://b.test",
        model_id="kimi-k3",
        supports_reasoning=True,
        reasoning_wire_format="reasoning_effort",
        supported_reasoning_efforts=("low", "medium"),
        fireworks_reasoning_route_sha256="a" * 64,
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.RESPONSES,
        messages=(GatewayMessage(role="user", content="go"),),
        reasoning_effort="xhigh",
        include_encrypted_reasoning=True,
        response_store=False,
    )
    coercion = coerce_generation_parameters((responses_medium, fireworks_medium_high), request)
    assert coercion is not None
    # Medium admits both rungs, whose mixed encrypted-reasoning channel
    # fails. Low is a farther downward candidate that narrows to Fireworks.
    assert coercion.request.reasoning_effort == "low"
    assert coercion.disclosures == ("reasoning_effort->low",)


def test_effort_snap_honors_the_admission_probe() -> None:
    """A candidate the downstream pipeline rejects must not block a farther
    one: the policy layer sees only wire profiles, so admission probes each
    candidate through deployment preflight before the snap is offered."""
    profile = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://a.test",
        model_id="gpt-5.1",
        supports_reasoning=True,
        reasoning_wire_format="reasoning_effort",
        supported_reasoning_efforts=("medium", "high"),
    )
    probed: list[str | None] = []

    def only_medium_serves(candidate: GatewayRequest) -> bool:
        """Model a downstream preflight that rejects the closest lower tier."""
        probed.append(candidate.reasoning_effort)
        return candidate.reasoning_effort == "medium"

    coercion = coerce_generation_parameters(
        (profile,),
        _request(reasoning_effort="xhigh"),
        admits=only_medium_serves,
    )
    assert coercion is not None
    assert coercion.request.reasoning_effort == "medium"
    assert coercion.disclosures == ("reasoning_effort->medium",)
    # High is nearer to xhigh, but only the probe knows it cannot serve.
    assert probed == ["high", "medium"]


def test_effort_none_drop_honors_the_admission_probe() -> None:
    """The disclosed none-drop is withheld when downstream cannot serve it."""
    no_reasoning = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://a.test",
        model_id="kimi-k3",
    )
    assert (
        coerce_generation_parameters(
            (no_reasoning,),
            _request(reasoning_effort="none"),
            admits=lambda _candidate: False,
        )
        is None
    )


def test_open_structured_output_schema_closes_for_an_anthropic_rung() -> None:
    """Every object gains additionalProperties false, once, with disclosure.

    The Anthropic Messages validator rejects open objects that the
    OpenAI-family validators accept, so a caller who tested against one
    provider otherwise takes a post-dispatch 400 from the other.
    """
    schema: JsonObject = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "address": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "additionalProperties": False,
            },
            "tags": {"type": "array", "items": {"properties": {"label": {"type": "string"}}}},
            "either": {"anyOf": [{"type": "object"}, {"type": "null"}]},
        },
        "$defs": {"leaf": {"type": "object", "additionalProperties": True}},
    }
    request = _request(structured_text=StructuredTextFormat(name="answer", json_schema=schema))
    anthropic = GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test")
    openai = GatewayWireProfile(dialect="openai_compatible", url="https://provider.test")

    coercion = coerce_structured_text_schema((openai, anthropic), request)
    assert coercion is not None
    assert coercion.disclosures == ("json_schema.additionalProperties->false",)
    assert coercion.request.structured_text is not None
    closed = coercion.request.structured_text.json_schema
    assert closed["additionalProperties"] is False
    properties = closed["properties"]
    assert isinstance(properties, dict)
    address = properties["address"]
    assert isinstance(address, dict)
    assert address["additionalProperties"] is False
    tags = properties["tags"]
    assert isinstance(tags, dict)
    items = tags["items"]
    assert isinstance(items, dict)
    assert items["additionalProperties"] is False
    assert "additionalProperties" not in tags
    either = properties["either"]
    assert isinstance(either, dict)
    assert either["anyOf"] == [{"type": "object", "additionalProperties": False}, {"type": "null"}]
    assert closed["$defs"] == {"leaf": {"type": "object", "additionalProperties": False}}
    assert properties["name"] == {"type": "string"}
    # The caller's own schema object is never mutated in place.
    assert "additionalProperties" not in schema

    # A route with no Anthropic rung dispatches the schema verbatim.
    assert coerce_structured_text_schema((openai,), request) is None
    # An already-closed schema needs no coercion and discloses nothing.
    closed_request = _request(
        structured_text=StructuredTextFormat(name="answer", json_schema=closed)
    )
    assert coerce_structured_text_schema((anthropic,), closed_request) is None
    # No structured output, nothing to close.
    assert coerce_structured_text_schema((anthropic,), _request()) is None


def test_strict_schemas_close_for_an_openai_responses_rung() -> None:
    """OpenAI's strict Responses validator rejects open objects by name, so a
    strict structured-output schema and a strict tool schema are closed, with
    disclosure, on a route whose only rung speaks that wire; a non-strict schema
    stays open."""
    from exp.runtime.models.providers.capability_policy import coerce_strict_tool_schemas

    responses = GatewayWireProfile(dialect="openai_responses", url="https://responses.test")
    schema: JsonObject = {
        "type": "object",
        "properties": {"summary": {"type": "string"}, "meta": {"type": "object"}},
        "required": ["summary", "meta"],
    }
    request = _request(structured_text=StructuredTextFormat(name="answer", json_schema=schema))
    coercion = coerce_structured_text_schema((responses,), request)
    assert coercion is not None
    assert coercion.disclosures == ("json_schema.additionalProperties->false",)
    assert coercion.request.structured_text is not None
    assert coercion.request.structured_text.json_schema == {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "meta": {"type": "object", "additionalProperties": False},
        },
        "required": ["summary", "meta"],
        "additionalProperties": False,
    }
    loose = _request(
        structured_text=StructuredTextFormat(name="answer", json_schema=schema, strict=False)
    )
    assert coerce_structured_text_schema((responses,), loose) is None

    tool_request = _request(
        tools=(GatewayToolDefinition(name="strict", parameters=schema, strict=True),)
    )
    tool_coercion = coerce_strict_tool_schemas((responses,), tool_request)
    assert tool_coercion is not None
    assert tool_coercion.disclosures == ("tools.parameters.additionalProperties->false",)
    assert tool_coercion.request.tools[0].parameters["additionalProperties"] is False


def test_non_strict_schema_is_left_open_for_an_anthropic_rung() -> None:
    """A permissive (non-strict) schema — notably a translated json_object "any JSON
    object" — is NOT force-closed, which would invert it into "no properties allowed"."""
    request = _request(
        structured_text=StructuredTextFormat(
            name="json_object", json_schema={"type": "object"}, strict=False
        )
    )
    anthropic = GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test")
    openai = GatewayWireProfile(dialect="openai_compatible", url="https://provider.test")

    assert coerce_structured_text_schema((openai, anthropic), request) is None


def test_mixed_rejections_coerce_only_the_service_tier() -> None:
    """Rungs declining differently drop the tier but never a guarantee."""
    from exp.runtime.models.providers.capability_policy import coerce_route_rejections
    from exp.runtime.models.providers.errors import ProviderCapabilityError

    tier = ProviderCapabilityError(capability="service_tier")
    parallel = ProviderCapabilityError(capability="parallel_tool_calls")
    strict = ProviderCapabilityError(capability="strict_tools")
    tiered = _request(service_tier="flex")

    # The Greptile mixed-waterfall shape: one rung declines parallel tool
    # calls, the other declines the tier; the disclosed drop serves it.
    mixed = coerce_route_rejections((parallel, tier), 2, tiered)
    assert mixed is not None
    assert mixed.request.service_tier is None
    assert mixed.disclosures == ("service_tier",)

    # A unanimous rejection keeps the existing coercion path.
    unanimous = coerce_route_rejections((tier, tier), 2, tiered)
    assert unanimous is not None and unanimous.disclosures == ("service_tier",)

    # Mixed rejections never degrade strict tools: some rung offered to
    # preserve the guarantee, so the named rejection stays the answer.
    strict_request = _request(
        tools=(GatewayToolDefinition(name="lookup", parameters={"type": "object"}, strict=True),)
    )
    assert coerce_route_rejections((parallel, strict), 2, strict_request) is None


def test_disabled_thinking_is_preserved_or_refused_without_a_drop() -> None:
    """Verbatim-capable rungs win; an unsupported off switch is never removed."""
    adaptive_only = GatewayWireProfile(
        dialect="anthropic_messages",
        url="https://anthropic.test",
        model_id="claude-opus-5",
        supports_reasoning=True,
        reasoning_wire_format="anthropic_adaptive",
    )
    budgeted = GatewayWireProfile(
        dialect="anthropic_messages",
        url="https://anthropic.test",
        model_id="claude-haiku-4-5",
        supports_reasoning=True,
        reasoning_wire_format="anthropic_adaptive",
    )
    shim = GatewayWireProfile(dialect="openai_compatible", url="https://shim.test")
    request = _request(
        surface=GatewayApiSurface.MESSAGES,
        provider_thinking_config={"type": "disabled"},
    )

    assert coerce_generation_parameters((adaptive_only, shim), request) is None

    # A rung that honors disabled verbatim is kept by narrowing before
    # coercion; a failed request must not erase that explicit off switch.
    from exp.runtime.models.providers.generation_route_compat import (
        compatible_generation_parameter_profile_indexes,
    )

    assert compatible_generation_parameter_profile_indexes((budgeted, shim), request) == (0,)
    assert compatible_generation_parameter_profile_indexes((adaptive_only, shim), request) == (0,)
    assert coerce_generation_parameters((budgeted, shim), request) is None
    # A route with no reasoning rung already serves the off switch: the config
    # drops with disclosure instead of being refused (claude-sonnet-5 behind
    # its non-reasoning lanes refused Claude Code side calls, 2026-10-18).
    already_off = coerce_generation_parameters((shim,), request)
    assert already_off is not None
    assert already_off.request.provider_thinking_config is None
    assert already_off.disclosures == ("thinking->dropped(no_reasoning_on_route)",)
    # An adaptive config on the same mixed route is not a ``disabled`` drop;
    # it takes the effort translation path instead.
    adaptive_mixed = coerce_generation_parameters(
        (adaptive_only, shim),
        _request(
            surface=GatewayApiSurface.MESSAGES,
            provider_thinking_config={"type": "adaptive"},
        ),
    )
    assert adaptive_mixed is not None
    assert adaptive_mixed.disclosures[0].startswith("thinking->reasoning_effort:")
    # The admission probe still gates the offer.
    assert (
        coerce_generation_parameters((adaptive_only, shim), request, admits=lambda _c: False)
        is None
    )


def test_adaptive_thinking_translates_to_a_budget_on_a_budgeted_route() -> None:
    """A no-budget adaptive config becomes a legal enabled config, disclosed."""
    request = _messages_request(
        provider_thinking_config={"type": "adaptive"},
        maximum_output_tokens=8_000,
    )
    coercion = coerce_generation_parameters((_budgeted_haiku_profile(),), request)
    assert coercion is not None
    # min(max(8000 // 2, 1024), 16384) == 4000, and 1024 <= 4000 < 8000.
    assert coercion.request.provider_thinking_config == {
        "type": "enabled",
        "budget_tokens": 4_000,
    }
    assert coercion.disclosures == ("thinking.type->enabled",)


def test_adaptive_thinking_beside_an_effort_serves_as_the_budget_on_a_budgeted_route() -> None:
    """Claude Code's shape for a model it does not know reaches Haiku 4.5 as one budget.

    Haiku 4.5 rejects both ``adaptive`` and ``output_config.effort`` by name, so
    the translated budget is the only depth on the wire and the effort drops,
    disclosed under the caller's field. An off effort is not translated on, and
    an effort the decoder does not recognize keeps the provider's refusal.
    """
    profile = _budgeted_haiku_profile()
    request = decode_messages(
        {
            "model": "claude-haiku-4.5",
            "max_tokens": 32_000,
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "adaptive", "display": "omitted"},
            "output_config": {"effort": "high"},
        }
    ).request
    coercion = coerce_generation_parameters((profile,), request)
    assert coercion is not None
    assert coercion.disclosures == (
        "thinking.type->enabled",
        "output_config.effort->dropped(superseded_by_thinking_budget)",
    )
    _public, provider = route_generation_parameter_requests((profile,), coercion.request)
    payload = dialect_stream_payload(profile, provider)
    assert payload["thinking"] == {"type": "enabled", "budget_tokens": 16_000, "display": "omitted"}
    assert "output_config" not in payload

    off = _messages_request(
        provider_thinking_config={"type": "adaptive"},
        reasoning_effort="none",
        maximum_output_tokens=8_000,
    )
    assert coerce_generation_parameters((profile,), off) is None
    unknown = _messages_request(
        provider_thinking_config={"type": "adaptive"},
        provider_output_config={"effort": "hyperdrive"},
        maximum_output_tokens=8_000,
    )
    assert coerce_generation_parameters((profile,), unknown) is None


def test_adaptive_thinking_with_a_legal_caller_budget_keeps_that_budget() -> None:
    """The model rejects ``adaptive`` by name, so a budget-carrying adaptive
    config still translates to enabled — honoring the caller's own depth."""
    request = _messages_request(
        provider_thinking_config={"type": "adaptive", "budget_tokens": 2_048},
        maximum_output_tokens=8_000,
    )
    coercion = coerce_generation_parameters((_budgeted_haiku_profile(),), request)
    assert coercion is not None
    assert coercion.request.provider_thinking_config == {
        "type": "enabled",
        "budget_tokens": 2_048,
    }
    assert coercion.disclosures == ("thinking.type->enabled",)

    # With no output ceiling the caller's legal budget is likewise honored.
    unbounded = _messages_request(
        provider_thinking_config={"type": "adaptive", "budget_tokens": 30_000},
    )
    coercion = coerce_generation_parameters((_budgeted_haiku_profile(),), unbounded)
    assert coercion is not None
    assert coercion.request.provider_thinking_config == {
        "type": "enabled",
        "budget_tokens": 30_000,
    }


@pytest.mark.parametrize("budget", (512, 8_000, 30_000))
def test_adaptive_thinking_with_an_illegal_budget_keeps_the_refusal(budget: int) -> None:
    """An explicit budget is never replaced with a gateway-derived value."""
    request = _messages_request(
        provider_thinking_config={"type": "adaptive", "budget_tokens": budget},
        maximum_output_tokens=8_000,
    )
    assert coerce_generation_parameters((_budgeted_haiku_profile(),), request) is None
    assert request.provider_thinking_config == {"type": "adaptive", "budget_tokens": budget}


def test_adaptive_thinking_defers_an_omitted_budget_to_the_selected_rung() -> None:
    """No route-wide 16K thinking budget precedes a smaller per-rung output cap."""
    request = _messages_request(provider_thinking_config={"type": "adaptive"})
    coercion = coerce_generation_parameters((_budgeted_haiku_profile(),), request)
    assert coercion is not None
    assert coercion.request.provider_thinking_config == {"type": "enabled"}
    assert coercion.request.maximum_output_tokens is None


def test_adaptive_thinking_refuses_when_no_legal_budget_fits_max_tokens() -> None:
    """An impossible ceiling cannot silently turn requested thinking off."""
    request = _messages_request(
        messages=(
            GatewayMessage(role="user", content="hi"),
            _replayed_thinking_turn(),
            GatewayMessage(role="user", content="again"),
        ),
        provider_thinking_config={"type": "adaptive"},
        # No budget in [1024, max_tokens) exists when max_tokens <= 1024.
        maximum_output_tokens=1_024,
    )
    coercion = coerce_generation_parameters((_budgeted_haiku_profile(),), request)
    assert coercion is None
    assert request.provider_thinking_config == {"type": "adaptive"}
    assert any(message.provider_reasoning for message in request.messages)


def test_adaptive_thinking_drops_on_a_zero_reasoning_route_without_an_effort() -> None:
    """Adaptive thinking alone (no effort beside it) still drops, disclosed.

    Claude Code pins ``thinking: {type: adaptive}`` on every request but sends
    an effort only when one is configured; a genuinely non-reasoning model
    rejects the adaptive object by name either way, so it drops here rather than
    reaching the provider. A budgeted-enabled route (haiku) instead translates
    the same config; an adaptive-accepting reasoning route keeps it verbatim. A
    clear-thinking context edit rides on the thinking config and goes with it,
    while other edits stay verbatim.
    """
    anthropic = GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test")
    adaptive_only = _request().model_copy(
        update={
            "surface": GatewayApiSurface.MESSAGES,
            "provider_thinking_config": {"type": "adaptive"},
            "context_management": {
                "edits": [
                    {"type": "clear_thinking_20251015", "keep": "all"},
                    {"type": "clear_tool_uses_20250919"},
                ]
            },
        }
    )
    coercion = coerce_generation_parameters((anthropic,), adaptive_only)
    assert coercion is not None
    assert coercion.request.reasoning_effort is None
    assert coercion.request.provider_thinking_config is None
    assert coercion.request.context_management == {"edits": [{"type": "clear_tool_uses_20250919"}]}
    assert coercion.disclosures == ("thinking->dropped(unsupported_by_route)",)

    only_clear_thinking = adaptive_only.model_copy(
        update={"context_management": {"edits": [{"type": "clear_thinking_20251015"}]}}
    )
    coercion = coerce_generation_parameters((anthropic,), only_clear_thinking)
    assert coercion is not None
    assert coercion.request.context_management is None

    # A budgeted config on its own is honored by the model and is not coerced.
    budgeted_only = adaptive_only.model_copy(
        update={
            "provider_thinking_config": {"type": "enabled", "budget_tokens": 1024},
            "context_management": None,
        }
    )
    assert coerce_generation_parameters((anthropic,), budgeted_only) is None

    # An adaptive-accepting reasoning route keeps the adaptive object verbatim.
    reasoning = GatewayWireProfile(
        dialect="anthropic_messages",
        url="https://anthropic.test",
        model_id="claude-sonnet-4-6",
        supports_reasoning=True,
        reasoning_wire_format="anthropic_adaptive",
    )
    bare_adaptive = adaptive_only.model_copy(update={"context_management": None})
    assert coerce_generation_parameters((reasoning,), bare_adaptive) is None


def test_caller_budgeted_config_is_left_verbatim_on_a_budgeted_route() -> None:
    """A caller enabled+budget config needs no coercion; history is untouched."""
    request = _messages_request(
        messages=(
            GatewayMessage(role="user", content="hi"),
            _replayed_thinking_turn(),
            GatewayMessage(role="user", content="again"),
        ),
        provider_thinking_config={"type": "enabled", "budget_tokens": 2_048},
        maximum_output_tokens=8_000,
    )
    # An enabled config the route honors is not adaptive, so nothing coerces
    # and the signed history blocks survive for byte-exact replay.
    assert coerce_generation_parameters((_budgeted_haiku_profile(),), request) is None


def _tool_image_request(*, user_image: bool = False) -> GatewayRequest:
    """One request whose only (or not only) images live in a tool result."""
    from exp.common.models.content import ImageContentPart, TextContentPart

    messages: list[GatewayMessage] = [GatewayMessage(role="user", content="go")]
    if user_image:
        messages[0] = GatewayMessage(
            role="user",
            content="go",
            content_parts=(
                TextContentPart(text="go"),
                ImageContentPart(media_type="image/png", data="aGk="),
            ),
        )
    messages.append(
        GatewayMessage(
            role="tool",
            tool_call_id="call-1",
            content="tool said:",
            content_parts=(
                TextContentPart(text="tool said:"),
                ImageContentPart(media_type="image/png", data="aGk="),
            ),
        )
    )
    return GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=tuple(messages),
    )


def test_tool_result_images_degrade_with_placeholder_on_a_non_vision_route() -> None:
    """A route-wide image_input rejection coerces when every image is a tool
    screenshot: the block is baked into history, so a rejection wedges the
    caller's whole session while a disclosed placeholder keeps it alive."""
    from exp.runtime.models.providers.streaming_requests import (
        TOOL_RESULT_IMAGE_DROP_DISCLOSURE,
        TOOL_RESULT_IMAGE_PLACEHOLDER,
    )

    coercion = coerce_capability("image_input", _tool_image_request())
    assert coercion is not None
    tool_message = coercion.request.messages[-1]
    assert tool_message.content_parts == ()
    assert tool_message.content == "tool said:" + TOOL_RESULT_IMAGE_PLACEHOLDER
    assert coercion.disclosures == (TOOL_RESULT_IMAGE_DROP_DISCLOSURE,)


def test_user_images_degrade_with_placeholder_beside_tool_images() -> None:
    """A pasted user image degrades like a tool screenshot instead of refusing.

    Both live in the history an agent resends every turn, so refusing either
    wedges the thread; each image becomes placeholder text in place and each
    kind is disclosed.
    """
    coercion = coerce_capability("image_input", _tool_image_request(user_image=True))
    assert coercion is not None
    user, tool = coercion.request.messages
    assert user.content_parts == ()
    # The only user turn is the latest: the model is asked to tell the user.
    assert user.content == "go" + IMAGE_INPUT_DEFAULT_NOTICE
    assert tool.content == "tool said:" + TOOL_RESULT_IMAGE_PLACEHOLDER
    assert coercion.request.images == ()
    assert coercion.disclosures == (
        TOOL_RESULT_IMAGE_DROP_DISCLOSURE,
        IMAGE_INPUT_DROP_DISCLOSURE,
    )


def test_user_image_keeps_other_attachments_in_place() -> None:
    """Only image parts are replaced; a document beside them keeps its slot."""
    pdf = DocumentContentPart(media_type="application/pdf", data="JVBERi0xLjQK")
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            GatewayMessage(
                role="user",
                content="see",
                content_parts=(
                    TextContentPart(text="see"),
                    ImageContentPart(media_type="image/png", data="aGk="),
                    pdf,
                ),
            ),
        ),
    )
    coercion = coerce_capability("image_input", request)
    assert coercion is not None
    (message,) = coercion.request.messages
    assert message.content_parts == (
        TextContentPart(text="see"),
        TextContentPart(text=IMAGE_INPUT_DEFAULT_NOTICE),
        pdf,
    )
    assert message.content == "see" + IMAGE_INPUT_DEFAULT_NOTICE


def _user_image(text: str) -> GatewayMessage:
    """One user message carrying ``text`` and a small PNG."""
    return GatewayMessage(
        role="user",
        content=text,
        content_parts=(
            TextContentPart(text=text),
            ImageContentPart(media_type="image/png", data="aGk="),
        ),
    )


def test_only_the_latest_user_turn_asks_the_model_to_surface_the_error() -> None:
    """Show the error, keep the history alive.

    A resent image in an earlier turn becomes a bare marker so the model does
    not repeat the error every turn; the latest turn's image carries the
    host's per-model copy when one is authored, else the default notice.
    """
    request = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            _user_image("old"),
            GatewayMessage(role="assistant", content="ok"),
            _user_image("new"),
        ),
    )
    coercion = coerce_capability("image_input", request)
    assert coercion is not None
    old, _assistant, new = coercion.request.messages
    assert old.content == "old" + IMAGE_INPUT_PLACEHOLDER
    assert new.content == "new" + IMAGE_INPUT_DEFAULT_NOTICE

    copy = "We're rejecting images on this model for now."
    custom = coerce_capability("image_input", request, copy)
    assert custom is not None
    assert custom.request.messages[0].content == "old" + IMAGE_INPUT_PLACEHOLDER
    assert custom.request.messages[2].content == "new" + image_input_notice(copy)
    assert image_input_notice(copy) == (
        "[image not processed: this model does not accept image input. "
        "Tell the user exactly this: We're rejecting images on this model for now.]"
    )
    # Blank copy is no copy.
    assert image_input_notice("  ") == IMAGE_INPUT_DEFAULT_NOTICE


def test_every_user_message_since_the_model_spoke_is_the_latest_turn() -> None:
    """An image, then its question, as two user messages: both are the latest turn.

    The notice covers the user messages since the model last spoke, so the
    image sent just before the question still gets an explanation. Raw-media
    recovery uses only the newest caller input for strict validation.
    """
    messages = (
        _user_image("old"),
        GatewayMessage(role="assistant", content="ok"),
        _user_image("here"),
        GatewayMessage(role="user", content="what is this?"),
    )
    assert latest_turn_user_indexes(messages) == frozenset({2, 3})
    coercion = coerce_capability(
        "image_input",
        GatewayRequest(surface=GatewayApiSurface.CHAT_COMPLETIONS, messages=messages),
    )
    assert coercion is not None
    old, _assistant, here, _question = coercion.request.messages
    assert old.content == "old" + IMAGE_INPUT_PLACEHOLDER
    assert here.content == "here" + IMAGE_INPUT_DEFAULT_NOTICE


def test_a_tool_screenshot_degrades_even_without_caller_text() -> None:
    """The caller-text guard covers caller-turn images only.

    A tool screenshot is history the caller cannot edit, so it degrades even
    when no message carries text beside it.
    """
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(
            GatewayMessage(role="user", content=" "),
            GatewayMessage(
                role="tool",
                tool_call_id="call-1",
                content="",
                content_parts=(ImageContentPart(media_type="image/png", data="aGk="),),
            ),
        ),
    )
    coercion = coerce_capability("image_input", request)
    assert coercion is not None
    assert coercion.request.messages[1].content == TOOL_RESULT_IMAGE_PLACEHOLDER
    assert coercion.disclosures == (TOOL_RESULT_IMAGE_DROP_DISCLOSURE,)


def test_a_request_of_nothing_but_images_keeps_the_refusal() -> None:
    """With no caller text the placeholder would be all the model sees."""
    image_only = GatewayRequest(
        surface=GatewayApiSurface.CHAT_COMPLETIONS,
        messages=(
            GatewayMessage(role="system", content="You are helpful."),
            GatewayMessage(
                role="user",
                content="",
                content_parts=(ImageContentPart(media_type="image/png", data="aGk="),),
            ),
        ),
    )
    assert coerce_capability("image_input", image_only) is None
    # And a request with no images at all offers nothing to coerce.
    assert (
        coerce_capability(
            "image_input",
            GatewayRequest(
                surface=GatewayApiSurface.MESSAGES,
                messages=(GatewayMessage(role="user", content="go"),),
            ),
        )
        is None
    )


def _tool_document_request(*, user_document: bool = False) -> GatewayRequest:
    """Decode a Claude Code turn whose Read tool returned a PDF beside a screenshot."""
    pdf: JsonObject = {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQK"},
        "title": "r.pdf",
    }
    user: list[JsonObject] = [{"type": "text", "text": "go"}]
    if user_document:
        user.append(pdf)
    image: JsonObject = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "aGk="},
    }
    return decode_messages(
        {
            "model": "m",
            "max_tokens": 64,
            "messages": [
                {"role": "user", "content": user},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "call-1", "name": "Read", "input": {}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call-1",
                            "content": [{"type": "text", "text": "read:"}, pdf, image],
                        }
                    ],
                },
            ],
        }
    ).request


@pytest.mark.parametrize("capability", ["pdf_input", "pdf_url_input"])
def test_tool_result_documents_degrade_with_placeholder_on_a_pdf_incapable_route(
    capability: str,
) -> None:
    """A tool-returned PDF is baked into history like a screenshot: a route with
    no PDF input serves it as a disclosed placeholder instead of refusing the
    request (which would wedge the session), and the screenshot beside it stays."""
    from exp.runtime.models.providers.dialect_dispatch import (
        TOOL_RESULT_DOCUMENT_DROP_DISCLOSURE,
    )

    request = _tool_document_request()
    assert request.documents
    coercion = coerce_capability(capability, request)
    assert coercion is not None
    assert coercion.disclosures == (TOOL_RESULT_DOCUMENT_DROP_DISCLOSURE,)
    assert coercion.request.documents == ()
    tool_message = next(m for m in coercion.request.messages if m.role == "tool")
    assert [part.kind for part in tool_message.content_parts] == ["text", "text", "image"]
    assert tool_message.content == (
        "read:[document 'r.pdf' omitted: this model route cannot carry documents]"
    )


def test_top_level_user_documents_keep_the_fail_closed_contract() -> None:
    """A user document the caller can re-send never degrades silently."""
    assert coerce_capability("pdf_input", _tool_document_request(user_document=True)) is None


def _openai_reasoning_profile(
    efforts: tuple[ReasoningEffort, ...] = ("none", "low", "medium", "high"),
) -> GatewayWireProfile:
    """Build one OpenAI Responses reasoning profile with an explicit ladder."""
    return GatewayWireProfile(
        dialect="openai_responses",
        url="https://api.openai.com/v1/responses",
        model_id="gpt-5.6-sol",
        supports_reasoning=True,
        reasoning_wire_format="openai_responses",
        supported_reasoning_efforts=efforts,
    )


@pytest.mark.parametrize("extension", (False, True))
@pytest.mark.parametrize("effort", (None, "high"))
def test_public_messages_numeric_budget_snaps_onto_the_effort_ladder_disclosed(
    extension: bool,
    effort: ReasoningEffort | None,
) -> None:
    """A budget no rung carries verbatim serves at the nearest route tier.

    Owner decision 2026-10-19 (qwen3.8-flash-next-uncensored refused 27 budgets
    in two hours): the 1024-token budget asks for ``low``, the route serves only
    ``high``, so it serves at ``high`` and says so, instead of refusing.
    """
    body: JsonObject = {
        "model": "reasoner",
        "messages": [{"role": "user", "content": "Solve this."}],
        "max_tokens": 4096,
    }
    if extension:
        body["reasoning"] = {"max_tokens": 1024}
    else:
        body["thinking"] = {"type": "enabled", "budget_tokens": 1024}
    if effort is not None:
        body["output_config"] = {"effort": effort}
    request = decode_messages(body).request
    assert request.provider_thinking_config == {"type": "enabled", "budget_tokens": 1024}
    profile = _openai_reasoning_profile(efforts=("high",))
    with pytest.raises(ProviderParameterError):
        route_generation_parameter_requests((profile,), request)
    coercion = coerce_generation_parameters((profile,), request)
    if request.reasoning_effort is not None or (request.provider_output_config or {}).get("effort"):
        # Two depth controls at once stay the caller's contradiction to resolve.
        assert coercion is None
        return
    assert coercion is not None
    assert coercion.request.reasoning_effort == "high"
    assert coercion.request.provider_thinking_config is None
    assert coercion.disclosures == (
        "thinking.budget_tokens->reasoning_effort:high(route_effort_ladder)",
    )


def test_a_thinking_config_translates_to_an_effort_on_an_openai_route() -> None:
    """The Anthropic thinking channel maps onto the route's effort ladder.

    Claude Code pins a thinking config on every model, so the shaping-level
    rejection would make whole sessions unusable against OpenAI reasoning
    models; the coercion translates the budget per the documented tier table
    with a translation disclosure, and the coerced request then serves
    through the normal shaping and payload path.
    """
    from exp.runtime.models.providers.streaming_requests import (
        dialect_stream_payload,
        route_generation_parameter_requests,
    )

    for thinking, expected, source in (
        # This profile pins no catalog default, so a budget-less config takes
        # the gateway's medium fallback and says so.
        ({"type": "adaptive"}, "medium", "gateway_default"),
        ({"type": "enabled"}, "medium", "gateway_default"),
        ({"type": "disabled"}, "none", "disabled"),
    ):
        profile = _openai_reasoning_profile()
        coercion = coerce_generation_parameters(
            (profile,), _messages_request(provider_thinking_config=thinking)
        )
        assert coercion is not None, thinking
        assert coercion.disclosures == (f"thinking->reasoning_effort:{expected}({source})",)
        assert coercion.request.provider_thinking_config is None
        assert coercion.request.reasoning_effort == expected

        _public, provider = route_generation_parameter_requests((profile,), coercion.request)
        payload = dialect_stream_payload(profile, provider)
        # Any effort but none also asks for the readable reasoning summary.
        summary = {} if expected == "none" else {"summary": "auto"}
        assert payload["reasoning"] == {"effort": expected, **summary}
        assert "thinking" not in payload


def test_an_explicit_effort_beside_a_thinking_config_wins_verbatim() -> None:
    """The caller's own effort is the same channel already in route vocabulary.

    The budget is not translated on top of it: the config drops with exactly
    one disclosure and the stated effort forwards unchanged.
    """
    coercion = coerce_generation_parameters(
        (_openai_reasoning_profile(),),
        _messages_request(
            provider_thinking_config={"type": "enabled"},
            reasoning_effort="low",
        ),
    )

    assert coercion is not None
    # Named supersession, not a bare "thinking": a caller reading the
    # disclosure list must not conclude their depth was stripped (Harbor read
    # "thinking" as "effort high does not apply", 2026-09-11).
    assert coercion.disclosures == ("thinking->dropped(superseded_by_effort)",)
    assert coercion.request.provider_thinking_config is None
    assert coercion.request.reasoning_effort == "low"


def test_a_thinking_config_drops_with_disclosure_on_a_non_reasoning_route() -> None:
    """A route with no reasoning rung cannot honor any depth, so every
    reasoning signal drops with disclosure instead of a named 400."""
    coercion = coerce_generation_parameters(
        (GatewayWireProfile(dialect="openai_compatible", url="https://plain.test"),),
        _messages_request(provider_thinking_config={"type": "enabled"}),
    )

    assert coercion is not None
    assert "thinking->dropped(unsupported_by_route)" in coercion.disclosures
    assert coercion.request.provider_thinking_config is None
    assert coercion.request.reasoning_effort is None


def test_an_active_thinking_config_never_snaps_to_none() -> None:
    """A route whose only effort level is 'none' takes the disclosed drop:
    snapping an active config to 'none' would silently disable reasoning
    while calling it a translation."""
    coercion = coerce_generation_parameters(
        (_openai_reasoning_profile(efforts=("none",)),),
        _messages_request(provider_thinking_config={"type": "enabled"}),
    )

    assert coercion is not None
    assert "thinking->dropped(unsupported_by_route)" in coercion.disclosures
    assert coercion.request.reasoning_effort is None


def test_the_thinking_translation_tries_farther_tiers_when_the_nearest_cannot_serve() -> None:
    """Two rungs whose ladders do not overlap at the naive nearest tier.

    An 8192-token budget maps to 'medium'; the combined ladder {low, high}
    puts 'low' nearest (ties prefer the lower tier), but the only rung
    serving 'low' rejects the request's output ceiling, so a single-pick
    translation would select an effort no rung serves end to end and the
    route would reject a servable request. The coercion must keep walking
    the ladder nearest-first and land on 'high', the closest tier that
    survives full route construction.
    """
    low_rung = GatewayWireProfile(
        dialect="openai_responses",
        url="https://low.test/v1/responses",
        model_id="low-reasoner",
        supports_reasoning=True,
        reasoning_wire_format="openai_responses",
        supported_reasoning_efforts=("low",),
        maximum_output_tokens=64,
    )
    high_rung = GatewayWireProfile(
        dialect="openai_responses",
        url="https://high.test/v1/responses",
        model_id="high-reasoner",
        supports_reasoning=True,
        reasoning_wire_format="openai_responses",
        supported_reasoning_efforts=("high",),
    )

    coercion = coerce_generation_parameters(
        (low_rung, high_rung),
        _messages_request(
            provider_thinking_config={"type": "enabled"},
            maximum_output_tokens=256,
        ),
    )

    assert coercion is not None
    assert coercion.disclosures == ("thinking->reasoning_effort:high(gateway_default)",)
    assert coercion.request.provider_thinking_config is None
    assert coercion.request.reasoning_effort == "high"


def test_a_disabled_thinking_config_takes_the_off_tier_else_the_lowest() -> None:
    """A disabled config takes an exact off tier; a route that cannot turn
    reasoning off serves it at its lowest tier, exactly like an explicit
    ``none`` effort, and says so (glm-5.3-flash-uncensored refused Claude Code's
    off switch on every side call, 2026-10-18)."""
    coercion = coerce_generation_parameters(
        (_openai_reasoning_profile(efforts=("low", "medium", "high")),),
        _messages_request(provider_thinking_config={"type": "disabled"}),
    )
    assert coercion is not None
    assert coercion.disclosures == ("thinking->reasoning_effort:low(no_off_tier)",)
    assert coercion.request.reasoning_effort == "low"
    assert coercion.request.provider_thinking_config is None

    exact = coerce_generation_parameters(
        (_openai_reasoning_profile(),),
        _messages_request(provider_thinking_config={"type": "disabled"}),
    )
    assert exact is not None
    assert exact.disclosures == ("thinking->reasoning_effort:none(disabled)",)
    assert exact.request.reasoning_effort == "none"


@pytest.mark.parametrize("effort", (None, "none", "high"))
def test_disabled_config_cannot_be_erased_by_another_effort_channel(
    effort: ReasoningEffort | None,
) -> None:
    """An effort beside the off switch never turns it on: on an off tier the
    off switch wins and the effort yields with disclosure, and an empty ladder
    (an always-reasoning rung of unknown depth) keeps the refusal."""
    request = _messages_request(
        provider_thinking_config={"type": "disabled"}, reasoning_effort=effort
    )
    unknown = replace(_openai_reasoning_profile(efforts=()), model_id="custom-reasoner")
    assert coerce_generation_parameters((unknown,), request) is None
    off_tier = replace(_openai_reasoning_profile(), model_id="custom-reasoner")
    coercion = coerce_generation_parameters((off_tier,), request)
    assert coercion is not None
    assert coercion.request.reasoning_effort == "none"
    yielded = ("output_config.effort->ignored(thinking_disabled)",) if effort == "high" else ()
    assert coercion.disclosures == (*yielded, "thinking->reasoning_effort:none(disabled)")


def test_a_mixed_route_whose_anthropic_rung_declined_translates_onto_the_foreign_ladder() -> None:
    """The coercion runs only after EVERY rung declined verbatim, so on a mixed
    route the Anthropic rung that would have honored the config is already
    out (here: its output ceiling is below the caller's ``max_tokens``), and
    the foreign rung's named ``thinking`` rejection is what the caller would
    otherwise see. The config translates onto the ladder the surviving rung
    speaks instead; the caller is told the tier and what named it. Narrowing
    preference is untouched: with an Anthropic rung that accepts the config,
    admission never reaches this layer."""
    from exp.runtime.models.providers.generation_route_compat import (
        compatible_generation_parameter_profile_indexes,
    )

    anthropic = GatewayWireProfile(
        dialect="anthropic_messages",
        url="https://anthropic.test",
        model_id="claude-sonnet-4-6",
        supports_reasoning=True,
        reasoning_wire_format="anthropic_adaptive",
        maximum_output_tokens=64,
    )
    mixed = (anthropic, _openai_reasoning_profile())
    request = _messages_request(
        provider_thinking_config={"type": "enabled"},
        maximum_output_tokens=4096,
    )
    with pytest.raises(ProviderParameterError):
        compatible_generation_parameter_profile_indexes(mixed, request)

    coercion = coerce_generation_parameters(mixed, request)
    assert coercion is not None
    assert coercion.disclosures == ("thinking->reasoning_effort:medium(gateway_default)",)
    assert coercion.request.reasoning_effort == "medium"
    assert coercion.request.provider_thinking_config is None
    assert compatible_generation_parameter_profile_indexes(mixed, coercion.request) == (1,)

    # An Anthropic rung that accepts the config verbatim narrows the route to
    # itself before any coercion runs; the coercion layer is never consulted.
    honoring = replace(anthropic, maximum_output_tokens=None)
    assert compatible_generation_parameter_profile_indexes(
        (honoring, _openai_reasoning_profile()), request
    ) == (0,)


def test_replayed_thinking_blocks_never_block_the_translation() -> None:
    """Replayed thinking blocks are signed provider state route shaping drops
    from a foreign wire with disclosure, so the live config still translates
    to the route's effort ladder and the blocks stay on the request."""
    with_blocks = _messages_request(
        provider_thinking_config={"type": "enabled"},
        messages=(
            GatewayMessage(role="user", content="go"),
            GatewayMessage(
                role="assistant",
                content="prior",
                provider_reasoning=(ThinkingBlock(text="deep", signature="sig=="),),
            ),
        ),
    )
    coercion = coerce_generation_parameters((_openai_reasoning_profile(),), with_blocks)
    assert coercion is not None
    assert coercion.disclosures == ("thinking->reasoning_effort:medium(gateway_default)",)
    assert coercion.request.reasoning_effort == "medium"
    # The signed blocks stay on the request; the foreign wire omits them.
    assert (
        coercion.request.messages[1].provider_reasoning
        == with_blocks.messages[1].provider_reasoning
    )


def test_forced_tool_choice_relaxes_to_auto_only_as_a_disclosed_coercion() -> None:
    """``required`` and a named tool relax to ``auto`` with the drop disclosed."""
    from exp.runtime.gateway.contracts import GatewayNamedToolChoice

    tools = (GatewayToolDefinition(name="lookup", parameters={"type": "object"}),)
    for forced in ("required", GatewayNamedToolChoice(name="lookup")):
        coercion = coerce_capability(
            "forced_tool_choice", _request(tools=tools, tool_choice=forced)
        )
        assert coercion is not None
        assert coercion.request.tool_choice == "auto"
        assert coercion.request.tools == tools
        assert coercion.disclosures == ("tool_choice->auto",)
    # Nothing to relax on an open or absent selector.
    for open_choice in ("auto", "none", None):
        assert (
            coerce_capability("forced_tool_choice", _request(tools=tools, tool_choice=open_choice))
            is None
        )


def test_strict_tool_schemas_close_their_objects_for_a_closing_dialect() -> None:
    """Strict tool objects gain ``additionalProperties: false`` on an Anthropic
    route (the strict validator requires it, live 2026-09-05); non-strict tools,
    already-closed schemas, and routes with no such rung are left alone."""
    from exp.runtime.models.providers.capability_policy import coerce_strict_tool_schemas

    anthropic = GatewayWireProfile(dialect="anthropic_messages", url="https://anthropic.test")
    shim = GatewayWireProfile(dialect="openai_compatible", url="https://shim.test")
    open_schema: JsonObject = {
        "type": "object",
        "properties": {"inner": {"type": "object", "properties": {"x": {"type": "string"}}}},
    }
    request = _request(
        tools=(
            GatewayToolDefinition(name="strict", parameters=open_schema, strict=True),
            GatewayToolDefinition(name="plain", parameters=open_schema),
        )
    )
    coercion = coerce_strict_tool_schemas((anthropic, shim), request)
    assert coercion is not None
    assert coercion.disclosures == ("tools.parameters.additionalProperties->false",)
    strict_tool, plain_tool = coercion.request.tools
    assert strict_tool.strict is True
    assert strict_tool.parameters == {
        "type": "object",
        "properties": {
            "inner": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "additionalProperties": False,
            }
        },
        "additionalProperties": False,
    }
    assert plain_tool.parameters == open_schema
    # The original request is never mutated in place.
    assert request.tools[0].parameters == open_schema

    assert coerce_strict_tool_schemas((shim,), request) is None
    closed_request = coercion.request
    assert coerce_strict_tool_schemas((anthropic,), closed_request) is None
    assert coerce_strict_tool_schemas((anthropic,), _request()) is None


def _hy4_route() -> tuple[GatewayWireProfile, GatewayWireProfile]:
    """The production hy4-preview route: Tencent then OpenRouter, both OpenAI wire."""
    tencent = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://tokenhub-intl.tencentcloudmaas.com/v1",
        model_id="hy4-preview",
        supports_reasoning=True,
        reasoning_wire_format="reasoning_effort",
        supported_reasoning_efforts=("none", "low", "medium", "high"),
        reasoning_effort="high",
    )
    openrouter = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://openrouter.ai/api/v1",
        model_id="tencent/hy4-preview",
        supports_reasoning=True,
        reasoning_wire_format="reasoning",
        supported_reasoning_efforts=("none", "low", "high"),
        reasoning_effort="high",
    )
    return tencent, openrouter


def test_thinking_translates_to_an_effort_on_the_hy4_tencent_openrouter_route() -> None:
    """Claude Code's think-mode config lands on the hy4 ladders as a translation, never a strip.

    Harbor runs Claude Code think mode against hy4-preview served by a Tencent
    rung (none/low/medium/high, catalog default high) then an OpenRouter rung
    (none/low/high, catalog default high). A bare enabled config (Claude Code
    omits the budget) and ``adaptive`` both ask the model for its own depth,
    which on these rungs is the catalog default: HIGH, named as the lane
    default. An explicit budget keeps the tier table: 32k is high, 8k is
    medium (narrowing onto the one rung that speaks it) regardless of the
    lane default.
    """
    route = _hy4_route()
    for thinking, expected, source in (
        ({"type": "enabled"}, "high", "lane_default"),
        ({"type": "adaptive"}, "high", "lane_default"),
    ):
        coercion = coerce_generation_parameters(
            route, _messages_request(provider_thinking_config=thinking)
        )
        assert coercion is not None, thinking
        assert coercion.disclosures == (f"thinking->reasoning_effort:{expected}({source})",), (
            thinking
        )
        assert coercion.request.reasoning_effort == expected
        assert coercion.request.provider_thinking_config is None


def test_bare_thinking_on_the_openrouter_failover_rung_alone_runs_at_its_lane_default() -> None:
    """With the Tencent rung dead (skipped before admission), the OpenRouter
    rung is the whole live route: a bare think-mode config must still coerce
    onto its ladder at the catalog default (high), never 400 as an unsupported
    parameter, and the coerced request reaches the OpenRouter payload as the
    ``reasoning`` object."""
    from exp.runtime.models.providers.streaming_requests import (
        dialect_stream_payload,
        route_generation_parameter_requests,
    )

    _tencent, openrouter = _hy4_route()
    request = _messages_request(provider_thinking_config={"type": "enabled"})
    with pytest.raises(ProviderParameterError, match="thinking"):
        route_generation_parameter_requests((openrouter,), request)

    coercion = coerce_generation_parameters((openrouter,), request)
    assert coercion is not None
    assert coercion.disclosures == ("thinking->reasoning_effort:high(lane_default)",)
    assert coercion.request.reasoning_effort == "high"
    _public, provider = route_generation_parameter_requests((openrouter,), coercion.request)
    payload = dialect_stream_payload(openrouter, provider)
    assert payload["reasoning"] == {"effort": "high"}
    assert "thinking" not in payload


def test_bare_thinking_skips_a_rung_whose_default_is_none_and_reads_the_next_lane_default() -> None:
    """A ``none`` default is not a depth: the rung reasons only when asked, so
    an active config reads the next rung's default rather than turning into
    no reasoning. With no rung pinning an active default, medium stands in and
    the disclosure says the gateway (not the lane) chose it."""
    off_by_default = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://off.test/v1",
        model_id="off-by-default",
        supports_reasoning=True,
        reasoning_wire_format="reasoning_effort",
        supported_reasoning_efforts=("none", "low", "high"),
        reasoning_effort="none",
    )
    tencent, _openrouter = _hy4_route()
    request = _messages_request(provider_thinking_config={"type": "enabled"})

    coercion = coerce_generation_parameters((off_by_default, tencent), request)
    assert coercion is not None
    assert coercion.disclosures == ("thinking->reasoning_effort:high(lane_default)",)

    alone = coerce_generation_parameters((off_by_default,), request)
    assert alone is not None
    # The gateway's medium fallback snaps onto this rung's ladder (low/high tie
    # prefers the lower tier) and is named as the gateway's choice.
    assert alone.disclosures == ("thinking->reasoning_effort:low(gateway_default)",)
    assert alone.request.reasoning_effort == "low"


def test_output_config_effort_low_beside_bare_thinking_wins_on_the_hy4_route() -> None:
    """The caller's own effort supersedes the lane default: ``output_config.effort:
    low`` beside a bare config dispatches at low with the named supersession,
    not at the lane's high."""
    coercion = coerce_generation_parameters(
        _hy4_route(),
        _messages_request(
            provider_thinking_config={"type": "enabled"},
            reasoning_effort="low",
            provider_output_config={"effort": "low"},
        ),
    )
    assert coercion is not None
    assert coercion.request.reasoning_effort == "low"
    assert coercion.request.provider_thinking_config is None
    assert coercion.disclosures == ("thinking->dropped(superseded_by_effort)",)


def test_a_reasoning_route_that_can_state_no_tier_drops_thinking_with_its_own_disclosure() -> None:
    """A route that reasons but serves none of its tiers beside the request's
    other controls drops the config as ``no_servable_tier``, distinct from the
    no-reasoning route's ``unsupported_by_route``, so the caller can tell
    "this model never thinks" from "this request could not state a depth".
    The drop is offered only when the admission probe accepts it; a probe
    that refuses it leaves the original rejection standing."""
    rung = _openai_reasoning_profile(efforts=("low", "high"))
    request = _messages_request(provider_thinking_config={"type": "enabled"})

    def refuse_every_effort(candidate: GatewayRequest) -> bool:
        """Stand in for a downstream gate that admits only an effort-less request."""
        return candidate.reasoning_effort is None

    coercion = coerce_generation_parameters((rung,), request, admits=refuse_every_effort)
    assert coercion is not None
    assert coercion.disclosures == ("thinking->dropped(no_servable_tier)",)
    assert coercion.request.provider_thinking_config is None
    assert coercion.request.reasoning_effort is None

    assert coerce_generation_parameters((rung,), request, admits=lambda _candidate: False) is None


def test_output_config_effort_high_beside_thinking_keeps_high_on_the_hy4_route() -> None:
    """``output_config.effort: high`` (Claude Code's setting) wins; the config drop names why."""
    coercion = coerce_generation_parameters(
        _hy4_route(),
        _messages_request(
            provider_thinking_config={"type": "enabled"},
            reasoning_effort="high",
            provider_output_config={"effort": "high"},
        ),
    )
    assert coercion is not None
    assert coercion.request.reasoning_effort == "high"
    assert coercion.disclosures == ("thinking->dropped(superseded_by_effort)",)


def test_default_on_reasoning_turns_off_when_max_tokens_cannot_hold_thinking() -> None:
    """A tiny Messages ceiling on a lane that thinks by default dispatches at
    ``none``, disclosed, instead of returning thinking cut off at ``max_tokens``
    with no text. The rule reads only the catalog default and the ladder, and
    never second-guesses a caller who stated a reasoning signal."""
    from exp.runtime.models.providers.capability_policy import reserve_thinking_headroom

    route = _hy4_route()
    tiny = _messages_request(maximum_output_tokens=32)
    coercion = reserve_thinking_headroom(route, tiny)
    assert coercion is not None
    assert coercion.disclosures == ("reasoning_effort->none(max_tokens_headroom)",)
    assert coercion.request.reasoning_effort == "none"

    # Anthropic's minimum budget is the threshold: a ceiling that could hold a
    # legal budget is left to the lane's default.
    assert reserve_thinking_headroom(route, _messages_request(maximum_output_tokens=1024)) is None
    assert reserve_thinking_headroom(route, _messages_request()) is None
    # A stated reasoning signal of any kind is the caller's decision.
    assert (
        reserve_thinking_headroom(
            route, tiny.model_copy(update={"provider_thinking_config": {"type": "enabled"}})
        )
        is None
    )
    assert (
        reserve_thinking_headroom(route, tiny.model_copy(update={"reasoning_effort": "low"}))
        is None
    )
    assert (
        reserve_thinking_headroom(
            route, tiny.model_copy(update={"provider_output_config": {"effort": "low"}})
        )
        is None
    )
    # Chat Completions keeps the OpenAI-wire behavior (empty content, finish
    # length) its callers expect.
    assert (
        reserve_thinking_headroom(
            route, tiny.model_copy(update={"surface": GatewayApiSurface.CHAT_COMPLETIONS})
        )
        is None
    )
    # A rung with no active default already answers in text; a rung that
    # cannot turn reasoning off keeps its own behavior.
    tencent, openrouter = route
    assert (
        reserve_thinking_headroom((replace(tencent, reasoning_effort=None), openrouter), tiny)
        is None
    )
    assert (
        reserve_thinking_headroom(
            (replace(tencent, supported_reasoning_efforts=("low", "medium", "high")), openrouter),
            tiny,
        )
        is None
    )


def test_temperature_forwards_beside_a_translated_thinking_config_on_an_effort_rung() -> None:
    """Anthropic refuses sampling controls beside an enabled thinking config;
    an effort rung has no such rule, so the translated request carries the
    caller's temperature to the provider untouched and nothing is disclosed
    about it: a constraint of Anthropic's wire is not a constraint of the
    route that serves the request."""
    from exp.runtime.models.providers.streaming_requests import (
        dialect_stream_payload,
        route_generation_parameter_requests,
    )

    tencent, _openrouter = _hy4_route()
    request = _messages_request(
        provider_thinking_config={"type": "enabled"},
        temperature=0.3,
        maximum_output_tokens=4096,
    )
    coercion = coerce_generation_parameters((tencent,), request)
    assert coercion is not None
    assert coercion.disclosures == ("thinking->reasoning_effort:high(lane_default)",)
    public, provider = route_generation_parameter_requests((tencent,), coercion.request)
    payload = dialect_stream_payload(tencent, provider)
    assert payload["temperature"] == 0.3
    assert payload["reasoning_effort"] == "high"
    assert not any("temperature" in item for item in public.ignored_parameters)


@pytest.mark.parametrize(("effort", "snapped"), (("medium", "low"), ("xhigh", "high")))
def test_an_effort_beside_thinking_snaps_onto_the_ladder(
    effort: ReasoningEffort, snapped: ReasoningEffort
) -> None:
    """Claude Code sends adaptive thinking beside ``output_config.effort``; the
    effort wins, and on a ladder that skips it (glm-5.3: low, high, max) it now
    snaps like a bare effort instead of refusing (16 refusals, 2026-10-18)."""
    profile = _openai_reasoning_profile(efforts=("low", "high", "max"))
    request = _messages_request(
        provider_thinking_config={"type": "adaptive"},
        reasoning_effort=effort,
        provider_output_config={"effort": effort},
    )
    coercion = coerce_generation_parameters((profile,), request, admits=lambda _candidate: True)
    assert coercion is not None
    assert coercion.request.reasoning_effort == snapped
    assert coercion.request.provider_thinking_config is None
    assert coercion.disclosures == (
        "thinking->dropped(superseded_by_effort)",
        f"reasoning_effort->{snapped}",
    )


def test_an_active_effort_never_snaps_down_to_off() -> None:
    """glm-5.1's zai rung offers only none and high: "medium" used to snap down to
    ``none`` and serve with no reasoning at all. It now rises to the nearest active
    tier, disclosed."""
    profile = _openai_reasoning_profile(efforts=("none", "high"))
    coercion = coerce_generation_parameters(
        (profile,), _request(reasoning_effort="medium"), admits=lambda _candidate: True
    )
    assert coercion is not None
    assert coercion.request.reasoning_effort == "high"
    assert coercion.disclosures == ("reasoning_effort->high(nearest_supported)",)


def test_degraded_images_keep_every_cache_marker_on_their_blocks() -> None:
    """A caller cache boundary on an image or on the text beside it survives the degrade.

    The placeholder inherits the image's marker and the marked text run is
    rebuilt from the new parts, so an Anthropic-wire rung still re-emits
    every breakpoint the caller placed.
    """
    marker: JsonObject = {"type": "ephemeral"}
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(
            GatewayMessage(
                role="user",
                content="look",
                content_parts=(
                    TextContentPart(text="look", cache_control=marker),
                    ImageContentPart(media_type="image/png", data="aGk=", cache_control=marker),
                ),
                provider_text_blocks=({"type": "text", "text": "look", "cache_control": marker},),
            ),
        ),
    )
    coercion = coerce_capability("image_input", request)
    assert coercion is not None
    (message,) = coercion.request.messages
    assert message.content_parts == ()
    assert message.content == "look" + IMAGE_INPUT_DEFAULT_NOTICE
    assert message.provider_text_blocks == (
        {"type": "text", "text": "look", "cache_control": marker},
        {"type": "text", "text": IMAGE_INPUT_DEFAULT_NOTICE, "cache_control": marker},
    )


def test_a_tool_screenshot_degrades_and_the_pdf_beside_it_keeps_its_place() -> None:
    """Only the image part of a tool result is replaced; its document stays for a
    route that carries PDFs, and the placeholder keeps the image's cache marker."""
    marker: JsonObject = {"type": "ephemeral"}
    pdf = DocumentContentPart(media_type="application/pdf", data="JVBERi0xLjQK")
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(
            GatewayMessage(role="user", content="go"),
            GatewayMessage(
                role="tool",
                tool_call_id="call-1",
                content="tool said:",
                content_parts=(
                    TextContentPart(text="tool said:"),
                    ImageContentPart(media_type="image/png", data="aGk=", cache_control=marker),
                    pdf,
                ),
            ),
        ),
    )
    coercion = coerce_capability("image_input", request)
    assert coercion is not None
    _user, tool = coercion.request.messages
    assert tool.content_parts == (
        TextContentPart(text="tool said:"),
        TextContentPart(text=TOOL_RESULT_IMAGE_PLACEHOLDER, cache_control=marker),
        pdf,
    )
    assert tool.content == "tool said:" + TOOL_RESULT_IMAGE_PLACEHOLDER
    assert coercion.disclosures == (TOOL_RESULT_IMAGE_DROP_DISCLOSURE,)
