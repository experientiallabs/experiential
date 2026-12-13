"""Tests for model-specific reasoning effort normalization."""

from dataclasses import replace

import pytest

from exp.common.core.artifacts import JsonObject
from exp.common.models.known_models import known_model_metadata
from exp.common.models.model import ReasoningEffort
from exp.runtime.gateway.contracts import GatewayApiSurface, GatewayMessage, GatewayRequest
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.capability_policy import coerce_generation_parameters
from exp.runtime.models.providers.dialect_dispatch import dialect_stream_payload
from exp.runtime.models.providers.errors import (
    ProviderParameterError,
    UnsupportedReasoningEffortError,
)
from exp.runtime.models.providers.generation_parameter_validation import profile_reasoning_ladder
from exp.runtime.models.providers.generation_route_compat import (
    compatible_generation_parameter_profile_indexes,
)
from exp.runtime.models.providers.reasoning_compat import (
    anthropic_adaptive_only_thinking,
    anthropic_reasoning_effort,
    default_reasoning_effort,
    gemini_none_rides_minimal,
    gemini_thinking_level,
    maintained_reasoning_mandatory,
    openai_reasoning_effort,
    reasoning_effort_ladder,
    require_sampling_reasoning_compatibility,
    supported_reasoning_efforts,
)
from exp.runtime.models.providers.streaming_requests import route_generation_parameter_requests


def _anthropic_profile(model_id: str) -> GatewayWireProfile:
    """Return an effort-capable native Messages profile with an optional default."""
    return GatewayWireProfile(
        dialect="anthropic_messages",
        url="https://anthropic.test/v1/messages",
        model_id=model_id,
        supports_reasoning=True,
        reasoning_wire_format="anthropic_adaptive",
        reasoning_effort="high",
    )


@pytest.mark.parametrize(
    "model_id",
    ("claude-sonnet-5", "claude-opus-5", "claude-opus-4-8", "claude-opus-4.7"),
)
@pytest.mark.parametrize("effort", (None, "low", "medium", "high"))
def test_valid_thinking_off_reaches_native_payload(
    model_id: str, effort: ReasoningEffort | None
) -> None:
    """A valid off switch survives route shaping and actual dialect encoding."""
    _assert_thinking_off_reaches_payload(model_id, effort)


def _assert_thinking_off_reaches_payload(model_id: str, effort: ReasoningEffort | None) -> None:
    profile = _anthropic_profile(model_id)
    output_config: JsonObject | None = None if effort is None else {"effort": effort}
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Summarize briefly."),),
        maximum_output_tokens=4096,
        provider_thinking_config={"type": "disabled"},
        reasoning_effort=effort,
        provider_output_config=output_config,
    )
    public, provider = route_generation_parameter_requests((profile,), request)
    payload = dialect_stream_payload(profile, provider)
    assert payload["thinking"] == {"type": "disabled"}
    assert payload["max_tokens"] == 4096
    assert "thinking.type->adaptive" not in public.ignored_parameters
    if effort is None:
        assert "output_config" not in payload
    else:
        assert payload["output_config"] == {"effort": effort}


@pytest.mark.parametrize("effort", ("xhigh", "max"))
def test_unsupported_thinking_off_is_never_coerced(effort: ReasoningEffort) -> None:
    """An off switch the model honors at a lower effort keeps its typed refusal."""
    _assert_thinking_off_refused("claude-opus-5", effort)


def _assert_thinking_off_refused(model_id: str, effort: ReasoningEffort | None) -> None:
    profile = _anthropic_profile(model_id)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Summarize briefly."),),
        maximum_output_tokens=4096,
        provider_thinking_config={"type": "disabled"},
        reasoning_effort=effort,
        provider_output_config=None if effort is None else {"effort": effort},
    )
    with pytest.raises(ProviderParameterError) as error:
        route_generation_parameter_requests((profile,), request)
    assert error.value.param == "thinking.type"
    assert error.value.code == "unsupported_parameter"
    assert coerce_generation_parameters((profile,), request) is None
    assert request.provider_thinking_config == {"type": "disabled"}


_ALWAYS_THINKING_IDS = (
    "claude-opus-5-5",
    "claude-opus-5.5",
    "anthropic/claude-opus-5.5",
    "anthropic.claude-opus-5-5-v1:0",
    "claude-opus-5-5-20260924",
    "claude-opus-5-5@20260924",
    "us.anthropic.claude-opus-5-5-20260924-v1:0",
    "claude-fable-5",
    "claude-fable-5-1",
    "anthropic/claude-fable-5.1",
    "claude-mythos-5-1",
    "claude-mythos-preview",
)


@pytest.mark.parametrize("model_id", _ALWAYS_THINKING_IDS)
@pytest.mark.parametrize("effort", (None, "low", "medium", "high", "max"))
def test_always_thinking_off_switch_dispatches_lowest_withheld_adaptive(
    model_id: str, effort: ReasoningEffort | None
) -> None:
    """No effort stops these models reasoning, so off runs as the provider's own substitute.

    Claude Code sends ``thinking: {type: disabled}`` on its session-title call
    for a model id it does not recognize (the gateway's dotted alias), and a
    refusal failed every such call. The substitute keeps the caller's other
    output settings (the title call's JSON format) and discloses each rewrite.
    """
    profile = _anthropic_profile(model_id)
    output_config: JsonObject = {"format": {"type": "json_schema", "schema": {"type": "object"}}}
    if effort is not None:
        output_config["effort"] = effort
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Summarize briefly."),),
        maximum_output_tokens=4096,
        provider_thinking_config={"type": "disabled"},
        reasoning_effort=effort,
        provider_output_config=output_config,
    )
    public, provider = route_generation_parameter_requests((profile,), request)
    payload = dialect_stream_payload(profile, provider)
    assert payload["thinking"] == {"type": "adaptive", "display": "omitted"}
    assert payload["output_config"] == {**output_config, "effort": "low"}
    assert "thinking.type->adaptive" in public.ignored_parameters
    assert ("output_config.effort->low" in public.ignored_parameters) is (effort != "low")
    assert request.provider_thinking_config == {"type": "disabled"}


@pytest.mark.parametrize("model_id", ("claude-opus-5-50", "claude-opus-5-5-1"))
def test_opus_55_thinking_rule_does_not_claim_unknown_releases(model_id: str) -> None:
    """An unverified point release never inherits the exact 5.5 off prohibition."""
    _assert_thinking_off_reaches_payload(model_id, "low")


@pytest.mark.parametrize(
    "model_id",
    (
        "claude-opus-5",
        "claude-opus-5-5",
        "claude-sonnet-5",
        "claude-sonnet-5-5",
        "claude-fable-5-1",
    ),
)
def test_omitted_thinking_stays_adaptive_with_a_summarized_display_and_no_effort(
    model_id: str,
) -> None:
    """An unspecified request on a default-thinking generation asks to see its reasoning.

    These generations already think adaptively when the request omits
    ``thinking``, so the payload states that mode with a ``summarized``
    display. The catalog default still does not opt the request into an
    effort, so no ``output_config`` is sent.
    """
    profile = _anthropic_profile(model_id)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Summarize briefly."),),
        maximum_output_tokens=4096,
    )
    _, provider = route_generation_parameter_requests((profile,), request)
    payload = dialect_stream_payload(profile, provider)
    assert payload["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert "output_config" not in payload


@pytest.mark.parametrize(
    "model_id", ("claude-opus-5", "claude-sonnet-5", "claude-sonnet-5-5", "claude-fable-5-1")
)
def test_adaptive_only_models_refuse_explicit_numeric_thinking_budgets(model_id: str) -> None:
    """Mode translation cannot erase the caller's hard thinking-token bound."""
    profile = _anthropic_profile(model_id)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Solve this."),),
        maximum_output_tokens=4096,
        provider_thinking_config={"type": "enabled", "budget_tokens": 1024},
        reasoning_effort="high",
    )
    with pytest.raises(ProviderParameterError) as error:
        route_generation_parameter_requests((profile,), request)
    assert error.value.param == "thinking.budget_tokens"
    assert coerce_generation_parameters((profile,), request) is None


@pytest.mark.parametrize("display", ("summarized", "omitted", "updates"))
@pytest.mark.parametrize("model_id", ("claude-opus-5-5", "claude-sonnet-5-5", "claude-fable-5-1"))
def test_bare_enabled_translation_preserves_display(model_id: str, display: str) -> None:
    """Changing thinking mode preserves the caller's independent display control."""
    profile = _anthropic_profile(model_id)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Solve this."),),
        maximum_output_tokens=4096,
        provider_thinking_config={"type": "enabled", "display": display},
    )
    public, provider = route_generation_parameter_requests((profile,), request)
    payload = dialect_stream_payload(profile, provider)
    assert payload["thinking"] == {"type": "adaptive", "display": display}
    assert public.ignored_parameters == ("thinking.type->adaptive",)
    assert request.provider_thinking_config == {"type": "enabled", "display": display}


def test_bare_enabled_defers_budget_until_per_rung_output_is_known() -> None:
    """An internal omitted ceiling defers its budget until rung selection."""
    profile = _anthropic_profile("claude-haiku-4-5")
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Solve this."),),
        provider_thinking_config={"type": "enabled"},
    )
    public, provider = route_generation_parameter_requests((profile,), request)
    assert provider.provider_thinking_config == {"type": "enabled"}
    assert provider.maximum_output_tokens is None
    assert "thinking.budget_tokens->derived" in public.ignored_parameters


@pytest.mark.parametrize("cap", (32, 1024))
def test_bare_enabled_with_impossible_explicit_cap_refuses(cap: int) -> None:
    """Requested thinking cannot be replaced by thinking-off to fit a tiny cap."""
    profile = _anthropic_profile("claude-haiku-4-5")
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Solve this."),),
        maximum_output_tokens=cap,
        provider_thinking_config={"type": "enabled"},
    )
    with pytest.raises(ProviderParameterError) as error:
        route_generation_parameter_requests((profile,), request)
    assert error.value.param == "thinking.budget_tokens"
    assert coerce_generation_parameters((profile,), request) is None


_SONNET_55_IDS = (
    "claude-sonnet-5-5",
    "claude-sonnet-5.5",
    "anthropic/claude-sonnet-5.5",
    "anthropic.claude-sonnet-5-5-v1:0",
    "claude-sonnet-5-5-20260928",
    "claude-sonnet-5-5@20260928",
    "us.anthropic.claude-sonnet-5-5-20260928-v1:0",
)


@pytest.mark.parametrize("model_id", _SONNET_55_IDS)
@pytest.mark.parametrize("effort", (None, "low", "medium", "high", "xhigh", "max"))
def test_sonnet_55_rejects_disabled_thinking(model_id: str, effort: ReasoningEffort | None) -> None:
    """Every spelling refuses the unsupported off switch without coercion."""
    _assert_thinking_off_refused(model_id, effort)


@pytest.mark.parametrize("model_id", _SONNET_55_IDS)
def test_sonnet_55_efforts_and_default_are_exact(model_id: str) -> None:
    """The new release uses high by default and preserves every supported effort."""
    expected = ("low", "medium", "high", "xhigh", "max")
    assert supported_reasoning_efforts(model_id, "anthropic_adaptive") == expected
    assert default_reasoning_effort(model_id, "anthropic_adaptive") == "high"
    if model_id.startswith("anthropic/"):
        assert supported_reasoning_efforts(model_id, "reasoning") == expected
        assert default_reasoning_effort(model_id, "reasoning") == "high"
    for effort in expected:
        assert anthropic_reasoning_effort(model_id, effort) == effort
    for effort in ("none", "minimal", "ultra"):
        with pytest.raises(UnsupportedReasoningEffortError):
            anthropic_reasoning_effort(model_id, effort)


@pytest.mark.parametrize(
    "model_id", ("claude-sonnet-5", "claude-sonnet-5-50", "claude-sonnet-5-5-1")
)
def test_sonnet_55_rules_never_claim_other_releases(model_id: str) -> None:
    """Generation support does not inherit the exact release's off rule or default."""
    _assert_thinking_off_reaches_payload(model_id, "low")
    assert default_reasoning_effort(model_id, "anthropic_adaptive") == "medium"


@pytest.mark.parametrize("model_id", _SONNET_55_IDS)
@pytest.mark.parametrize("effort", (None, "low", "medium", "high"))
def test_between_tools_reaches_native_payload_unchanged(
    model_id: str, effort: ReasoningEffort | None
) -> None:
    """The lowest Sonnet 5.5 mode is forwarded, never rewritten as disabled."""
    profile = _anthropic_profile(model_id)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Summarize briefly."),),
        maximum_output_tokens=4096,
        provider_thinking_config={"type": "between_tools"},
        reasoning_effort=effort,
        provider_output_config=None if effort is None else {"effort": effort},
    )
    public, provider = route_generation_parameter_requests((profile,), request)
    payload = dialect_stream_payload(profile, provider)
    assert payload["thinking"] == {"type": "between_tools"}
    assert not public.ignored_parameters
    if effort is None:
        assert "output_config" not in payload
    else:
        assert payload["output_config"] == {"effort": effort}


@pytest.mark.parametrize(
    ("request_effort", "output_config", "profile_effort", "required", "accepted"),
    (
        (None, None, "high", False, True),
        (None, None, "xhigh", False, True),
        (None, None, "high", True, True),
        (None, None, "xhigh", True, False),
        (None, None, "max", True, False),
        ("low", None, "max", True, True),
        ("xhigh", None, "high", False, False),
        ("max", None, "high", False, False),
        ("low", {"effort": "xhigh"}, "high", False, False),
        ("low", {"effort": "max"}, "high", False, False),
        ("xhigh", {"effort": "low"}, "high", False, True),
        (None, {"effort": "medium"}, "max", True, True),
        (None, {"effort": "unknown"}, "high", False, False),
        (None, {"effort": None}, "high", False, False),
    ),
)
def test_between_tools_validates_the_effort_that_reaches_the_wire(
    request_effort: ReasoningEffort | None,
    output_config: JsonObject | None,
    profile_effort: str,
    required: bool,
    accepted: bool,
) -> None:
    """Verbatim output config wins, then caller effort, required pin, native high."""
    profile = replace(
        _anthropic_profile("claude-sonnet-5-5"),
        reasoning_effort=profile_effort,
        reasoning_effort_required=required,
    )
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Summarize."),),
        maximum_output_tokens=4096,
        provider_thinking_config={"type": "between_tools"},
        reasoning_effort=request_effort,
        provider_output_config=output_config,
    )
    if accepted:
        _, provider = route_generation_parameter_requests((profile,), request)
        payload = dialect_stream_payload(profile, provider)
        assert payload["thinking"] == {"type": "between_tools"}
        expected_effort = request_effort or (profile_effort if required else None)
        if output_config is not None:
            expected_effort = output_config["effort"]
        if expected_effort is not None:
            assert payload["output_config"] == {"effort": expected_effort}
    else:
        with pytest.raises(ProviderParameterError) as error:
            route_generation_parameter_requests((profile,), request)
        assert error.value.param == (
            "output_config.effort" if output_config is not None else request.caller_effort_parameter
        )
        assert coerce_generation_parameters((profile,), request) is None


@pytest.mark.parametrize(
    "model_id",
    (
        "claude-sonnet-5",
        "claude-opus-5-5",
        "claude-haiku-4-5",
        "claude-sonnet-5-50",
        "claude-sonnet-5-5-1",
    ),
)
def test_between_tools_rejects_unsupported_releases(model_id: str) -> None:
    """An unproven model cannot silently forward or translate the mode."""
    profile = _anthropic_profile(model_id)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Summarize."),),
        provider_thinking_config={"type": "between_tools"},
    )
    with pytest.raises(ProviderParameterError) as error:
        route_generation_parameter_requests((profile,), request)
    assert error.value.param == "thinking.type"
    assert coerce_generation_parameters((profile,), request) is None


@pytest.mark.parametrize("mixed", (False, True))
@pytest.mark.parametrize("effort", (None, "low", "none"))
def test_between_tools_cannot_drop_or_translate_on_foreign_wires(
    mixed: bool, effort: ReasoningEffort | None
) -> None:
    """Foreign and heterogeneous routes keep a typed refusal even beside effort."""
    foreign = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://relay.test/chat/completions",
        model_id="anthropic/claude-sonnet-5.5",
        supports_reasoning=True,
        reasoning_wire_format="reasoning",
        reasoning_effort="high",
    )
    profiles = (_anthropic_profile("claude-sonnet-5-5"), foreign) if mixed else (foreign,)
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Summarize."),),
        provider_thinking_config={"type": "between_tools"},
        reasoning_effort=effort,
    )
    with pytest.raises(ProviderParameterError) as error:
        route_generation_parameter_requests(profiles, request)
    assert error.value.param == (
        request.caller_effort_parameter if mixed and effort == "none" else "thinking.type"
    )
    assert coerce_generation_parameters(profiles, request) is None


@pytest.mark.parametrize(
    "extra",
    (
        {"display": "omitted"},
        {"display": None},
        {"budget_tokens": 1024},
        {"block_binding": {}},
        {"unknown": True},
    ),
)
def test_between_tools_refuses_any_extra_field_at_shaping(extra: JsonObject) -> None:
    """Internal callers cannot bypass the type-only contract with a raw config."""
    profile = _anthropic_profile("claude-sonnet-5-5")
    request = GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Summarize."),),
        provider_thinking_config={"type": "between_tools", **extra},
    )
    with pytest.raises(ProviderParameterError) as error:
        route_generation_parameter_requests((profile,), request)
    assert error.value.param == f"thinking.{next(iter(extra))}"
    assert coerce_generation_parameters((profile,), request) is None


def test_anthropic_adaptive_efforts_are_never_silently_clamped() -> None:
    """Anthropic receives an exact supported value or a local error."""
    with pytest.raises(UnsupportedReasoningEffortError):
        anthropic_reasoning_effort("claude-opus-5", "minimal")
    assert anthropic_reasoning_effort("claude-opus-5", "xhigh") == "xhigh"
    assert anthropic_reasoning_effort("claude-opus-5", "max") == "max"
    with pytest.raises(UnsupportedReasoningEffortError):
        anthropic_reasoning_effort("claude-sonnet-4-6", "xhigh")


def test_gemini_thinking_levels_follow_exact_model_tables() -> None:
    """Gemini receives only levels its exact current family accepts."""
    with pytest.raises(UnsupportedReasoningEffortError):
        gemini_thinking_level("gemini-3.7-flash", "minimal")
    with pytest.raises(UnsupportedReasoningEffortError):
        gemini_thinking_level("gemini-3.1-pro-preview", "xhigh")
    with pytest.raises(UnsupportedReasoningEffortError):
        gemini_thinking_level("gemini-3-pro-preview", "medium")
    with pytest.raises(UnsupportedReasoningEffortError):
        gemini_thinking_level("gemini-3.1-flash-lite-image", "low")
    assert gemini_thinking_level("gemini-3.6-flash", "minimal") == "minimal"
    # gemini-3.8-flash: low, medium and high only (live 2026-10-20).
    assert gemini_thinking_level("gemini-3.8-flash", "low") == "low"
    assert gemini_thinking_level("gemini-3.8-flash", "medium") == "medium"
    for refused in ("none", "minimal", "xhigh"):
        with pytest.raises(UnsupportedReasoningEffortError):
            gemini_thinking_level("gemini-3.8-flash", refused)
    with pytest.raises(UnsupportedReasoningEffortError):
        gemini_thinking_level("gemini-2.5-pro", "minimal")
    # An undocumented family has an unknown ladder: the level passes through.
    assert gemini_thinking_level("gemini-3.99-unknown", "low") == "low"
    assert gemini_thinking_level("gemini-4-argon", "none") == "none"
    assert gemini_thinking_level("models/gemini-4-argon", "medium") == "medium"
    with pytest.raises(UnsupportedReasoningEffortError):
        gemini_thinking_level("gemini-4-argon", "minimal")
    with pytest.raises(UnsupportedReasoningEffortError):
        gemini_thinking_level("gemini-4-argon", "xhigh")
    # Gemini 4 Neon and Hydrogen: low/medium/high/xhigh; Carbon: low/medium/high.
    # None of them takes MINIMAL or a thinking budget (so no "none").
    for model_id in (
        "gemini-4-neon",
        "models/gemini-4-hydrogen",
        "publishers/google/models/gemini-4-neon",
    ):
        for effort in ("low", "medium", "high", "xhigh"):
            assert gemini_thinking_level(model_id, effort) == effort, (model_id, effort)
        for refused in ("none", "minimal", "max"):
            with pytest.raises(UnsupportedReasoningEffortError):
                gemini_thinking_level(model_id, refused)
    for effort in ("low", "medium", "high"):
        assert gemini_thinking_level("gemini-4-carbon", effort) == effort
    for refused in ("none", "minimal", "xhigh"):
        with pytest.raises(UnsupportedReasoningEffortError):
            gemini_thinking_level("gemini-4-carbon", refused)
    assert (
        gemini_thinking_level(
            "publishers/google/models/gemini-2.5-pro",
            "medium",
        )
        == "medium"
    )


def test_openai_reasoning_efforts_follow_exact_model_tables() -> None:
    """Every maintained OpenAI family receives only an accepted effort value."""
    with pytest.raises(UnsupportedReasoningEffortError):
        openai_reasoning_effort("gpt-5-pro", "minimal")
    with pytest.raises(UnsupportedReasoningEffortError):
        openai_reasoning_effort("gpt-5.2-pro", "low")
    assert openai_reasoning_effort("gpt-5.4-pro-2026-03-05", "xhigh") == "xhigh"
    # Provider-verified 2026-08-28: the gpt-5.6 family accepts the full
    # seven-effort ladder (and rejects "ultra" by name).
    assert openai_reasoning_effort("gpt-5.6-sol", "minimal") == "minimal"
    assert openai_reasoning_effort("gpt-5.6-sol", "max") == "max"
    with pytest.raises(UnsupportedReasoningEffortError):
        openai_reasoning_effort("gpt-5.6-sol", "ultra")
    with pytest.raises(UnsupportedReasoningEffortError):
        openai_reasoning_effort("gpt-5.5", "minimal")
    with pytest.raises(UnsupportedReasoningEffortError):
        openai_reasoning_effort("gpt-5.1-2025-11-13", "xhigh")
    assert openai_reasoning_effort("gpt-5.1", "none") == "none"
    assert openai_reasoning_effort("gpt-5", "minimal") == "minimal"
    with pytest.raises(UnsupportedReasoningEffortError):
        openai_reasoning_effort("gpt-5-mini", "xhigh")
    with pytest.raises(UnsupportedReasoningEffortError):
        openai_reasoning_effort("o3", "minimal")
    with pytest.raises(UnsupportedReasoningEffortError):
        openai_reasoning_effort("o4-mini", "xhigh")
    with pytest.raises(UnsupportedReasoningEffortError):
        openai_reasoning_effort("openai/gpt-5-pro", "low")
    assert openai_reasoning_effort("gpt-5.6-sol", "xhigh") == "xhigh"
    assert openai_reasoning_effort("third-party-reasoner", "minimal") == "minimal"


@pytest.mark.parametrize(
    "model_id",
    [
        "gpt-5.2",
        "gpt-5.2-2025-12-11",
        "gpt-5.4",
        "gpt-5.4-2026-03-05",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.5",
        "gpt-5.5-2026-04-23",
    ],
)
@pytest.mark.parametrize("wire_format", ["openai_responses", "reasoning_effort"])
def test_gpt_5x_ladders_reach_the_none_sampling_hatch(model_id: str, wire_format: str) -> None:
    """The documented ladder for gpt-5.2/5.4/5.5 starts at "none" on both OpenAI wires.

    Provider-verified 2026-09-03 on direct OpenAI (every model here) and on
    Azure OpenAI (gpt-5.4, which shares the reasoning_effort wire): "none"
    returns zero reasoning tokens and is the only effort at which temperature
    and top_p are honored. The maintained metadata declares that hatch through
    sampling_requires_reasoning_none, so the ladder must contain "none" or the
    declared sampling support is unreachable.

    Args:
        model_id: Pointer or dated snapshot id of one affected model.
        wire_format: Direct OpenAI or Azure OpenAI reasoning wire.
    """
    assert supported_reasoning_efforts(model_id, wire_format) == (
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
    )
    assert openai_reasoning_effort(model_id, "none") == "none"
    with pytest.raises(UnsupportedReasoningEffortError):
        openai_reasoning_effort(model_id, "minimal")
    known = known_model_metadata("openai", model_id)
    assert known is not None
    assert known.supports_temperature is True
    assert known.supports_top_p is True
    assert known.sampling_requires_reasoning_none is True


@pytest.mark.parametrize("model_id", ["gpt-5.2-pro", "gpt-5.4-pro", "gpt-5.5-pro", "gpt-5"])
def test_gpt_5x_siblings_without_a_documented_none_keep_their_ladders(model_id: str) -> None:
    """The pro tiers and gpt-5 document no "none" effort and expose no sampling hatch.

    Args:
        model_id: One neighbor of the gpt-5.2/5.4/5.5 base models.
    """
    assert "none" not in supported_reasoning_efforts(model_id, "reasoning_effort")
    known = known_model_metadata("openai", model_id)
    assert known is not None
    assert known.supports_temperature is False
    assert known.sampling_requires_reasoning_none is False


def test_sampling_hatch_still_rejects_temperature_at_every_effort_but_none() -> None:
    """Declaring the hatch admits sampling only at exact effort "none".

    Mirrors the provider's live 400 ("'temperature' does not support 0.3 with
    this model") at low and high, and its 200 at none, for gpt-5.2/5.4/5.5.
    """
    for effort in ("low", "medium", "high", "xhigh", None):
        with pytest.raises(ProviderParameterError) as excinfo:
            require_sampling_reasoning_compatibility(
                reasoning_effort=effort,
                sampling_requires_reasoning_none=True,
                temperature_requested=True,
                top_p_requested=False,
            )
        assert excinfo.value.param == "temperature"
    with pytest.raises(ProviderParameterError) as excinfo:
        require_sampling_reasoning_compatibility(
            reasoning_effort="high",
            sampling_requires_reasoning_none=True,
            temperature_requested=False,
            top_p_requested=True,
        )
    assert excinfo.value.param == "top_p"
    require_sampling_reasoning_compatibility(
        reasoning_effort="none",
        sampling_requires_reasoning_none=True,
        temperature_requested=True,
        top_p_requested=True,
    )


def test_exact_effort_support_covers_each_reasoning_wire_family() -> None:
    """Admission sees only values each provider can transmit without clamping."""
    assert supported_reasoning_efforts("gpt-5-pro", "openai_responses") == ("high",)
    assert supported_reasoning_efforts("gpt-5.2-pro", "reasoning_effort") == (
        "medium",
        "high",
        "xhigh",
    )
    assert supported_reasoning_efforts("claude-sonnet-4-6", "anthropic_adaptive") == (
        "low",
        "medium",
        "high",
        "max",
    )
    assert supported_reasoning_efforts("gemini-3-pro-preview", "gemini_thinking") == (
        "low",
        "high",
    )
    for gemini_38_flash in (
        "gemini-3.8-flash",
        "models/gemini-3.8-flash",
        "publishers/google/models/gemini-3.8-flash",
    ):
        assert supported_reasoning_efforts(gemini_38_flash, "gemini_thinking") == (
            "low",
            "medium",
            "high",
        )
    assert supported_reasoning_efforts("google/gemini-3.8-flash", "reasoning") == (
        "low",
        "medium",
        "high",
    )
    assert supported_reasoning_efforts("gemini-4-argon", "gemini_thinking") == (
        "none",
        "low",
        "medium",
        "high",
    )
    for model_id in ("gemini-4-neon", "gemini-4-hydrogen"):
        assert supported_reasoning_efforts(model_id, "gemini_thinking") == (
            "low",
            "medium",
            "high",
            "xhigh",
        )
    assert supported_reasoning_efforts("google/gemini-4-neon", "reasoning") == (
        "low",
        "medium",
        "high",
        "xhigh",
    )
    assert supported_reasoning_efforts("gemini-4-carbon", "gemini_thinking") == (
        "low",
        "medium",
        "high",
    )
    assert supported_reasoning_efforts("openai/gpt-5-pro", "reasoning") == ("high",)
    assert supported_reasoning_efforts("anthropic/claude-opus-5", "reasoning") == (
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )
    assert supported_reasoning_efforts("google/gemini-3.6-flash", "reasoning") == (
        "minimal",
        "low",
        "medium",
        "high",
    )


def test_a_provider_that_publishes_no_efforts_has_an_unknown_ladder() -> None:
    """No ladder is invented from a configured default or a catch-all family.

    gemma-4-26b-a4b-it was stamped ``["high"]`` from the Gemini catch-all and a
    caller's ``none`` was served at HIGH; every ``["medium"]`` ladder came from
    the configured default. Both are unknown now, so the effort passes through.
    """
    for model_id in ("vendor/reasoner", "google/gemma-4-26b-a4b-it"):
        assert reasoning_effort_ladder(model_id, "reasoning") is None
        assert supported_reasoning_efforts(model_id, "reasoning", configured_effort="medium") == ()
    assert reasoning_effort_ladder("gemma-4-26b-a4b-it", "gemini_thinking") is None
    assert reasoning_effort_ladder("vendor/reasoner", "reasoning", explicit_efforts=()) == ()
    assert reasoning_effort_ladder("gpt-5-pro", "openai_responses") == ("high",)
    assert gemini_thinking_level("gemma-4-26b-a4b-it", "none") == "none"
    assert default_reasoning_effort("vendor/reasoner", "reasoning") is None


def test_an_unknown_ladder_passes_the_callers_effort_through() -> None:
    """A rung with no known ladder accepts every effort verbatim, ``none`` included."""
    profile = GatewayWireProfile(
        dialect="openai_compatible",
        url="https://vendor.test",
        model_id="vendor/reasoner",
        supports_reasoning=True,
        reasoning_wire_format="reasoning",
        reasoning_effort="medium",
    )
    assert profile_reasoning_ladder(profile) is None
    for effort in ("none", "xhigh"):
        request = GatewayRequest(
            surface=GatewayApiSurface.CHAT_COMPLETIONS,
            messages=(GatewayMessage(role="user", content="hi"),),
            reasoning_effort=effort,
        )
        _public, provider = route_generation_parameter_requests((profile,), request)
        assert provider.reasoning_effort == effort
        assert dialect_stream_payload(profile, provider)["reasoning"] == {"effort": effort}


def test_maintained_tables_declare_mandatory_reasoning_only_where_documented() -> None:
    """Only a documented no-off-switch family is mandatory; unknown never is."""
    assert maintained_reasoning_mandatory("gpt-5-pro", "openai_responses")
    assert maintained_reasoning_mandatory("openai/o3", "reasoning")
    assert maintained_reasoning_mandatory("gemini-3.8-flash", "gemini_thinking")
    assert maintained_reasoning_mandatory("claude-opus-5-5", "anthropic_adaptive")
    assert not maintained_reasoning_mandatory("claude-opus-4-8", "anthropic_adaptive")
    assert not maintained_reasoning_mandatory("gpt-5.5", "openai_responses")
    assert not maintained_reasoning_mandatory("vendor/reasoner", "reasoning")
    assert not maintained_reasoning_mandatory("google/gemma-4-26b-a4b-it", "reasoning")


def test_default_effort_is_always_valid_for_the_exact_model() -> None:
    """Catalog defaults prefer medium, but never pin a level the model rejects."""
    assert default_reasoning_effort("gpt-5.6-sol", "openai_responses") == "medium"
    assert default_reasoning_effort("gpt-5-pro", "openai_responses") == "high"
    assert default_reasoning_effort("gemini-3-pro-preview", "gemini_thinking") == "high"
    assert default_reasoning_effort("gemini-4-argon", "gemini_thinking") == "medium"
    # Neon and Hydrogen think at HIGH unconfigured; Carbon at MEDIUM.
    assert default_reasoning_effort("gemini-4-neon", "gemini_thinking") == "high"
    assert default_reasoning_effort("models/gemini-4-hydrogen", "gemini_thinking") == "high"
    assert default_reasoning_effort("google/gemini-4-neon", "reasoning") == "high"
    assert default_reasoning_effort("gemini-4-carbon", "gemini_thinking") == "medium"


def test_adaptive_only_thinking_families_match_the_live_api_boundary() -> None:
    """The adaptive-only set was verified against the live API on 2026-08-28:
    the xhigh generation rejects thinking.type.enabled while the 4.6/4.5 line
    still honors budgeted thinking verbatim."""
    from exp.runtime.models.providers.reasoning_compat import anthropic_adaptive_only_thinking

    for model in (
        "claude-fable-5",
        "claude-mythos-5",
        "claude-opus-5",
        "claude-opus-4-8",
        "claude-opus-4.7",
        "claude-sonnet-5",
    ):
        assert anthropic_adaptive_only_thinking(model), model
    for model in ("claude-sonnet-4-6", "claude-opus-4-6", "claude-haiku-4-5", "claude-haiku-4.5"):
        assert not anthropic_adaptive_only_thinking(model), model


def test_anthropic_point_releases_inherit_their_generation_effort_contract() -> None:
    """Generation prefixes match point releases by construction.

    claude-fable-5-1 (launched 2026-09-01, verified live: adaptive-only
    thinking, efforts low through max with ultra rejected by name) must
    resolve claude-fable-5's family without a table edit, and so must the
    next minor.
    """
    for model_id in ("claude-fable-5-1", "claude-fable-5.1", "claude-sonnet-5-2"):
        assert anthropic_adaptive_only_thinking(model_id) is True, model_id
        assert anthropic_reasoning_effort(model_id, "xhigh") == "xhigh"
        assert anthropic_reasoning_effort(model_id, "max") == "max"
    with pytest.raises(UnsupportedReasoningEffortError):
        anthropic_reasoning_effort("claude-fable-5-1", "ultra")
    # Pre-adaptive families stay budgeted.
    assert anthropic_adaptive_only_thinking("claude-haiku-4-5") is False


def _thinking_off_request() -> GatewayRequest:
    return GatewayRequest(
        surface=GatewayApiSurface.MESSAGES,
        messages=(GatewayMessage(role="user", content="Summarize briefly."),),
        maximum_output_tokens=4096,
        provider_thinking_config={"type": "disabled"},
    )


@pytest.mark.parametrize("verbatim_model", ("claude-haiku-4-5", "claude-opus-4-8"))
def test_mixed_route_narrows_thinking_off_to_rungs_that_honor_it(verbatim_model: str) -> None:
    """The substitute never shares a route with a rung that takes off verbatim.

    One shaped request serves a whole route, so a route holding both would
    carry adaptive thinking onto the verbatim rung (Haiku 4.5 refuses it).
    """
    always = _anthropic_profile("claude-opus-5-5")
    verbatim = replace(_anthropic_profile(verbatim_model), reasoning_effort=None)
    request = _thinking_off_request()
    assert compatible_generation_parameter_profile_indexes((always, verbatim), request) == (1,)
    assert compatible_generation_parameter_profile_indexes((verbatim, always), request) == (0,)
    with pytest.raises(ProviderParameterError) as error:
        route_generation_parameter_requests((always, verbatim), request)
    assert error.value.param == "thinking.type"


@pytest.mark.parametrize("verbatim_model", ("claude-haiku-4-5", "claude-opus-4-8"))
def test_a_kept_substituting_rung_never_shares_a_route_with_a_verbatim_one(
    verbatim_model: str,
) -> None:
    """A kept always-reasoning rung (a live reasoning pin's issuer) serves thinking-off
    with its substitute alone: the verbatim rung would refuse the one shaped request."""
    always = _anthropic_profile("claude-opus-5-5")
    verbatim = replace(_anthropic_profile(verbatim_model), reasoning_effort=None)
    request = _thinking_off_request()
    profiles = (always, verbatim)
    kept = compatible_generation_parameter_profile_indexes(profiles, request, keep=0)
    assert kept == (0,)
    public, provider = route_generation_parameter_requests(
        tuple(profiles[index] for index in kept), request
    )
    assert provider.provider_thinking_config == {"type": "adaptive", "display": "omitted"}
    assert "thinking.type->adaptive" in public.ignored_parameters
    assert compatible_generation_parameter_profile_indexes(profiles, request, keep=1) == (1,)


def test_all_always_thinking_route_keeps_every_rung_for_thinking_off() -> None:
    """A route of always-reasoning rungs serves the substitute on each of them."""
    profiles = (_anthropic_profile("claude-opus-5-5"), _anthropic_profile("claude-fable-5-1"))
    request = _thinking_off_request()
    assert compatible_generation_parameter_profile_indexes(profiles, request) == (0, 1)
    public, provider = route_generation_parameter_requests(profiles, request)
    assert provider.provider_thinking_config == {"type": "adaptive", "display": "omitted"}
    assert "thinking.type->adaptive" in public.ignored_parameters


def test_only_gemini_3_flash_families_with_minimal_ride_it_for_none() -> None:
    """``none`` rides MINIMAL only where the exact ladder has minimal and no off level."""
    for model_id in (
        "gemini-3.1-flash-lite",
        "gemini-3.6-flash",
        "gemini-3-flash-preview",
        "models/gemini-3.5-flash",
        "publishers/google/models/gemini-3.5-flash-lite",
        "google/gemini-3.1-flash-lite",
    ):
        assert gemini_none_rides_minimal(model_id), model_id
    for model_id in (
        # Flash generations that refuse MINIMAL by name.
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        # Not flash, or a real off level of their own.
        "gemini-3-pro-preview",
        "gemini-3.1-pro-preview",
        "gemini-2.5-flash",
        "gemini-4-argon",
        "gemini-3.99-flash-unknown",
    ):
        assert not gemini_none_rides_minimal(model_id), model_id
