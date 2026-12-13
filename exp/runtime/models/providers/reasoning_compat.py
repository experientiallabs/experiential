"""Provider-specific support and normalization for reasoning-effort controls."""

from __future__ import annotations

import logging
import os
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Final, cast

from pydantic import JsonValue

from exp.common.models.known_models import canonical_model_id, known_model_metadata
from exp.common.models.model import ReasoningEffort
from exp.runtime.models.providers.anthropic_tool_compat import matches_anthropic_release
from exp.runtime.models.providers.errors import (
    ProviderParameterError,
    UnsupportedReasoningEffortError,
)

if TYPE_CHECKING:
    from exp.runtime.gateway.contracts import GatewayRequest
    from exp.runtime.models.providers.base import GatewayWireProfile

_logger = logging.getLogger(__name__)

REASONING_DISPLAY_ENVIRONMENT: Final = "EXP_GATEWAY_REASONING_DISPLAY"
"""Process-wide reasoning display kill switch: ``0`` withholds every rung's
reasoning display copy and stops asking providers for readable reasoning
(Anthropic summarized display, Gemini thoughts, OpenAI summaries), restoring
the provider defaults. Read per request."""


def reasoning_display_enabled() -> bool:
    """Return whether the reasoning display kill switch leaves display on.

    Returns:
        ``False`` only when ``EXP_GATEWAY_REASONING_DISPLAY`` is ``0``.
    """
    return os.environ.get(REASONING_DISPLAY_ENVIRONMENT, "1") != "0"


REASONING_EFFORTS = (
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "ultra",
    "max",
)
_EFFORT_ORDER = REASONING_EFFORTS


def default_reasoning_effort(
    model_id: str,
    wire_format: str,
    *,
    configured_fallback: ReasoningEffort = "medium",
) -> ReasoningEffort | None:
    """Choose a valid explicit route pin without normalizing a caller value."""
    supported = supported_reasoning_efforts(
        model_id,
        wire_format,
        configured_effort=configured_fallback,
    )
    if (
        wire_format in {"anthropic_adaptive", "reasoning"}
        and matches_anthropic_release(model_id, ("claude-sonnet-5-5",))
        and "high" in supported
    ):
        return "high"
    if wire_format in {"gemini_thinking", "reasoning"} and _gemini_defaults_to_high(model_id):
        return "high"
    if "medium" in supported:
        return "medium"
    if "high" in supported:
        return "high"
    return cast("ReasoningEffort", supported[0]) if supported else None


def _gemini_defaults_to_high(model_id: str) -> bool:
    """Whether a Gemini family's own default thinking level is HIGH, not MEDIUM.

    Gemini 4 Neon and Hydrogen default to HIGH (Google's thinking docs and
    the Neon launch notes), so a MEDIUM catalog default would quietly think
    less than the model does unconfigured.
    """
    family = _gemini_family(model_id.rsplit("/", 1)[-1])
    return family.startswith(("gemini-4-neon", "gemini-4-hydrogen"))


def efforts_by_nearness(
    requested: str,
    supported: Collection[str],
) -> tuple[ReasoningEffort, ...]:
    """Order supported efforts by closeness to the request on the ladder.

    Distance is measured in ladder positions (none < minimal < low < medium <
    high < xhigh < ultra < max); a tie prefers the LOWER level. Callers must
    restrict candidates to permitted substitutions and disclose any change:
    this helper only orders the candidates.

    Args:
        requested: Caller-provided effort value.
        supported: Efforts the route's deployments can preserve.

    Returns:
        Supported efforts from nearest to farthest, empty when the requested
        value is not a known level or nothing is supported.
    """
    if requested not in _EFFORT_ORDER:
        return ()
    requested_index = _EFFORT_ORDER.index(requested)
    ordered = sorted(
        (effort for effort in _EFFORT_ORDER if effort in supported),
        key=lambda effort: (
            abs(_EFFORT_ORDER.index(effort) - requested_index),
            _EFFORT_ORDER.index(effort),
        ),
    )
    return cast("tuple[ReasoningEffort, ...]", tuple(ordered))


def require_sampling_reasoning_compatibility(
    *,
    reasoning_effort: str | None,
    sampling_requires_reasoning_none: bool,
    temperature_requested: bool,
    top_p_requested: bool,
) -> None:
    """Reject sampling controls that require an exact no-reasoning mode."""
    if not sampling_requires_reasoning_none or reasoning_effort == "none":
        return
    param = "temperature" if temperature_requested else "top_p"
    if not temperature_requested and not top_p_requested:
        return
    raise ProviderParameterError(
        message=(
            f"The parameter {param!r} is supported by this model only when "
            "reasoning_effort is 'none'. Set reasoning_effort to 'none' or remove the "
            "sampling control."
        ),
        param=param,
        code="invalid_parameter",
    )


def supported_reasoning_efforts(
    model_id: str,
    wire_format: str,
    *,
    configured_effort: str | None = None,
    explicit_efforts: Collection[str] | None = None,
) -> tuple[str, ...]:
    """Return the known efforts a route can send, empty when the ladder is unknown.

    A thin view over :func:`reasoning_effort_ladder` for callers that need a
    plain tuple. An unknown ladder reads as empty here; callers that must tell
    "no levels" from "unknown" call :func:`reasoning_effort_ladder` directly.

    Args:
        model_id: Exact provider model identifier.
        wire_format: Provider field used to carry reasoning effort.
        configured_effort: The catalog default effort. Accepted for hosts that
            still pass it; it is a default only and never forms a ladder.
        explicit_efforts: Exact provider-published values for this deployment.

    Returns:
        Canonically ordered efforts, or an empty tuple when none are known.
    """
    del configured_effort
    return reasoning_effort_ladder(model_id, wire_format, explicit_efforts=explicit_efforts) or ()


def reasoning_effort_ladder(
    model_id: str,
    wire_format: str,
    *,
    explicit_efforts: Collection[str] | None = None,
) -> tuple[str, ...] | None:
    """Return the exact efforts a route can send, or ``None`` when they are unknown.

    An explicit declaration wins. Otherwise the maintained provider-family
    tables answer for the families they document. A family no table documents
    has an UNKNOWN ladder: no single effort is invented from a configured
    default, so a caller effort passes through as requested and the provider,
    not a guessed ladder, decides it.

    Args:
        model_id: Exact provider model identifier.
        wire_format: Provider field used to carry reasoning effort.
        explicit_efforts: Exact provider-published values for this deployment.

    Returns:
        Canonically ordered efforts; an empty tuple on a wire with no effort
        control; ``None`` when the family's ladder is unknown.
    """
    if explicit_efforts is not None:
        return tuple(effort for effort in _EFFORT_ORDER if effort in explicit_efforts)
    supported = _maintained_reasoning_efforts(model_id, wire_format)
    if supported is None:
        return None
    return tuple(effort for effort in _EFFORT_ORDER if effort in supported)


def _maintained_reasoning_efforts(model_id: str, wire_format: str) -> Collection[str] | None:
    """Return a documented family ladder, empty for an effortless wire, else ``None``."""
    if wire_format in {"openai_responses", "reasoning_effort"}:
        return _openai_supported_efforts(model_id)
    if wire_format == "anthropic_adaptive":
        return _anthropic_supported_efforts(model_id)
    if wire_format == "gemini_thinking":
        return _gemini_supported_efforts(model_id)
    if wire_format != "reasoning":
        return ()
    normalized = model_id.lower()
    if normalized.startswith("openai/"):
        return _openai_supported_efforts(model_id)
    if normalized.startswith("anthropic/"):
        return _anthropic_supported_efforts(model_id.split("/", 1)[-1])
    if normalized.startswith("google/"):
        return _gemini_supported_efforts(model_id.split("/", 1)[-1])
    return None


def maintained_reasoning_mandatory(model_id: str, wire_format: str) -> bool:
    """Whether a maintained provider table documents that this model cannot stop reasoning.

    True for an Anthropic always-thinking release, and for an OpenAI or Gemini
    family whose documented ladder has no ``none`` level (those providers
    document no off switch for such families: OpenAI's o-series and GPT-5
    reasoning tiers, Gemini 2.5 Pro and Gemini 3 and later). Anthropic's
    effort tables never list ``none`` (the off switch is omitting
    ``thinking``), so only the always-thinking releases count there. A family
    no table documents is never mandatory: unknown is not "cannot stop".

    Args:
        model_id: Exact provider model identifier.
        wire_format: Provider field used to carry reasoning effort.

    Returns:
        ``True`` only when a maintained table positively documents it.
    """
    bare = model_id.split("/", 1)[-1] if wire_format == "reasoning" else model_id
    if wire_format == "anthropic_adaptive" or model_id.lower().startswith("anthropic/"):
        return anthropic_always_thinks(bare)
    if wire_format not in {"openai_responses", "reasoning_effort", "gemini_thinking", "reasoning"}:
        return False
    ladder = _maintained_reasoning_efforts(model_id, wire_format)
    return bool(ladder) and "none" not in (ladder or ())


def anthropic_always_thinks(model_id: str) -> bool:
    """Return whether an Anthropic model reasons on every request (no off switch)."""
    normalized = _normalized_model(model_id)
    return any(
        family in normalized for family in _ANTHROPIC_ALWAYS_THINKING_FAMILIES
    ) or matches_anthropic_release(model_id, _ANTHROPIC_ALWAYS_THINKING_RELEASES)


# Family entries are GENERATION PREFIXES matched as substrings of the
# normalized model id (dots and underscores become hyphens), so point
# releases inherit their generation's contract by construction:
# claude-fable-5-1 matches "claude-fable-5" (verified live 2026-09-01, the
# 5.1 launch). A NEW generation (claude-fable-6) matches nothing and must be
# added here deliberately; the known-models drift gate fails by name when a
# served Anthropic listing id resolves no generation contract.
_ANTHROPIC_ADAPTIVE_ONLY_FAMILIES = (
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-sonnet-5",
)
_ANTHROPIC_ALWAYS_THINKING_FAMILIES = (
    "claude-fable-5",
    "claude-mythos-5",
    "claude-mythos-preview",
)
# Opus 5.5 changes the off-switch contract without changing the whole generation.
_ANTHROPIC_ALWAYS_THINKING_RELEASES = ("claude-opus-5-5",)
# Generations that run adaptive thinking when the request carries no thinking
# config. Opus 4.7 and 4.8 run WITHOUT thinking then, so they are absent.
_ANTHROPIC_DEFAULT_THINKING_FAMILIES = (
    *_ANTHROPIC_ALWAYS_THINKING_FAMILIES,
    "claude-opus-5",
    "claude-sonnet-5",
)


def anthropic_adaptive_only_thinking(model_id: str) -> bool:
    """Return whether enabling thinking forbids a manual token budget.

    These families reject budgeted ``thinking.type.enabled``. That does not
    imply that thinking cannot be disabled: older Sonnet and Opus releases
    support an off switch, while Opus 5.5 always reasons adaptively. Sonnet 5.5
    additionally supports its non-budgeted ``between_tools`` mode.

    Args:
        model_id: Exact Anthropic model identifier.

    Returns:
        ``True`` when enabling thinking requires adaptive rather than a budget.
    """
    normalized = _normalized_model(model_id)
    return any(family in normalized for family in _ANTHROPIC_ADAPTIVE_ONLY_FAMILIES)


def bedrock_adaptive_thinking_model(model_id: str) -> bool:
    """Return whether a Bedrock model id is Claude of the adaptive-thinking generation.

    Converse forwards ``additionalModelRequestFields`` into the Anthropic
    request body, so these families take ``thinking: {type: adaptive,
    display}`` and ``output_config.effort`` exactly as the Messages wire does
    (verified live 2026-10-19 on us.anthropic opus-4-7, opus-4-8, opus-5,
    sonnet-5, fable-5 and fable-5-1 at high and max). Older Claude releases
    on Bedrock (budgeted thinking, no effort ladder) and every non-Claude
    Bedrock model keep no reasoning control on this wire.

    Args:
        model_id: Exact Bedrock model or inference-profile identifier.

    Returns:
        ``True`` for a Claude inference profile of an adaptive-only family.
    """
    return "anthropic.claude" in model_id.lower() and anthropic_adaptive_only_thinking(model_id)


def anthropic_thinks_without_config(model_id: str) -> bool:
    """Return whether a request with no thinking config still runs adaptive thinking.

    Args:
        model_id: Exact Anthropic model identifier.

    Returns:
        ``True`` for the generations whose omitted ``thinking`` means adaptive.
    """
    normalized = _normalized_model(model_id)
    return any(family in normalized for family in _ANTHROPIC_DEFAULT_THINKING_FAMILIES)


def anthropic_budgeted_enabled_only(model_id: str) -> bool:
    """Whether an Anthropic model reasons via a token budget but rejects adaptive.

    haiku-4-5 is marked ``supports_reasoning`` yet is NOT the effort/adaptive
    generation (``supports_reasoning_effort`` is False), so it honors a
    budgeted ``thinking: {type: enabled, budget_tokens}`` config while
    rejecting ``thinking: {type: adaptive}`` and ``output_config.effort`` by
    name. The effort generation (sonnet-4-6, opus-5, fable-5-1, ...) carries
    ``supports_reasoning_effort`` and accepts the adaptive object verbatim,
    so it is NOT one of these.

    Args:
        model_id: Exact Anthropic model identifier.

    Returns:
        ``True`` only for a reasoning model whose depth is a token budget and
        which rejects an adaptive thinking config.
    """
    known = known_model_metadata("anthropic", model_id)
    if known is None:
        return False
    return known.supports_reasoning is True and not known.supports_reasoning_effort


MINIMUM_THINKING_BUDGET_TOKENS = 1024
"""Smallest budget Anthropic accepts for an ``enabled`` thinking config."""

MAXIMUM_THINKING_BUDGET_TOKENS = 16384
"""Ceiling on a gateway-derived thinking budget when the caller supplied none."""


def anthropic_thinking_budget_tokens(maximum_output_tokens: int | None) -> int | None:
    """Return a legal ``budget_tokens`` for a translated enabled config, or None.

    Anthropic requires ``1024 <= budget_tokens < max_tokens`` for an enabled
    thinking config. With no effort→budget table to consult, the budget is
    half the caller's output ceiling, clamped to a sane band. An unbounded
    caller (no ceiling) takes the band ceiling. When the ceiling is too small
    to admit any legal budget the translation is impossible and the caller
    must fall through to the drop path.

    Args:
        maximum_output_tokens: The caller's output-token ceiling, if any.

    Returns:
        A legal budget, or ``None`` when no budget fits the ceiling.
    """
    if maximum_output_tokens is None:
        return MAXIMUM_THINKING_BUDGET_TOKENS
    budget = min(
        max(maximum_output_tokens // 2, MINIMUM_THINKING_BUDGET_TOKENS),
        MAXIMUM_THINKING_BUDGET_TOKENS,
    )
    if MINIMUM_THINKING_BUDGET_TOKENS <= budget < maximum_output_tokens:
        return budget
    return None


def anthropic_reasoning_effort(model_id: str, effort: str) -> str:
    """Return one exact Anthropic effort or reject it before provider dispatch."""
    return _require_exact_effort(
        model_id,
        effort,
        _anthropic_supported_efforts(model_id),
    )


def gemini_thinking_level(model_id: str, effort: str) -> str:
    """Return one exact Gemini thinking level or reject it before dispatch."""
    supported = _gemini_supported_efforts(model_id)
    if supported is None:
        # An undocumented family: the effort passes through as requested.
        return effort
    return _require_exact_effort(model_id, effort, supported)


_GEMINI_2_5_THINKING_BUDGETS = {"none": 0, "low": 1_024, "medium": 8_192, "high": 24_576}
"""Gemini 2.5 effort budgets, the values Google's OpenAI-compatible endpoint maps.

Every value sits inside each 2.5 family's documented budget range (Pro
128-32,768, Flash 0-24,576, Flash-Lite 0 or 512-24,576); probed live on AI
Studio and Vertex 2026-10-19.
"""


def gemini_thinking_budget(model_id: str, level: str) -> int | None:
    """Return the ``thinkingBudget`` carrying one validated effort, or None.

    Gemini 2.5 has no ``thinkingLevel`` (both AI Studio and Vertex answer 400
    "thinking_level is not supported"), so every 2.5 effort rides a budget.
    Later families take ``thinkingLevel`` and use a budget only to switch
    thinking off (``none`` is a zero budget; the field has no off value).

    Args:
        model_id: Exact Gemini model identifier.
        level: An effort already validated by :func:`gemini_thinking_level`.

    Returns:
        The budget to send, or None when the effort rides ``thinkingLevel``.
    """
    if _gemini_family(model_id).startswith("gemini-2-5-"):
        return _GEMINI_2_5_THINKING_BUDGETS[level]
    return 0 if level == "none" else None


def gemini_thinks_by_default(model_id: str) -> bool:
    """Whether a Gemini model thinks when the request sets no thinking control.

    Gemini 2.5 Flash-Lite thinks only when given a budget; Vertex refuses
    ``includeThoughts`` on a request that leaves thinking off ("include_thoughts
    is only enabled when thinking is enabled"). Every other family thinks by
    default.

    Args:
        model_id: Exact Gemini model identifier.

    Returns:
        False only for a family whose thinking is off unless budgeted.
    """
    return not _gemini_family(model_id).startswith("gemini-2-5-flash-lite")


GEMINI_NONE_SUBSTITUTE_EFFORT: Final = "minimal"
"""The level a Gemini 3 Flash rung dispatches for a caller's ``none``."""


def gemini_none_rides_minimal(model_id: str) -> bool:
    """Whether a caller's ``none`` dispatches as ``minimal`` on this Gemini model.

    The Gemini 3 Flash families have no thinking-off level: ``thinkingLevel``
    stops at MINIMAL, the provider's own "closest to off" (it may still think a
    little). OpenRouter serves ``none`` to these models as minimal, and
    pinned clients send ``none`` to every model, so a house Gemini rung that
    refused it handed every such request to OpenRouter. The substitute is a
    disclosed rewrite (``reasoning_effort->minimal``), never a ``none`` tier on
    the ladder: the rung still does not honor a real off switch, and every
    consumer that asks "can this rung stop reasoning" keeps the true answer.
    Only flash families whose exact ladder carries ``minimal`` and lacks
    ``none`` qualify (gemini-3.7-flash and 3.8-flash refuse MINIMAL by name).

    Args:
        model_id: Exact provider model id, bare (``gemini-3.1-flash-lite``) or
            prefixed (``models/``, ``publishers/google/models/``, ``google/``).

    Returns:
        ``True`` when ``none`` should dispatch as ``minimal`` with disclosure.
    """
    bare = model_id.rsplit("/", 1)[-1]
    family = _gemini_family(bare)
    if not family.startswith("gemini-3") or "flash" not in family:
        return False
    supported = _gemini_supported_efforts(bare) or ()
    return GEMINI_NONE_SUBSTITUTE_EFFORT in supported and "none" not in supported


def _gemini_family(model_id: str) -> str:
    """Normalize a Gemini model id to the bare family form the tables match."""
    return (
        _normalized_model(model_id)
        .removeprefix("publishers/google/models/")
        .removeprefix("models/")
    )


def _gemini_supported_efforts(model_id: str) -> Collection[str] | None:
    """Return documented native thinking levels for one Gemini family, ``None`` if unknown."""
    normalized = _gemini_family(model_id)
    if "gemini-4-neon" in normalized or "gemini-4-hydrogen" in normalized:
        # Google's thinking docs (AI Studio and Vertex, 2026-11-20): LOW,
        # MEDIUM, HIGH and XHIGH, default HIGH; MINIMAL answers an error and
        # a thinkingBudget on a Gemini 4 model is 400 INVALID_ARGUMENT, so
        # there is no "none" (it would ride a zero budget).
        supported: Collection[str] = ("low", "medium", "high", "xhigh")
    elif "gemini-4-carbon" in normalized:
        # Same docs: LOW, MEDIUM and HIGH, default MEDIUM; no MINIMAL, no
        # XHIGH and no thinkingBudget.
        supported = ("low", "medium", "high")
    elif "gemini-4-argon" in normalized:
        # Live on AI Studio 2026-10-13: LOW, MEDIUM and HIGH are accepted and
        # think measurably differently (0 / ~150-400 / ~1000-1350 thought
        # tokens on one prompt); MINIMAL and XHIGH answer 400. "none" rides
        # thinkingBudget 0, which this model accepts with zero thoughts.
        supported = ("none", "low", "medium", "high")
    elif "gemini-3-8-flash" in normalized:
        # Probed live 2026-10-20 on Vertex (global generateContent) and AI
        # Studio: LOW, MEDIUM and HIGH are accepted and think measurably more
        # at each step (Vertex 573 / 777 / 811, AI Studio 400 / 916 / 1707
        # thought tokens on one prompt). MINIMAL answers 400 on both ("not
        # supported for this model") and XHIGH is not a field value. "none" is
        # absent: thinkingBudget 0 is accepted but the model still thinks
        # (290 and 604 thought tokens), so it would not be an off switch.
        supported = ("low", "medium", "high")
    elif "gemini-3-7-flash" in normalized or "gemini-3-1-pro" in normalized:
        supported = ("low", "medium", "high")
    elif "gemini-3-pro" in normalized:
        supported = ("low", "high")
    elif "gemini-3-1-flash-lite-image" in normalized:
        supported = ("minimal", "high")
    elif any(
        family in normalized
        for family in (
            "gemini-3-6-flash",
            "gemini-3-5-flash",
            "gemini-3-5-flash-lite",
            "gemini-3-1-flash-lite",
            "gemini-3-flash",
        )
    ):
        supported = ("minimal", "low", "medium", "high")
    elif normalized.startswith("gemini-2-5-pro"):
        # 2.5 Pro only works in thinking mode: a zero budget answers 400.
        supported = ("low", "medium", "high")
    elif normalized.startswith("gemini-2-5-"):
        supported = ("none", "low", "medium", "high")
    else:
        # No documented ladder for this id (a new variant, or a Gemma model
        # served under google/): unknown, so a caller effort passes through
        # and the provider decides, instead of an invented HIGH-only ladder.
        return None
    return supported


def openai_reasoning_effort(model_id: str, effort: str) -> str:
    """Return one exact effort accepted by the exact OpenAI model family."""
    supported = _openai_supported_efforts(model_id)
    if supported is None:
        # Preserve explicitly configured third-party OpenAI-compatible wires.
        return effort
    return _require_exact_effort(model_id, effort, supported)


def _openai_supported_efforts(model_id: str) -> Collection[str] | None:
    """Return exact documented efforts for one maintained OpenAI model family."""
    provider_model = model_id.split("/", 1)[-1]
    identity = canonical_model_id("openai", provider_model)
    if identity == "gpt-5-pro":
        supported: Collection[str] = ("high",)
    elif identity in {"gpt-5.2-pro", "gpt-5.4-pro", "gpt-5.5-pro"}:
        supported = ("medium", "high", "xhigh")
    elif identity.startswith("gpt-5.6-"):
        # Provider-verified 2026-08-28: gpt-5.6-sol and gpt-5.6-codex accept
        # exactly these seven and reject "ultra" by name.
        supported = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
    elif identity in {
        "gpt-5.2",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.4-nano",
        "gpt-5.5",
    }:
        # Each model page documents "none, low, medium, high and xhigh".
        # Provider-verified 2026-09-03 on direct OpenAI (all five) and Azure
        # OpenAI (gpt-5.4): "none" answers with zero reasoning tokens and is
        # the only effort at which temperature and top_p are honored; every
        # other effort rejects them with 400 unsupported_value. Without
        # "none" on this ladder the sampling hatch declared by
        # sampling_requires_reasoning_none is unreachable.
        supported = ("none", "low", "medium", "high", "xhigh")
    elif identity == "gpt-5.1":
        supported = ("none", "low", "medium", "high")
    elif identity in {"gpt-5", "gpt-5-mini", "gpt-5-nano"}:
        supported = ("minimal", "low", "medium", "high")
    elif identity.startswith(("o1", "o3", "o4")):
        supported = ("low", "medium", "high")
    else:
        return None
    return supported


def _anthropic_supported_efforts(model_id: str) -> Collection[str]:
    """Return exact native effort values accepted by one Anthropic model."""
    normalized = _normalized_model(model_id)
    xhigh_families = (
        "claude-fable-5",
        "claude-mythos-5",
        "claude-opus-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-sonnet-5",
    )
    supported = ["low", "medium", "high"]
    if any(family in normalized for family in xhigh_families):
        supported.append("xhigh")
    max_families = (
        "claude-fable-5",
        "claude-mythos-5",
        "claude-mythos-preview",
        "claude-opus-5",
        "claude-opus-4-8",
        "claude-opus-4-7",
        "claude-opus-4-6",
        "claude-sonnet-5",
        "claude-sonnet-4-6",
    )
    if any(family in normalized for family in max_families):
        supported.append("max")
    return tuple(supported)


def _require_exact_effort(
    model_id: str,
    effort: str,
    supported: Collection[str],
) -> str:
    """Reject an effort a known provider model would otherwise clamp or reject."""
    if effort in supported:
        return effort
    ordered = tuple(candidate for candidate in _EFFORT_ORDER if candidate in supported)
    raise UnsupportedReasoningEffortError(
        effort=effort,
        supported_efforts=ordered,
        param="reasoning_effort",
    )


def _normalized_model(model_id: str) -> str:
    """Normalize common provider separators without weakening identity checks."""
    return model_id.lower().replace(".", "-").replace("_", "-")


def fill_bare_enabled_budget(
    config: Mapping[str, object], maximum_output_tokens: int | None
) -> dict[str, object] | None:
    """Give a budget-less ``enabled`` thinking config the derived legal budget.

    Claude Code sends ``{"type": "enabled"}``; the Anthropic wire requires
    ``1024 <= budget_tokens < max_tokens``. The fill is the same derivation the
    adaptive->enabled translation uses, so both paths agree on the depth an
    unspecified budget means.

    Args:
        config: The caller's verbatim thinking object (type ``enabled``, no
            budget).
        maximum_output_tokens: The caller's reply ceiling.

    Returns:
        The config with ``budget_tokens`` filled, or ``None`` when no legal
        budget fits under the ceiling (the caller cannot request thinking on
        this turn at all).
    """
    budget = anthropic_thinking_budget_tokens(maximum_output_tokens)
    if budget is None:
        return None
    return {**config, "budget_tokens": budget}


THINKING_BUDGET_DERIVED_DISCLOSURE = "thinking.budget_tokens->derived"
"""Disclosure recorded when a bare ``enabled`` config (no budget, Claude Code's
shape) is forwarded to an Anthropic rung with the gateway's derived budget."""


def require_between_tools_support(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
) -> None:
    """Validate the exact native contract without translating this thinking mode.

    Between-tools reasoning is neither disabled nor a portable effort request.
    Its only carrier is a Sonnet 5.5 Messages rung, at low, medium or high
    effort. Check the effective wire value, including a verbatim output config
    and any required profile default, before other shaping can alter it.

    Args:
        profiles: Every rung the shaped request could dispatch to.
        request: The caller's canonical request, including native thinking fields.

    Raises:
        ProviderParameterError: The shape, model, dialect or effort is unsupported.
    """
    config = request.provider_thinking_config
    if config is None or config.get("type") != "between_tools":
        return
    extras = sorted(set(config) - {"type"})
    if extras:
        raise ProviderParameterError(
            message=(
                "Thinking type 'between_tools' accepts only the 'type' field. "
                "Remove the other thinking fields, or use adaptive thinking."
            ),
            param=f"thinking.{extras[0]}",
            code="invalid_parameter",
        )
    for profile in profiles:
        if profile.dialect != "anthropic_messages" or not matches_anthropic_release(
            profile.model_id, ("claude-sonnet-5-5",)
        ):
            raise ProviderParameterError(
                message=(
                    "Thinking type 'between_tools' requires Claude Sonnet 5.5 on a native "
                    "Anthropic Messages route. Choose a supported route, or explicitly "
                    "choose a thinking mode that this route supports."
                ),
                param="thinking.type",
                code="unsupported_parameter",
            )
        effort: JsonValue = request.reasoning_effort
        effort_parameter = request.caller_effort_parameter
        if effort is None and profile.reasoning_effort_required:
            effort = profile.reasoning_effort
        if effort is None:
            effort = "high"
        if (
            request.provider_output_config is not None
            and "effort" in request.provider_output_config
        ):
            effort = request.provider_output_config["effort"]
            effort_parameter = "output_config.effort"
        if effort not in ("low", "medium", "high"):
            raise ProviderParameterError(
                message=(
                    "Thinking type 'between_tools' requires effort 'low', 'medium' or 'high'. "
                    "Choose one of these efforts, or use adaptive thinking for higher effort."
                ),
                param=effort_parameter,
                code="invalid_parameter",
            )


def shape_anthropic_thinking_config(
    profiles: Sequence[GatewayWireProfile],
    request: GatewayRequest,
    provider_updates: dict[str, object],
    ignored: list[str],
) -> None:
    """Family-gate a caller thinking config for a route with Anthropic rungs.

    Budgeted-enabled support and the ability to disable thinking are separate
    model facts. Valid off switches travel verbatim. On a model no effort can
    stop reasoning, the off switch dispatches as the provider's own substitute,
    adaptive thinking at effort ``low`` with the reasoning withheld, and both
    rewrites are disclosed. Any other unsupported off switch is refused before
    dispatch rather than removed. A bare ``enabled`` config
    gets a disclosed budget only once its output ceiling is known. When the
    ceiling is omitted, per-rung payload construction derives the budget from
    that rung's required output limit. An impossible budget is a refusal.

    Args:
        profiles: The route's wire profiles.
        request: The caller's canonical request; ``provider_thinking_config``
            must be present.
        provider_updates: The dispatched-request overrides, written in place.
        ignored: The route's disclosure list, appended in place.

    Raises:
        ProviderParameterError: The config names a mode this family rejects.
    """
    config = request.provider_thinking_config
    if config is None:
        return

    def disclose(path: str) -> None:
        """Record a changed parameter exactly once."""
        if path not in ignored:
            ignored.append(path)

    config_type = str(config.get("type"))
    adaptive_only = all(anthropic_adaptive_only_thinking(profile.model_id) for profile in profiles)
    budgeted_enabled_only = all(
        profile.dialect == "anthropic_messages"
        and anthropic_budgeted_enabled_only(profile.model_id)
        for profile in profiles
    )
    if budgeted_enabled_only and config_type == "adaptive":
        raise ProviderParameterError(
            message=(
                "The parameter 'thinking.type' cannot be 'adaptive' on this model: "
                "it reasons via an explicit token budget. Send thinking "
                "{type: 'enabled', budget_tokens: N} or remove the field."
            ),
            param="thinking.type",
            code="unsupported_parameter",
        )
    if adaptive_only and "budget_tokens" in config:
        raise ProviderParameterError(
            message=(
                "This model cannot enforce thinking.budget_tokens. Choose a model that "
                "supports a thinking-token budget, or explicitly remove the budget and "
                "use adaptive thinking with effort instead."
            ),
            param="thinking.budget_tokens",
            code="unsupported_parameter",
        )
    if adaptive_only and config_type == "enabled":
        # A bare enable requests thinking but specifies no numerical bound.
        provider_updates["provider_thinking_config"] = {**config, "type": "adaptive"}
        disclose("thinking.type->adaptive")
        _logger.warning(
            "translated a caller bare 'enabled' thinking config to adaptive; "
            "the mode change was disclosed"
        )
    elif config_type == "enabled" and "budget_tokens" not in config:
        if request.maximum_output_tokens is not None:
            filled = fill_bare_enabled_budget(config, request.maximum_output_tokens)
            if filled is None:
                raise ProviderParameterError(
                    message=(
                        "The output limit cannot fit an enabled thinking budget. "
                        "Increase max_tokens above 1024 or explicitly disable thinking."
                    ),
                    param="thinking.budget_tokens",
                    code="invalid_parameter",
                )
            provider_updates["provider_thinking_config"] = filled
        disclose(THINKING_BUDGET_DERIVED_DISCLOSURE)
    elif config_type == "disabled":
        always_thinking: list[str] = []
        for profile in profiles:
            if matches_anthropic_release(profile.model_id, ("claude-sonnet-5-5",)):
                raise ProviderParameterError(
                    message=(
                        "Claude Sonnet 5.5 does not support thinking type 'disabled'. "
                        "Use thinking {type: 'between_tools'} at low, medium or high effort "
                        "to turn off up-front thinking, or use adaptive thinking."
                    ),
                    param="thinking.type",
                    code="unsupported_parameter",
                )
            normalized = _normalized_model(profile.model_id)
            if anthropic_always_thinks(profile.model_id):
                always_thinking.append(profile.model_id)
                continue
            effort = request.reasoning_effort
            if request.provider_output_config is not None:
                effort = request.provider_output_config.get("effort", effort)
            if effort is None and profile.reasoning_effort_required:
                effort = profile.reasoning_effort
            if "claude-opus-5" in normalized and effort in ("xhigh", "max"):
                raise ProviderParameterError(
                    message=(
                        "The parameter 'thinking.type' cannot be 'disabled': this model "
                        "requires thinking at effort xhigh or max. Choose a model and effort "
                        "that support disabling thinking, or explicitly enable thinking."
                    ),
                    param="thinking.type",
                    code="unsupported_parameter",
                )
        if always_thinking and len(always_thinking) < len(profiles):
            # Route narrowing never mixes the substitute with a rung that
            # honors "off" verbatim; a mixed set reaching here keeps the
            # typed refusal rather than sending adaptive to that rung.
            raise ProviderParameterError(
                message=(
                    "The parameter 'thinking.type' cannot be 'disabled' on every model of "
                    "this route: some always reason. Choose a model that supports disabling "
                    "thinking, or explicitly enable thinking."
                ),
                param="thinking.type",
                code="unsupported_parameter",
            )
        if always_thinking:
            # No effort disables thinking on these models, and a client that
            # does not recognize the model sends the off switch anyway (Claude
            # Code's session-title call on the dotted alias, 2026-10-05: every
            # such call was refused). The provider's own substitute for "off"
            # is adaptive thinking at the lowest effort, so that is what
            # dispatches: the reasoning withheld and its depth (and so its
            # billed tokens) minimized, both rewrites disclosed.
            provider_updates["provider_thinking_config"] = {
                "type": "adaptive",
                "display": "omitted",
            }
            disclose("thinking.type->adaptive")
            output_config = dict(request.provider_output_config or {})
            if output_config.get("effort", request.reasoning_effort) != "low":
                disclose("output_config.effort->low")
            output_config["effort"] = "low"
            provider_updates["provider_output_config"] = output_config
            provider_updates["reasoning_effort"] = "low"
