"""Immutable function tools, provider-native tools, and named, custom or allowed-set choices."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from exp.common.core.artifacts import ContractModel, JsonObject


class GatewayToolDefinition(ContractModel):
    """A caller-defined function with exact schema and provider-owned carriers.

    Attributes:
        name: Function name, bounded to 256 characters.
        description: Unbounded caller description; body and provider context limits apply.
        parameters: The caller JSON Schema, unchanged.
        strict: Whether the provider must enforce the schema.
        cache_control: Validated caching hint, excluded from replay identity.
        eager_input_streaming: Native Anthropic streaming selector.
        defer_loading: Native deferred-loading selector; provider validates combinations.
        allowed_callers: Native programmatic-tool caller allowlist.
        input_examples: Provider-visible example inputs counted in reservation.

    Native carriers join replay identity except caching hints, which change cost only.
    """

    name: str = Field(min_length=1, max_length=256)
    description: str | None = None
    parameters: JsonObject
    strict: bool = False
    cache_control: JsonObject | None = Field(default=None, exclude=True)
    eager_input_streaming: bool | None = Field(default=None, exclude=True)
    defer_loading: bool | None = Field(default=None, exclude=True)
    allowed_callers: tuple[str, ...] | None = Field(default=None, exclude=True)
    input_examples: tuple[JsonObject, ...] | None = Field(default=None, exclude=True)

    def has_anthropic_tool_carriers(self) -> bool:
        """Whether any Anthropic-native tool carrier is present on this tool."""
        return (
            self.eager_input_streaming is not None
            or self.defer_loading is not None
            or self.allowed_callers is not None
            or self.input_examples is not None
        )

    @classmethod
    def from_checked_parameters(
        cls, *, parameters: JsonObject, **fields: object
    ) -> GatewayToolDefinition:
        """Build from a schema a wire model already validated, walking it once.

        A decoded tool's ``parameters`` has passed the wire model's JSON check
        node by node; validating it again here doubled the dominant decode cost
        for tool-heavy bodies (every schema node through pydantic's JsonValue
        discriminator twice). Every other field validates as usual, and the
        result equals the plain constructor's.

        Args:
            parameters: A JSON object a wire model has already validated.
            **fields: The remaining constructor fields.

        Returns:
            The canonical tool definition.
        """
        checked = cls.model_validate({**fields, "parameters": {}})
        return checked.model_copy(update={"parameters": parameters})


class GatewayProviderNativeTool(ContractModel):
    """A provider-owned native Responses tool carried only on its own wire.

    Attributes:
        index: Caller tools-array position, preserving mixed declaration order.
        tool: Shallowly validated declaration; provider owns the internal schema.
    """

    index: int = Field(ge=0)
    tool: JsonObject


class GatewayNamedToolChoice(ContractModel):
    """A request to require one named caller-defined function.

    Attributes:
        name: Exact nonempty caller function name, at most 256 characters.
    """

    name: str = Field(min_length=1, max_length=256)


class GatewayAllowedToolsChoice(ContractModel):
    """A request to restrict the model to a subset of the declared functions.

    OpenAI's ``allowed_tools`` selector keeps the full tool list on the wire (so
    the prompt cache survives) while limiting which functions the model may
    call. A wire without the selector serves the same semantics by declaring
    only the allowed functions under a plain ``auto``/``required`` choice.

    Attributes:
        mode: ``auto`` lets the model answer without a call; ``required`` forces one.
        names: Distinct caller function names the model may call, in caller order.
        provider_entries: Verbatim non-function Responses entries (``mcp``,
            ``custom``, ``image_generation``...); the provider owns their schema.
    """

    mode: Literal["auto", "required"]
    names: tuple[str, ...] = ()
    provider_entries: tuple[JsonObject, ...] = ()

    @model_validator(mode="after")
    def _require_an_entry(self) -> GatewayAllowedToolsChoice:
        """Require at least one allowed tool.

        Returns:
            The validated choice.

        Raises:
            ValueError: The selector allows nothing.
        """
        if not self.names and not self.provider_entries:
            raise ValueError("an allowed-tools choice must allow at least one tool")
        return self


class GatewayCustomToolChoice(ContractModel):
    """A request to require one named caller-defined custom (freeform) tool.

    The tool itself is a ``custom`` entry in ``provider_native_tools``. A native
    Responses wire forwards the selector as ``{"type": "custom", "name": ...}``;
    route shaping rewrites it to a named choice of the translated function on
    every other wire, so no other encoder ever receives it.

    Attributes:
        type: Discriminator that keeps this distinct from a named function.
        name: Exact nonempty custom tool name, at most 256 characters.
    """

    type: Literal["custom"]
    name: str = Field(min_length=1, max_length=256)


GatewayToolChoice = (
    Literal["auto", "none", "required"]
    | GatewayNamedToolChoice
    | GatewayCustomToolChoice
    | GatewayAllowedToolsChoice
    | None
)
"""Every canonical tool-selection control a protocol decoder can produce."""


def tool_choice_names(choice: GatewayToolChoice) -> tuple[str, ...]:
    """Return the function tool names one canonical tool choice references."""
    if isinstance(choice, GatewayNamedToolChoice):
        return (choice.name,)
    if isinstance(choice, GatewayAllowedToolsChoice):
        return choice.names
    return ()
