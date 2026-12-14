"""Gateway provider protocols and bounded compatibility adapters."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Protocol, runtime_checkable

from exp.common.models import ModelCapabilities, ModelClient, ModelRequest, ModelResponse
from exp.common.models.catalog import GatewayDeploymentCapabilities
from exp.runtime.gateway.contracts import GatewayRequest
from exp.runtime.gateway.surfaces import stop_parameter
from exp.runtime.models.providers.async_transport import (
    RequestDeadline,
    run_then_close_pooled_client,
)
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.errors import (
    ProviderCapabilityError,
    ProviderParameterError,
)
from exp.runtime.models.providers.media_handles import preflight_media_handles


class AsyncCompletedModelClient(Protocol):
    """Async non-streaming completion seam used by existing provider translations."""

    async def complete_async(
        self,
        request: ModelRequest,
        *,
        deadline: RequestDeadline | None = None,
        idempotency_key: str | None = None,
    ) -> ModelResponse:
        """Complete one request under an absolute deadline and stable attempt identity."""
        ...


class SyncModelClientAdapter:
    """Expose an async completed client through the existing sync ``ModelClient`` contract."""

    def __init__(self, client: AsyncCompletedModelClient, *, timeout_seconds: float) -> None:
        """Bind one async client and positive compatibility timeout.

        Args:
            client: Async provider client used for every completion.
            timeout_seconds: Total request-wide compatibility budget.

        Raises:
            ValueError: The timeout is not positive.
        """
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._client = client
        self._timeout_seconds = timeout_seconds

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Run one async completion for a caller that is not on an event loop.

        Args:
            request: Existing provider-independent model request.

        Returns:
            The completed response from the async provider.

        Raises:
            RuntimeError: Called from an event-loop thread, where callers must await directly.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(run_then_close_pooled_client(self._complete(request)))
        raise RuntimeError(
            "sync model compatibility cannot run on an event loop; await complete_async instead"
        )

    async def _complete(self, request: ModelRequest) -> ModelResponse:
        """Apply the configured total deadline to one async provider completion."""
        deadline = RequestDeadline.after(self._timeout_seconds)
        async with asyncio.timeout(self._timeout_seconds):
            return await self._client.complete_async(request, deadline=deadline)


class BoundedSyncModelClientAdapter:
    """Run blocking provider calls off-loop with a hard outstanding-work bound.

    Cancellation and deadline expiry stop waiting immediately but cannot interrupt an SDK call
    already executing in a worker thread. Its permit remains reserved until that call returns, so
    repeated disconnects cannot create an unbounded set of blocking Bedrock operations.
    """

    def __init__(self, client: ModelClient, *, maximum_outstanding_calls: int = 4) -> None:
        """Bind one sync client behind a finite worker admission bound.

        Args:
            client: Blocking provider client, currently intended for Bedrock.
            maximum_outstanding_calls: Running plus detached calls allowed at once.

        Raises:
            ValueError: The outstanding-call bound is not positive.
        """
        if maximum_outstanding_calls < 1:
            raise ValueError("maximum_outstanding_calls must be at least one")
        self._client = client
        self._permits = asyncio.Semaphore(maximum_outstanding_calls)

    def complete(self, request: ModelRequest) -> ModelResponse:
        """Preserve the existing synchronous completion contract for optimizer callers.

        Args:
            request: Existing provider-independent model request.

        Returns:
            The completed response from the wrapped blocking provider.
        """
        return self._client.complete(request)

    async def complete_async(
        self,
        request: ModelRequest,
        *,
        deadline: RequestDeadline | None = None,
        idempotency_key: str | None = None,
    ) -> ModelResponse:
        """Run one blocking completion while preserving queue and cancellation bounds.

        Args:
            request: Existing provider-independent model request.
            deadline: Absolute request-wide deadline, required for gateway execution.
            idempotency_key: Stable request identity, unsupported by blocking Bedrock today.

        Returns:
            The completed provider response.

        Raises:
            ValueError: No absolute deadline was supplied or idempotency forwarding was requested.
            TimeoutError: Queueing or the caller's wait exhausts the deadline.
        """
        if deadline is None:
            raise ValueError("bounded sync provider calls require an absolute deadline")
        if idempotency_key is not None:
            raise ValueError("blocking provider adapter cannot forward idempotency identity")
        await self._acquire(deadline)
        task = asyncio.create_task(asyncio.to_thread(self._client.complete, request))
        task.add_done_callback(self._release_permit)
        timeout_seconds = deadline.attempt_timeout()
        async with asyncio.timeout(timeout_seconds):
            return await asyncio.shield(task)

    async def _acquire(self, deadline: RequestDeadline) -> None:
        """Wait for one worker permit without exceeding the request deadline."""
        timeout_seconds = deadline.attempt_timeout()
        async with asyncio.timeout(timeout_seconds):
            await self._permits.acquire()

    def _release_permit(self, task: asyncio.Task[ModelResponse]) -> None:
        """Release admission only after the underlying blocking call actually stops."""
        del task
        self._permits.release()


@runtime_checkable
class NativeWireClient(Protocol):
    """A resolved provider client that can describe its native wire dispatch.

    The runtime check is structural: every HTTP provider client inherits a
    default that fails closed with a capability error, and non-HTTP clients
    that implement the method (such as the bounded Bedrock adapter) satisfy
    it too, so the native control plane probes one seam for every provider.
    """

    def gateway_wire_profile(self) -> GatewayWireProfile:
        """Return the dialect, endpoint, headers, and timing facts for dispatch."""
        ...


@runtime_checkable
class GatewayDispatchSigner(Protocol):
    """A resolved client that signs one frozen dispatch body per request."""

    def sign_gateway_dispatch(self, *, url: str, body: str) -> Mapping[str, str]:
        """Return per-request headers covering the exact body bytes."""
        ...


# Wire dialects whose provider has no stop field but whose streams the native
# data plane cuts itself: the OpenAI Responses API. A rung on one of these
# dialects satisfies ``stop_sequences`` regardless of its catalog flag, because
# the gateway, not the provider, honours the caller's sequences.
STOP_SEQUENCE_EMULATED_DIALECTS: frozenset[str] = frozenset({"openai_responses"})


# Wire dialects whose payload builder carries a ``developer`` message in the
# provider's own instruction role: ``system`` on the OpenAI Chat wire, the
# hoisted instruction field on Anthropic Messages, Bedrock Converse and Gemini
# (later turns fold into user text there, disclosed by ``disclose_system_fold``).
# None of these wires defines ``developer``, so a rung on one satisfies
# ``developer_messages`` whatever its catalog flag says; the native Responses
# wire defines the role and still requires the declaration.
DEVELOPER_ROLE_REWRITE_DIALECTS: frozenset[str] = frozenset(
    {
        "openai_compatible",
        "anthropic_messages",
        "bedrock_converse_stream",
        "gemini_generate_content",
    }
)

DEVELOPER_ROLE_REWRITE_DISCLOSURE = "messages.developer->system(rewritten_by_gateway)"
"""Disclosure recorded when a rung that does not declare ``developer`` messages
serves them as the instruction role its wire carries."""


def developer_role_rewrite_disclosure(
    dialect: str,
    request: GatewayRequest,
    capabilities: GatewayDeploymentCapabilities,
) -> str | None:
    """Name the developer-to-system rewrite one rung applies, if it applies one.

    A rung whose catalog declares ``developer`` support keeps serving exactly
    as before; one that does not is admitted on a rewriting dialect and the
    caller reads the rewrite in ``ignored_parameters``.

    Args:
        dialect: The rung's wire dialect.
        request: The streaming-forced provider request for this rung.
        capabilities: The rung's deployment capability declaration.

    Returns:
        :data:`DEVELOPER_ROLE_REWRITE_DISCLOSURE`, or ``None`` when the rung
        declares the role, its wire defines it, or no developer message is sent.
    """
    if capabilities.supports_developer_messages or dialect not in DEVELOPER_ROLE_REWRITE_DIALECTS:
        return None
    if not _carries_developer_message(request):
        return None
    return DEVELOPER_ROLE_REWRITE_DISCLOSURE


def _carries_developer_message(request: GatewayRequest) -> bool:
    """Whether the request sends a ``developer`` message the preflight would judge."""
    return any(
        message.role == "developer" and message.provider_native_item is None
        for message in request.messages
    )


def emulated_gateway_capabilities(
    dialect: str, *, emulate_parallel_tool_calls: bool = False
) -> frozenset[str]:
    """Name the capabilities the data plane emulates for one wire dialect.

    Args:
        dialect: The rung's wire dialect (``GatewayWireProfile.dialect``).
        emulate_parallel_tool_calls: Admit ``parallel_tool_calls`` on a rung
            whose wire lacks the control (``true`` dropped as the provider's
            default, ``false`` serialized by the data plane, both disclosed).
            Admission turns this on only as the LAST resort, after no rung
            honouring the control natively could serve, so a native rung is
            always preferred over emulation.

    Returns:
        Capability labels admission treats as satisfied without a catalog
        declaration; empty for dialects with nothing emulated.
    """
    emulated: set[str] = set()
    if dialect in STOP_SEQUENCE_EMULATED_DIALECTS:
        emulated.add("stop_sequences")
    if dialect in DEVELOPER_ROLE_REWRITE_DIALECTS:
        emulated.add("developer_messages")
    if emulate_parallel_tool_calls:
        emulated.add("parallel_tool_calls")
    return frozenset(emulated)


def emulated_stop_sequences(dialect: str, request: GatewayRequest) -> tuple[str, ...]:
    """Return the stop sequences the data plane must enforce for one rung.

    Args:
        dialect: The rung's wire dialect.
        request: Canonical request whose ``stop`` the provider wire cannot carry.

    Returns:
        The caller's exact sequences when this dialect emulates them; empty
        when the provider honours ``stop`` natively (or none were requested).
    """
    if request.stop and dialect in STOP_SEQUENCE_EMULATED_DIALECTS:
        return tuple(request.stop)
    return ()


def preflight_gateway_request(
    request: GatewayRequest,
    capabilities: GatewayDeploymentCapabilities,
    *,
    model_capabilities: ModelCapabilities | None = None,
    public_stream: bool | None = None,
    route_provider: str | None = None,
    emulated_capabilities: frozenset[str] = frozenset(),
) -> None:
    """Reject gateway semantics a deployment cannot preserve before provider dispatch.

    Args:
        request: Canonical request produced by the public protocol decoder.
        capabilities: Versioned deployment and adapter capability declaration.
        model_capabilities: Exact model-level semantic capabilities. Production
            routes supply this value; ``None`` preserves compatibility for
            standalone callers that only validate deployment protocol fields.
        public_stream: Whether the caller requested streaming. ``None`` uses
            ``request.stream`` for standalone callers. Hosted execution passes
            this explicitly because its provider request is always streamed.
        route_provider: The deployment's catalog provider. A provider media
            handle is admissible only when this equals the handle's provider;
            ``None`` (standalone callers) admits no handle.
        emulated_capabilities: Capability labels the data plane provides for
            this rung itself (see ``emulated_gateway_capabilities``); a
            requirement in this set passes even when the catalog declares it
            unsupported.

    Raises:
        ProviderCapabilityError: A present request feature is unsupported.
    """
    requirements: tuple[tuple[bool, bool, str], ...] = ()
    if model_capabilities is not None:
        requirements += (
            (
                # Verbatim native declarations are tools too: a rung that
                # declares no tool support must reject a native-tools-only
                # request locally instead of dispatching a known-unsupported
                # provider call.
                bool(request.tools) or bool(request.provider_native_tools),
                model_capabilities.supports_tools is not False,
                "function_tools",
            ),
            (
                request.structured_text is not None,
                model_capabilities.supports_structured_output,
                "structured_output",
            ),
        )
    caller_stream = request.stream if public_stream is None else public_stream
    if caller_stream:
        requirements += ((request.stream, capabilities.supports_streaming, "streaming"),)
    requirements += (
        (
            _carries_developer_message(request),
            capabilities.supports_developer_messages,
            "developer_messages",
        ),
        (bool(request.images), capabilities.supports_image_input, "image_input"),
        (
            any(image.url is not None for image in request.images),
            capabilities.supports_image_url_input,
            "image_url_input",
        ),
        (bool(request.videos), capabilities.supports_video_input, "video_input"),
        (
            any(video.url is not None for video in request.videos),
            capabilities.supports_video_url_input,
            "video_url_input",
        ),
        (bool(request.audios), capabilities.supports_audio_input, "audio_input"),
        (bool(request.documents), capabilities.supports_pdf_input, "pdf_input"),
        (
            any(document.url is not None for document in request.documents),
            capabilities.supports_pdf_url_input,
            "pdf_url_input",
        ),
        (bool(request.stop), capabilities.supports_stop_sequences, "stop_sequences"),
        (
            any(tool.strict for tool in request.tools),
            capabilities.supports_strict_tools,
            "strict_tools",
        ),
        (
            request.parallel_tool_calls is not None,
            capabilities.supports_parallel_tool_calls,
            "parallel_tool_calls",
        ),
        (
            request.structured_text is not None,
            capabilities.supports_structured_text,
            "structured_text",
        ),
        (
            request.stream and bool(request.tools),
            capabilities.supports_streaming_tool_arguments,
            "streaming_tool_arguments",
        ),
        (
            request.prompt_cache_ttl == "12h",
            capabilities.supports_prompt_cache_ttl_12h,
            "prompt_cache_ttl_12h",
        ),
    )
    if request.stream and not caller_stream:
        requirements += ((True, capabilities.supports_streaming, "streaming"),)
    for requested, supported, capability in requirements:
        if requested and not supported and capability not in emulated_capabilities:
            raise ProviderCapabilityError(
                capability=capability,
                detail=(_image_location_detail(request) if capability == "image_input" else None),
            )
    preflight_media_handles(
        request.media_handles,
        supports_media_handle_input=capabilities.supports_media_handle_input,
        route_provider=route_provider,
    )
    stop_limit = capabilities.maximum_stop_sequences
    if stop_limit is not None and len(request.stop) > stop_limit:
        raise ProviderParameterError(
            message=(
                f"This model route accepts at most {stop_limit} stop "
                f"sequences; the request supplied {len(request.stop)}."
            ),
            param=stop_parameter(request.surface),
            code="invalid_parameter",
        )


def current_user_image_index(request: GatewayRequest) -> int | None:
    """Locate a new image, including when its question follows in a separate user message.

    All user messages since the last assistant response belong to this turn.
    Tool screenshots are replayable results and do not count as user attachments.
    """
    for index in range(len(request.messages) - 1, -1, -1):
        message = request.messages[index]
        if message.role == "assistant":
            break
        if message.role == "user" and message.images:
            return index
    return None


def _image_location_detail(request: GatewayRequest) -> str | None:
    """Say which message carries the image a text-only route refused.

    A caller who believes the conversation is text sees only "cannot accept
    image input" and cannot find the cause: the image is usually a pasted
    screenshot or a tool result many turns back, or a clipboard paste that
    carried an image beside its text. Naming the message (position and role)
    lets the caller remove it. Content is never quoted.

    Args:
        request: Canonical request whose images the route cannot accept.

    Returns:
        The complete caller-safe sentence, or ``None`` when no message
        carries an image part.
    """
    total = len(request.messages)
    index = current_user_image_index(request)
    if index is None:
        index = next((i for i, message in enumerate(request.messages) if message.images), None)
    if index is None:
        return None
    return (
        f"Message {index + 1} of {total} in this request (role {request.messages[index].role}) "
        "carries an image, and the selected model route accepts text only. "
        "Remove the image from the conversation or choose an image-capable model alias."
    )


def require_gateway_provider(provider: str) -> None:
    """Fail closed for provider families excluded from gateway execution.

    Args:
        provider: Stable provider family name from the catalog connection.

    Raises:
        ProviderCapabilityError: Tinker is selected for gateway execution.
    """
    if provider == "tinker":
        raise ProviderCapabilityError(capability="tinker_gateway_execution")
